# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""Script to run an environment with zero action agent."""

"""Launch Isaac Sim Simulator first."""

import argparse
import math
import os
import sys
from pathlib import Path
from experiment_utils import (ARM_JOINT_TYPES, select_arm_sweep, default_anti_phase,
                              configure_t800pro_hands, fit_delay_override,
                              build_joint_groups, select_groups, recording_name, configure_delay,
                              actuator_metadata, validate_recording, validate_robot, freeze_unfitted_truth,
                              expand_fit_bounds, select_leg_sweep, configure_s800_multirate, multirate_metadata,
                              configure_recording_clock, single_rate_metadata, convert_delay_units)

from kit_startup import pace_kit_args

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Pace agent for Isaac Lab environments.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Pace-S800-v0", help="Name of the task.")

# Only selected joints enter the optimization and loss. Other joints remain simulated.
# Torso and arms are coupled: use a measured prior/warm start, or explicitly request
# --freeze_unfitted_gt for a controlled sim-to-sim recovery experiment.
parser.add_argument("--data", type=str, help="数据路径；相对路径从 data/ 起算。")
parser.add_argument("--wrist_hold", action="store_true",
                    help="26 DoF 真机手臂拟合：腕按记录增益保持，拟合/损失仅含10个肩肘关节。")
parser.add_argument("--arm_sweep", choices=("all", *ARM_JOINT_TYPES), default="all",
                    help="配合 --group arms 选择左右同一对肩或肘关节，默认整组。")
parser.add_argument("--leg_sweep", choices=("all", "hips", "knee_ankle", "hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"), default="all",
                    help="配合 --group legs，仅优化指定腿部关节。")
parser.add_argument("--anti_phase", action=argparse.BooleanOptionalAction, default=None, help="读取并校验 T800 Pro 左右腿反相采集数据。")
parser.add_argument("--allow_partial_recording", action="store_true",
                    help="显式允许标记为 partial_diagnostic 的中止记录，仅用于诊断拟合。")
parser.add_argument("--delay_mode", choices=("command", "torque"), default=None,
                    help="T800 Pro 真机默认 torque，其他记录默认跟随录制元数据。")
parser.add_argument("--s800_multirate", "--multirate", action="store_true",
                    help="Legacy 200 Hz S800 recordings only. Omit for all 500 Hz recordings.")
parser.add_argument("--input_delay_step_ms", type=int, choices=(1, 2, 5),
                    help="Delay units of --warm_start / --evaluate_params (2 for 500 Hz, 5 for legacy S800, 1 for multirate).")
parser.add_argument("--preserve_unfitted_prior", action="store_true", help="容纳未拟合关节的 warm_start 值，避免被搜索边界截断。")
parser.add_argument("--evaluate_params", type=Path, help="仅重放给定完整物理参数一次，不运行优化。")
parser.add_argument("--fix_bias", type=float, default=None, help="固定所选拟合关节的编码器 bias（rad），从优化维度中移除。")
parser.add_argument("--fix_delay", type=int, default=None, help="固定整数延时步数，500 Hz 下每步 2 ms，例如 5 步为 10 ms。")
parser.add_argument("--freeze_unfitted_gt", action="store_true",
                    help="仅 sim-to-sim：未拟合组用记录真值冻结；本组仍从先验或 warm start 搜索。")
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--save_interval", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--log_dir", type=Path, default=None, help="日志根目录；每次运行仍创建独立子目录。")
parser.add_argument("--group", type=str, default="all",
                    help="要优化的关节组，逗号分隔: all | legs | arms | torso（可组合，如 legs,torso）。")
parser.add_argument("--warm_start", type=str, default=None,
                    help="mean_*.pt 路径，或包含 mean_*.pt 的 run 目录（自动取迭代数最大的一个）。"
                         "未参与优化的组取这里的值，同时作为 CMA-ES 的初始 mean。")
parser.add_argument("--opt_delay", action=argparse.BooleanOptionalAction, default=True,
                    help="每轮是否把全局 delay 参数一起放开重新优化（默认放开；关掉则冻结在 warm_start 上）。")
parser.add_argument("--sigma", type=float, default=None,
                    help="覆盖 cfg 里的 CMA-ES 初始 sigma。warm_start 是「接着细化」时通常要调小。")
parser.add_argument("--bounds_scale", type=float, default=1.0,
                    help="扩大本组连续参数 bounds：正参数下界除以该值、上界乘以该值；"
                         "bias 区间宽度乘以该值。>=1；delay 不变；默认 1 使用原配置。")
parser.add_argument("--viscous_max", type=float, help="仅扩大拟合关节的黏性阻尼上界，保留原始初始均值。")
parser.add_argument("--friction_max", type=float, help="仅扩大拟合关节的摩擦上界，保留原始初始均值。")
parser.add_argument("--bias_max", type=float, help="仅扩大拟合关节的 Bias 搜索区间至 ±此值（rad）。")
parser.add_argument("--epsilon", type=float, default=None,
                    help="覆盖 cfg 的提前停止判据（种群 (max-min)/min < epsilon 即判收敛）。"
                         "分组实验默认设 0 关闭提前停止，按指定迭代次数运行。")
parser.add_argument("--floor_test", action="store_true",
                    help="一致性检查：把 bounds 收缩到数据文件里的注入真值 ±1e-6，只跑 1 代。"
                         "若采集与拟合在时间对齐/零偏/延时/初始状态上完全一致，真值参数应当能"
                         "逐位复现数据（损失 <1e-10）。**这是识别流程最重要的一步自检** —— "
                         "不通过就说明数据与模型口径不一致，任何拟合结果都不可信。"
                         "建议 --num_envs 32 即可（框已收缩，样本几乎相同）。")
parser.add_argument("--allow_fixture_contact", action="store_true",
                    help="允许拟合接触过支架的数据。默认拒绝：fit 仿真不建支架，这组接触力"
                         "没有对应模型；只用于检查残差，不能当作有效辨识结果。")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
if args_cli.s800_multirate:
    if (args_cli.task != "Isaac-Pace-S800-v0"
            or args_cli.delay_mode == "command" or args_cli.wrist_hold):
        parser.error("--multirate is for legacy S800 200 Hz torque replay only. Omit it for 500 Hz.")
    if (args_cli.warm_start or args_cli.evaluate_params) and not args_cli.input_delay_step_ms:
        parser.error("Specify --input_delay_step_ms for input parameter vectors")
    args_cli.delay_mode = "torque"
if args_cli.evaluate_params and args_cli.fix_delay is not None:
    parser.error("Exact evaluation uses the delay in the supplied vector")
if args_cli.input_delay_step_ms and not (args_cli.warm_start or args_cli.evaluate_params):
    parser.error("--input_delay_step_ms requires --warm_start or --evaluate_params")
if not math.isfinite(args_cli.bounds_scale) or args_cli.bounds_scale < 1:
    parser.error("--bounds_scale 必须是 >=1 的有限数")
if args_cli.bias_max is not None:
    if not math.isfinite(args_cli.bias_max) or args_cli.bias_max <= 0:
        parser.error("--bias_max 须为正的有限数")
    if args_cli.fix_bias is not None:
        parser.error("--bias_max 与 --fix_bias 不能同时使用")
explicit_limits = any(v is not None for v in (args_cli.viscous_max, args_cli.friction_max, args_cli.bias_max))
if explicit_limits and args_cli.bounds_scale != 1:
    parser.error("--viscous_max / --friction_max / --bias_max 不能与 --bounds_scale 扩大倍数同时使用")
expanded_bounds = explicit_limits or args_cli.bounds_scale != 1
if args_cli.floor_test and expanded_bounds:
    parser.error("--floor_test 不能与扩大 bounds 同时使用")

# launch omniverse app
args_cli.kit_args = pace_kit_args(args_cli.kit_args)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import pace_sim2real.tasks  # noqa: F401
from pace_sim2real.utils import project_root
from pace_sim2real import CMAESOptimizer


def main():
    """Zero actions agent with Isaac Lab environment."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    env_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None and args_cli.max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    active_groups, selected = select_groups(args_cli.group, env_cfg.sim2real.joint_order)
    if args_cli.anti_phase is None and not args_cli.data:
        args_cli.anti_phase = default_anti_phase(env_cfg.sim2real.robot_name == "t800pro_sim", args_cli.leg_sweep)
    if args_cli.anti_phase and (env_cfg.sim2real.robot_name != "t800pro_sim" or
                                args_cli.leg_sweep not in ("hip_pitch", "knee_pitch")):
        raise ValueError("--anti_phase requires T800 Pro hip_pitch or knee_pitch")
    if args_cli.leg_sweep != "all":
        if args_cli.group != "legs" or args_cli.wrist_hold:
            raise ValueError("leg_sweep requires --group legs without --wrist_hold")
        if not args_cli.data and env_cfg.sim2real.robot_name != "t800pro_sim":
            raise ValueError("Split leg fit requires an explicit --data path")
        selected = select_leg_sweep(env_cfg.sim2real.joint_order, args_cli.leg_sweep)
        active_groups = [args_cli.leg_sweep]
    if args_cli.arm_sweep != "all":
        if args_cli.group != "arms" or args_cli.wrist_hold:
            raise ValueError("arm_sweep requires --group arms without --wrist_hold")
        selected = select_arm_sweep(env_cfg.sim2real.joint_order, args_cli.arm_sweep)
        active_groups = [args_cli.arm_sweep]
    group_label = "all" if active_groups is None else "_".join(active_groups)
    default_mode = "command" if active_groups or env_cfg.sim2real.robot_name == "t800pro_sim" else "torque"
    requested_mode = args_cli.delay_mode or default_mode
    default_data = (Path(env_cfg.sim2real.data_dir) if active_groups is None else
                    Path(env_cfg.sim2real.robot_name) / recording_name(
                        args_cli.group, requested_mode, args_cli.leg_sweep, arm_sweep=args_cli.arm_sweep, anti_phase=args_cli.anti_phase))
    data_file = Path(args_cli.data) if args_cli.data else default_data
    if not data_file.is_absolute():
        data_file = project_root() / "data" / data_file
    data = torch.load(data_file, map_location="cpu", weights_only=True)
    validate_robot(data.get("experiment", {}), env_cfg.sim2real.robot_name)
    hand_configuration = configure_t800pro_hands(env_cfg, data, wrist_diagnostic=args_cli.wrist_hold)
    if env_cfg.sim2real.robot_name in ("s800_sim", "t800pro_sim"):
        configure_recording_clock(env_cfg, data.get("experiment", {}))
    partial = data.get("quality", {}).get("partial_diagnostic", False)
    if partial:
        if not args_cli.allow_partial_recording:
            raise ValueError("Aborted recording: pass --allow_partial_recording for diagnostic fitting")
        print(f"[diagnostic] PARTIAL recording: {data.get('capture_status')}; "
              "contact not ruled out; results are not validated hardware parameters", flush=True)
    if args_cli.arm_sweep != data.get("experiment", {}).get("arm_sweep", "all"):
        raise ValueError("Requested arm_sweep differs from recording metadata")
    if args_cli.leg_sweep != "all":
        recorded = data.get("experiment", {})
        if args_cli.anti_phase is not None and args_cli.anti_phase != recorded.get("anti_phase", False):
            raise ValueError("Requested phase differs from recording metadata")
        recorded_mode = (recorded.get("joint_type") or recorded.get("leg_sweep", "")).lower()
        if recorded_mode != args_cli.leg_sweep:
            raise ValueError("Requested leg_sweep differs from recording metadata")
        if recorded.get("runtime_simulation") is False:
            if args_cli.freeze_unfitted_gt or args_cli.floor_test:
                raise ValueError("Real split-leg data has no ground truth")
    if args_cli.leg_sweep != "all" or (env_cfg.sim2real.robot_name == "t800pro_sim"
                                       and args_cli.group == "arms" and not args_cli.wrist_hold):
        recorded = data["experiment"]
        if data["joint_names"] != env_cfg.sim2real.joint_order:
            raise ValueError("Recording joint order differs from model")
        # Replay the actual experiment controller, not today's config defaults.
        for attr, key in (("stiffness", "kp"), ("damping", "kd")):
            setattr(env_cfg.scene.robot.actuators["joints"], attr,
                    {n: float(recorded[key][i]) for i, n in enumerate(data["joint_names"])})
    if args_cli.wrist_hold:
        if args_cli.group != "arms" or args_cli.floor_test or args_cli.freeze_unfitted_gt:
            raise ValueError("wrist_hold requires real-data --group arms, without GT options")
        from wrist_diagnostic import configure, WRISTS
        recorded = data["experiment"]
        names = data["joint_names"]
        wi = [names.index(n) for n in WRISTS]
        if not torch.all(recorded["kp"][wi] == recorded["kp"][wi[0]]) or not torch.all(recorded["kd"][wi] == recorded["kd"][wi[0]]):
            raise ValueError("This wrist_hold profile expects equal wrist gains")
        configure(env_cfg, float(recorded["kp"][wi[0]]), float(recorded["kd"][wi[0]]))
        if names != env_cfg.sim2real.joint_order:
            raise ValueError("Exported 26-DoF joint order mismatch")
        base = env_cfg.scene.robot.actuators["joints"]
        for attr, key in (("stiffness", "kp"), ("damping", "kd")):
            setattr(base, attr, {n: float(recorded[key][i]) for i, n in enumerate(names) if n not in WRISTS})
        _, selected = select_groups("arms", names)
        selected = [i for i in selected if names[i] not in WRISTS]
        print(f"[wrist_hold] 26 DoF; wrist Kp={float(recorded['kp'][wi[0]])}, Kd={float(recorded['kd'][wi[0]])}; fit 10 shoulder/elbow joints")
    delay_override = fit_delay_override(data, args_cli.delay_mode)
    mode = delay_override or data.get("experiment", {}).get("delay_mode", default_mode)
    recorded_delay = data.get("gt", {}).get("delay")
    delay_setting = ("recorded truth (floor_test)" if args_cli.floor_test else
                     f"fixed {args_cli.fix_delay} steps" if args_cli.fix_delay is not None else
                     "optimized" if args_cli.opt_delay else "frozen at initialization")
    print(f"[data] {data_file}, samples={len(data['time'])}", flush=True)
    print(f"[delay] mode={mode}, recorded GT={recorded_delay if recorded_delay is not None else 'unknown'} steps, fit={delay_setting}", flush=True)
    # ── 延时口径护栏 ────────────────────────────────────────────────────────
    # 这里曾经只打一行 WARNING。26_10_09 那次 arms 拟合就是带着 fix_delay=5 去追
    # gt.delay=3 的数据，跑了 7 小时：14 个手臂关节全部停在 2~4% 残差，armature
    # 错到 90% 且顶在下界——优化器在用连续参数补偿那 5 ms 的固定相位差。
    # 这种错误不该只是"提醒"，直接拦下来。
    if recorded_delay is not None and args_cli.fix_delay is not None \
            and float(recorded_delay) != args_cli.fix_delay:
        print(
            f"[delay] --fix_delay {args_cli.fix_delay} 与数据里的注入真值 {float(recorded_delay):g} 步不一致。\n"
            f"        数据 {data_file}\n"
            f"        延时错 N 步会让每个关节都差一个 N·dt 的相位，优化器会用 armature/摩擦\n"
            f"        去补偿它，最后得到一组轨迹看着还行、参数全错的解。\n"
            f"        改成 --fix_delay {float(recorded_delay):g}，或干脆去掉该项让 delay 参与搜索。",
            file=sys.stderr, flush=True)
        # ⚠️ 不能用 raise SystemExit：Isaac Sim 的退出清理会把进程退出码压回 0
        #    （实测），run_s800_groups.py 靠 returncode 判断失败，会被骗过去。
        os._exit(1)
    configure_delay(env_cfg, mode)
    if "self_collisions" in data.get("experiment", {}):
        env_cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = data["experiment"]["self_collisions"]
    if args_cli.s800_multirate:
        configure_s800_multirate(env_cfg, data, mode)
        timing = multirate_metadata()
    elif env_cfg.decimation != 1:
        raise ValueError("PACE replay requires decimation=1")
    else:
        timing = single_rate_metadata(env_cfg.sim.dt, mode)
    print("[timing]", timing, flush=True)
    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")

    # Create optimization
    original_bounds = env_cfg.sim2real.bounds_params.to(env.unwrapped.device).clone()
    bounds_params = expand_fit_bounds(original_bounds, selected, args_cli.bounds_scale,
                                      viscous_max=args_cli.viscous_max, friction_max=args_cli.friction_max,
                                      bias_max=args_cli.bias_max)
    articulation = env.unwrapped.scene["robot"]
    joint_order = env_cfg.sim2real.joint_order
    if expanded_bounds:
        print(f"[bounds] scale={args_cli.bounds_scale:g}; 保留原 bounds 中点作为默认初始均值")
        for block, label in enumerate(("armature", "viscous", "friction", "bias")):
            for i in selected:
                k = block * len(joint_order) + i
                print(f"[bounds] {joint_order[i]} {label}: "
                      f"{original_bounds[k].tolist()} -> {bounds_params[k].tolist()}")
    sim_joint_ids = torch.tensor([articulation.joint_names.index(name) for name in joint_order], device=env.unwrapped.device, dtype=torch.int32)

    log_name = env_cfg.sim2real.robot_name if active_groups is None else f"{env_cfg.sim2real.robot_name}_{group_label}_{mode}"
    log_dir = args_cli.log_dir or project_root() / "logs" / "pace" / log_name
    current = actuator_metadata(env, env_cfg, sim_joint_ids, mode)
    validate_recording(data, joint_order, selected, current,
                       s800_multirate=args_cli.s800_multirate,
                       allow_real_delay_override=delay_override is not None,
                       allow_fixture_contact=args_cli.allow_fixture_contact)
    print(f"[experiment] {data_file}, group={group_label}, delay={mode}, loss joints={len(selected)}")
    time_data = data["time"].to(env.unwrapped.device)
    target_dof_pos = data["des_dof_pos"].to(env.unwrapped.device)
    measured_dof_pos = data["dof_pos"].to(env.unwrapped.device)

    initial_dof_pos = measured_dof_pos[0, :].unsqueeze(0).repeat(env.unwrapped.num_envs, 1)

    time_steps = time_data.shape[0]
    sim_dt = env.unwrapped.step_dt

    # ── 一致性检查（floor test）：把 bounds 收缩到真值本身 ──────────────────
    # 采集和拟合若在时间对齐 / 零偏 / 延时 / 初始状态上完全一致，把真值原样放进去，
    # 损失应该只剩浮点噪声（<1e-10）。对不上就说明两边口径有系统性差异 ——
    # 这时任何拟合结果都不可信，先修流程再谈参数。
    # ⚠️ 真值取自**数据文件**（data_collection.py 随数据落盘的 "gt"），不是代码里的常量：
    #    代码常量与注入值漂移过一次（26_09_29 用旧增益采、新增益拟合），数据自带真值
    #    是唯一能避免这类"口径对不上"的做法。
    if args_cli.floor_test:
        if "gt" not in data:
            raise SystemExit(
                "[floor_test] 数据文件里没有 'gt' 字段（老数据）。请先用当前 data_collection.py "
                "重采一次，或在 data_collection.py 的 torch.save 里确认写了 \"gt\"。")
        _gt = data["gt"]
        if list(_gt["joint_order"]) != list(joint_order):
            raise SystemExit("[floor_test] 数据里的 joint_order 与 env cfg 不一致，先对齐再跑。")
        _gt_vec = torch.cat([_gt["armature"].flatten(), _gt["damping"].flatten(),
                             _gt["friction"].flatten(), _gt["bias"].flatten(),
                             torch.tensor([float(_gt["delay"])])]).cpu().to(bounds_params.dtype)
        _eps = 1e-6 * _gt_vec.abs().clamp_min(1e-6)
        bounds_params = torch.stack([_gt_vec - _eps, _gt_vec + _eps], dim=1).to(bounds_params.device)
        print(f"[floor_test] bounds 已收缩到数据里的注入真值 ±1e-6 相对，只跑 1 代"
              f"（真值 delay={float(_gt['delay']):g} 步）")

    # ── 分组优化：解析要优化的组 + 载入 warm start ────────────────────────
    groups = build_joint_groups(joint_order)
    if args_cli.leg_sweep != "all":
        groups.pop("legs")
        modes = (("hips", "knee_ankle") if args_cli.leg_sweep in ("hips", "knee_ankle") else
                 ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"))
        groups.update({g: select_leg_sweep(joint_order, g) for g in modes})
    if args_cli.arm_sweep != "all":
        groups.pop("arms")
        groups.update({g: select_arm_sweep(joint_order, g) for g in ARM_JOINT_TYPES})
    if args_cli.wrist_hold:
        groups["wrists"] = [i for i, n in enumerate(joint_order) if "WRIST" in n]
        groups["arms"] = selected
    print("[group] 分组: " + ", ".join(f"{g}={len(v)}关节" for g, v in groups.items() if v)
          + (f"（空组: {[g for g, v in groups.items() if not v]}）"
             if any(not v for v in groups.values()) else ""))

    if active_groups and not args_cli.freeze_unfitted_gt and not args_cli.floor_test:
        # J12_TORSO_YAW 锁定后 arms 已是挂在固定基座上的独立支链，不再被 torso 拖动；
        # 但腿仍通过基座与全身质量耦合，未拟合组的参数错了照样会传到本组。
        print("[group] 未拟合参数来自 warm_start 或 bounds 中点；同一支链内未拟合关节仍参与动力学。")

    # Keep the physical initial mean comparable when widening the search domain.
    warm_start = original_bounds.mean(dim=1).cpu() if expanded_bounds else None
    if args_cli.warm_start:
        ws_path = Path(args_cli.warm_start)
        if ws_path.is_dir():
            cands = sorted(ws_path.glob("mean_*.pt"), key=lambda q: int(q.stem.split("_")[1]))
            if not cands:
                raise SystemExit(f"[group] {ws_path} 下没找到 mean_*.pt")
            ws_path = cands[-1]
        warm_start = torch.load(ws_path, map_location="cpu")
        if args_cli.fix_delay is None:
            warm_start = convert_delay_units(warm_start.flatten(), args_cli.input_delay_step_ms, timing["delay_step_ms"])
        print(f"[group] warm_start = {ws_path}（{warm_start.numel()} 个参数）")

    if args_cli.wrist_hold and not args_cli.warm_start:
        if warm_start is None:
            warm_start = original_bounds.mean(dim=1).cpu()
        n = len(joint_order)
        for i in groups["wrists"]:
            for block, value in enumerate((.005, .1, .05, 0.)):
                warm_start[block*n+i] = value
        print("[wrist_hold] wrist dynamics frozen priors: armature=.005, viscous=.1, friction=.05, bias=0 (NOT hardware GT)")

    if args_cli.floor_test:
        # Floor checks must initialize every frozen dimension at truth too.
        warm_start = None
    elif args_cli.freeze_unfitted_gt:
        warm_start = freeze_unfitted_truth(bounds_params, data, joint_order, selected, warm_start)
        print("[diagnostic] 非本组参数冻结为注入真值；这是条件参数恢复实验，不代表真机未知全参数辨识。")

    if args_cli.preserve_unfitted_prior:
        if not args_cli.warm_start or args_cli.freeze_unfitted_gt or args_cli.floor_test:
            raise ValueError("preserve_unfitted_prior requires warm_start without GT/floor overrides")
        if warm_start.numel() != bounds_params.shape[0] or not torch.isfinite(warm_start).all():
            raise ValueError("Invalid warm_start parameter vector")
        # Frozen priors are not search variables: include them without clipping.
        n = len(joint_order)
        for block in range(4):
            for i in range(n):
                if i not in selected:
                    k = block*n+i
                    value = float(warm_start[k])
                    bounds_params[k, 0] = min(float(bounds_params[k, 0]), value)
                    bounds_params[k, 1] = max(float(bounds_params[k, 1]), value)
        print("[group] 未拟合参数边界已容纳 warm_start 先验；拟合维边界不变。")

    if args_cli.fix_delay is not None:
        delay = args_cli.fix_delay
        if not bounds_params[-1, 0] <= delay <= bounds_params[-1, 1]:
            raise ValueError("fix_delay outside parameter bounds")
        if delay > min(a.max_delay for a in env_cfg.scene.robot.actuators.values()):
            raise ValueError("fix_delay exceeds actuator buffer")
        # A nonzero width is required by z_ref even though the axis is frozen.
        pad = 1e-3 if args_cli.s800_multirate else 1e-6
        bounds_params[-1] = torch.tensor([delay - pad, delay + pad], device=bounds_params.device)
        if warm_start is not None:
            warm_start[-1] = delay
        args_cli.opt_delay = False

    # Rest/taper and heterogeneous chirps cannot use the old time-to-frequency labels.
    segment_edges = () if "experiment" in data else env_cfg.sim2real.cmaes.segment_edges_hz
    data["fit"] = {"groups": active_groups, "fitted_joints": selected,
                   "hand_configuration": hand_configuration,
                   "leg_sweep": args_cli.leg_sweep, "arm_sweep": args_cli.arm_sweep, "partial_diagnostic": partial,
                   "wrist_hold": args_cli.wrist_hold,
                   "freeze_unfitted_gt": args_cli.freeze_unfitted_gt, "floor_test": args_cli.floor_test,
                   "data_file": str(data_file), "delay_mode": mode, "seed": args_cli.seed,
                   "fix_bias": args_cli.fix_bias, "fix_delay": args_cli.fix_delay, "warm_start": args_cli.warm_start,
                   "preserve_unfitted_prior": args_cli.preserve_unfitted_prior,
                   "bounds_scale": args_cli.bounds_scale,
                   "bias_max": args_cli.bias_max,
                   "viscous_max": args_cli.viscous_max, "friction_max": args_cli.friction_max,
                   "original_bounds": original_bounds.cpu(),
                   "sigma": env_cfg.sim2real.cmaes.sigma if args_cli.sigma is None else args_cli.sigma,
                   "usd_path": current.get("usd_path", getattr(env_cfg.scene.robot.spawn, "usd_path", None))}

    data["fit"]["timing"] = timing
    data["fit"]["input_delay_step_ms"] = args_cli.input_delay_step_ms
    opt = CMAESOptimizer(
        bounds=bounds_params,
        groups=groups,
        active_groups=active_groups,
        warm_start=warm_start,
        opt_delay=args_cli.opt_delay,
        fixed_bias=args_cli.fix_bias,
        loss_joints=selected,
        seed=args_cli.seed,
        population_size=env.unwrapped.num_envs,
        log_dir=log_dir,
        joint_order=joint_order,
        max_iteration=1 if args_cli.floor_test else (env_cfg.sim2real.cmaes.max_iteration if args_cli.max_iterations is None else args_cli.max_iterations),
        data=data,
        device=env.unwrapped.device,
        epsilon=0.0 if args_cli.floor_test else (
            (0.0 if active_groups else env_cfg.sim2real.cmaes.epsilon) if args_cli.epsilon is None else args_cli.epsilon),
        sigma=env_cfg.sim2real.cmaes.sigma if args_cli.sigma is None else args_cli.sigma,
        save_interval=env_cfg.sim2real.cmaes.save_interval if args_cli.save_interval is None else args_cli.save_interval,
        save_optimization_process=env_cfg.sim2real.cmaes.save_optimization_process,
        segment_edges_hz=segment_edges,
        sweep_kind=env_cfg.sim2real.cmaes.sweep_kind,
    )

    if args_cli.evaluate_params:
        evaluation_params = torch.load(args_cli.evaluate_params, map_location=env.unwrapped.device, weights_only=True).flatten()
        if evaluation_params.numel() != bounds_params.shape[0] or not torch.isfinite(evaluation_params).all():
            raise ValueError("Invalid evaluation parameter vector")
        evaluation_params = convert_delay_units(evaluation_params, args_cli.input_delay_step_ms, timing["delay_step_ms"])
        if not 0 <= evaluation_params[-1] <= original_bounds[-1, 1]:
            raise ValueError("Evaluation delay outside the parameter bounds")
        opt.sim_params[:] = evaluation_params.unsqueeze(0)
        print(f"[evaluation] Exact parameter replay: {args_cli.evaluate_params}; no optimization")

    env.reset()
    opt.update_simulator(articulation, sim_joint_ids, initial_dof_pos)

    counter = 0
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # compute zero actions
            opt.tell(env.unwrapped.scene.articulations["robot"].data.joint_pos[:, sim_joint_ids], measured_dof_pos[counter, :].unsqueeze(0).repeat(env.unwrapped.num_envs, 1))
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            actions[:, sim_joint_ids] = target_dof_pos[counter, :].unsqueeze(0).repeat(env.unwrapped.num_envs, 1)
            # apply actions
            env.step(actions)
            counter += 1
            if counter % 400 == 0:
                print(f"[INFO]: Step {counter * sim_dt:.1f} / {time_data[-1]:.1f} seconds ({counter / time_steps * 100:.1f} %)")
            if counter >= time_steps:
                if args_cli.s800_multirate:
                    drive = articulation.actuators["joints"]
                    ticks = env_cfg.decimation * time_steps
                    if (drive.physics_ticks, drive.pd_ticks) != (ticks, (ticks+1)//2):
                        raise RuntimeError("Inconsistent multirate clock")
                    print(f"[multirate] physics={drive.physics_ticks} PD={drive.pd_ticks} samples={counter}")
                print("[INFO]: Reached the end of the trajectory, exiting.")
                counter = 0
                if args_cli.evaluate_params:
                    evaluation_dir = Path(opt.writer.log_dir)
                    torch.save(evaluation_params.cpu(), evaluation_dir / "evaluated_params.pt")
                    torch.save(opt.sim_dof_pos_buffer[0].cpu(), evaluation_dir / "evaluated_trajectory.pt")
                    residual = opt.sim_dof_pos_buffer[0] - measured_dof_pos - evaluation_params[3*len(joint_order):4*len(joint_order)]
                    evaluation_score = residual[:, selected].square().sum(dim=1).mean().item()
                    print(f"[evaluation] score={evaluation_score:.12g}; results={evaluation_dir}")
                    break
                opt.evolve()
                if opt.finished():
                    break
                env.reset()
                opt.update_simulator(env.unwrapped.scene["robot"], sim_joint_ids, initial_dof_pos)
    # close optimizer
    opt.close()
    # close the simulator
    env.close()

    if args_cli.floor_test:
        _s = opt.scores_buffer[0]                     # 第 1 代全种群的分数
        _best, _worst = _s.min().item(), _s.max().item()
        _n_j = len(selected)
        _rms = (_best / max(_n_j, 1)) ** 0.5          # 折成逐关节 RMS 残差 [rad]
        _at_floor = int((_s < 1e-10).sum())
        print("\n" + "=" * 72)
        print(f"[floor_test] 真值原样放进 {_s.numel()} 个环境，只跑 1 代：")
        print(f"    损失  min {_best:.3e}  max {_worst:.3e}   （{_n_j} 个关节的平方误差和，rad²）")
        print(f"    折算  逐关节 RMS 残差 {_rms:.3e} rad")
        print(f"    达到浮点地板(<1e-10) 的样本：{_at_floor}/{_s.numel()}")

        # ── 残差的时间结构：区分「口径不一致」与「数据里有非光滑事件」 ──────
        # 口径不一致 ⇒ 残差从第 0 步就存在、且随时间平稳；
        # 非光滑事件（限位冲击/自碰撞/自激）⇒ **开局几十步仍在浮点地板**，
        # 到某一刻被冲击炸开，之后再衰减。后者不是流程的错，是激励设计的错。
        _bi = int(torch.argmin(_s).item())
        _sim_best = opt.sim_dof_pos_buffer[_bi].cpu()                 # (T, n)
        _real = data["dof_pos"].cpu() + _gt["bias"].unsqueeze(0)      # 真实位置 = 记录值 + 零位
        _res = (_sim_best - _real)[:, selected].abs()
        _w = max(1, int(0.05 * _res.shape[0]))                        # 前 5% 步（约 1 s）
        _early = float(_res[:_w].pow(2).mean().sqrt())
        _late = float(_res[-_w:].pow(2).mean().sqrt())
        _per_step = _res.pow(2).mean(1).sqrt()
        # 注意 argmax 不支持 Bool 张量（torch 会报 "argmax_cpu not implemented for 'Bool'"），
        # 用 nonzero 取第一个 True 的下标。
        _mask = _per_step > max(50 * _early, 1e-6)
        _jump = int(torch.nonzero(_mask)[0].item()) if bool(_mask.any()) else -1
        print(f"    时间结构  开局 5% 时段 RMS {_early:.2e} rad   末段 {_late:.2e} rad")
        if _jump >= 0:
            print(f"              首次冲击（残差跳出 50×开局）出现在第 {_jump} 步 "
                  f"= {float(data['time'][_jump]):.2f} s")
        print("              开局吻合只验证初期时序；是否通过以完整轨迹损失为准。")

        # 判定看 min：口径一致时**存在**一组参数能逐位复现数据。用 max 判会被整数量化
        # 误伤 —— 框收缩到真值 ±1e-6 时，若真值压在延时格子边界上，一半样本会取到相邻的
        # 整数延时，损失差好几个数量级（那是取整方式的问题，不是口径不一致）。
        if _best < 1e-10:
            print("    ✓ PASS —— 采集与拟合口径一致（时间对齐/零偏/延时/初始状态）")
            if _at_floor < _s.numel():
                print(f"    （{_s.numel() - _at_floor} 个样本未达到阈值，仍需检查数值敏感性及接触/限位事件。）")
        else:
            print("    ✗ FAIL —— 全程回放未达到一致性阈值，请先检查以下原因：")
            print("      · 数据是用**别的 cfg** 采的（增益/URDF/sim_dt 改过之后没重采）")
            print("      · 初始状态或时间对齐差一步（des_dof_pos 与 dof_pos 错位）")
            print("      · 代码里的真值常量与注入值不一致（本检查读的是数据里的 gt，不是常量）")
            print("      · 接触/限位事件，或动力学对参数微扰的敏感性")
            # 同上面的理由：raise SystemExit 的退出码会被 Isaac 的清理压回 0，
            # 直接调用 fit.py --floor_test 的人会以为通过了。
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        print("=" * 72)

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
