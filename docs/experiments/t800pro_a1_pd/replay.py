"""Offline T800Pro NoDR evaluation. Run from whole_body_tracking in env_isaaclab."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--motion", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
parser.add_argument("--mode", choices=("implicit", "explicit"), required=True)
parser.add_argument("--hz", type=int, choices=(200, 500), required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.utils.math import quat_error_magnitude, yaw_quat
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import whole_body_tracking.tasks  # register tasks
from whole_body_tracking.tasks.tracking.config.t800pro.agents.rsl_rl_ppo_cfg import T800ProNoDRFlatPPORunnerCfg
from whole_body_tracking.tasks.tracking.config.t800pro.flat_env_cfg import T800ProFlatNoDREnvCfg


def make_config():
    cfg = T800ProFlatNoDREnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.sim.dt = 1 / args.hz
    cfg.sim.render_interval = cfg.decimation = args.hz // 50
    cfg.episode_length_s = 60.
    cfg.scene.foot_forces.update_period = cfg.sim.dt
    cfg.scene.foot_forces.history_length = cfg.decimation
    cfg.scene.contact_forces.update_period = cfg.sim.dt
    m = cfg.commands.motion
    m.motion_file = str(args.motion.resolve())
    m.use_adaptive_sampling = False
    m.hold_start_steps = m.hold_end_steps = 0
    m.debug_vis = False
    for term in ("anchor_pos", "anchor_ori", "ee_body_pos", "anchor_yaw"):
        setattr(cfg.terminations, term, None)
    for key, a in cfg.scene.robot.actuators.items():
        assert a.min_delay == a.max_delay == 0
        if args.mode == "explicit":
            cfg.scene.robot.actuators[key] = IdealPDActuatorCfg(
                joint_names_expr=a.joint_names_expr, stiffness=a.stiffness, damping=a.damping,
                effort_limit=a.effort_limit_sim, effort_limit_sim=a.effort_limit_sim,
                velocity_limit_sim=a.velocity_limit_sim, armature=a.armature,
                friction=a.friction, dynamic_friction=a.dynamic_friction, viscous_friction=a.viscous_friction,
            )
    return cfg


def run():
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = make_config()
    agent = T800ProNoDRFlatPPORunnerCfg()
    agent.device = args.device
    env = RslRlVecEnvWrapper(gym.make("Tracking-Flat-T800Pro-NoDR-v0", cfg=cfg))
    raw = env.unwrapped
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=raw.device)
    runner.load(str(args.checkpoint), load_optimizer=False)
    actor = runner.get_inference_policy(device=raw.device)
    m = raw.command_manager.get_term("motion")
    robot = raw.scene["robot"]
    n = m.motion.time_step_total
    assert np.isclose(raw.step_dt, .02) and np.isclose(np.load(args.motion)["fps"].item(), 50)
    print("PD TEST", args.mode, args.hz, n, robot.joint_names, flush=True)
    name = f"{args.mode}_{args.hz}"
    for kind in ["closed", "fixed"]:
        if kind == "closed":
            obs = env.get_observations()
        else:
            obs, _ = env.reset()
            with np.load(args.out / "implicit_200_closed.npz") as ref:
                assert list(ref["names"]) == robot.joint_names
                fixed = torch.as_tensor(ref["actions"], device=raw.device)
        rows = []
        initial = torch.cat((robot.data.root_state_w, robot.data.joint_pos, robot.data.joint_vel), 1)
        with torch.no_grad():
            # Frame zero is the initial state. The next step after frame n-1 wraps to zero.
            for i in range(n - 1):
                action = actor(obs) if kind == "closed" else fixed[i:i+1].clone()
                obs, _, done, _ = env.step(action)
                rows.append(dict(
                    frame=m.time_steps, reset=done, actions=action, target=robot.data.joint_pos_target,
                    q=robot.data.joint_pos, reference=m.joint_pos,
                    body_m=(m.body_pos_relative_w-m.robot_body_pos_w).norm(dim=-1).mean(1),
                    anchor_m=(m.anchor_pos_w-m.robot_anchor_pos_w).norm(dim=1),
                    dz=(m.anchor_pos_w-m.robot_anchor_pos_w)[:, 2],
                    yaw=quat_error_magnitude(yaw_quat(m.anchor_quat_w), yaw_quat(m.robot_anchor_quat_w)),
                    foot_N=raw.scene.sensors["foot_forces"].data.net_forces_w_history.norm(dim=-1).amax(1),
                ))
                rows[-1] = {k: v[0].clone() for k, v in rows[-1].items()}
        out = {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
        assert np.array_equal(out["frame"], np.arange(1,n)) and not out["reset"].any()
        assert all(np.isfinite(v).all() for v in out.values())
        np.savez_compressed(args.out / f"{name}_{kind}.npz", **out,
                            initial=initial.cpu().numpy(), names=robot.joint_names)
        print("RESULT", name, kind, "joint RMSE deg", np.rad2deg(np.mean((out["q"]-out["reference"])**2)**.5),
              "body mm", np.mean(out["body_m"])*1000, "max |dz|", np.abs(out["dz"]).max(), flush=True)
    env.close()


if __name__ == "__main__":
    run()
    app.close()
