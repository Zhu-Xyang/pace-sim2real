"""S800 Step 2.5: nine independent PACE optimizers in one multirate scene.

Run from the project root. Validation replicas continuously evaluate the
previous generation's best physical parameters and never enter CMA-ES.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiment_utils import (
    actuator_metadata, configure_s800_multirate, expand_fit_bounds, multirate_metadata,
    select_leg_sweep, validate_recording,
)

CAPTURES = {
    "high_kp": ("1795764238602810761_2467", 300., 22.565),
    "low_kp": ("1795765000649766666_3531", 100., 22.565),
    "high_kd": ("1795764620485501818_3070", 200., 33.8475),
}
DELAYS = {"A_free": None, "B_10ms": 10, "C_15ms": 15}
CELLS = [(case, source) for case in DELAYS for source in CAPTURES]
PRIOR = ROOT / "data/priors/hip_roll_unfitted_xml.pt"


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def table(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue())


def load_data(names, ix):
    datasets = {}
    for key, (uid, kp, kd) in CAPTURES.items():
        path = ROOT / f"data/s800_real/chirp_{uid}_hip_roll_{key}/pace_hip_roll_command.pt"
        d = torch.load(path, map_location="cpu", weights_only=True)
        rec = d["experiment"]
        if (d["joint_names"] != names or d["capture_status"]["result"] != "complete"
                or d["quality"]["partial_diagnostic"] or len(d["time"]) != 4400
                or rec["leg_sweep"] != "hip_roll" or rec["runtime_simulation"] is not False
                or "gt" in d or rec["physics_dt"] != .005 or rec["decimation"] != 1):
            raise ValueError(f"Unexpected recording: {path}")
        for attr, value in (("kp", kp), ("kd", kd)):
            torch.testing.assert_close(rec[attr][ix], torch.full((2,), value))
        if datasets:
            first = datasets["high_kp"]
            if not torch.equal(first["des_dof_pos"], d["des_dof_pos"]):
                raise ValueError("Shared sweep requires identical full-body target positions")
        d["recording_path"] = str(path)
        datasets[key] = d
    return datasets


def params_for_case(original, ix, prior, fixed):
    """Same normalization and XML prior as Step 1. The input delay is in 5 ms ticks."""
    bounds = expand_fit_bounds(original, ix, 3.)
    warm = prior.clone()
    warm[-1] *= 5
    n = (len(prior) - 1) // 4
    frozen = [i for i in range(4*n) if i % n not in ix]
    bounds[frozen, 0] = torch.minimum(bounds[frozen, 0], warm[frozen])
    bounds[frozen, 1] = torch.maximum(bounds[frozen, 1], warm[frozen])
    if fixed is not None:
        warm[-1] = fixed
        bounds[-1] = torch.tensor([fixed-.001, fixed+.001])
    if not torch.isfinite(warm).all() or not ((bounds[:, 0] <= warm) & (warm <= bounds[:, 1])).all():
        raise ValueError("Invalid initial parameter vector")
    return bounds, warm


def publish(out, generation, best, cross, ix, n, timing):
    param_rows, cross_rows, spread = [], [], []
    for j, (case, source) in enumerate(CELLS):
        score, best_gen, p = best[j]
        row = dict(case=case, source=source, generation=generation, best_generation=best_gen,
                   fit_deg=math.degrees(math.sqrt(score/2)), delay_ms=round(p[-1].item()))
        for b, name in enumerate(("armature", "viscous", "friction", "bias")):
            for side, idx in zip(("L", "R"), ix):
                row[f"{name}_{side}"] = p[n*b+idx].item()
        param_rows.append(row)
        if cross is not None:
            cross_rows.append(dict(case=case, source=source, generation=generation,
                                   **dict(zip(CAPTURES, cross[j].tolist()))))
    # Spread across the three independently fitted PDs, separated by side.
    for case in DELAYS:
        block = [r for r in param_rows if r["case"] == case]
        for field in ("armature", "viscous", "friction"):
            for side in ("L","R"):
                values = [r[f"{field}_{side}"] for r in block]
                spread.append(dict(case=case, parameter=field, side=side, generation=generation,
                    minimum=min(values), maximum=max(values), range=max(values)-min(values)))
    table(out/"parameters.csv", param_rows)
    table(out/"spread.csv", spread)
    if cross is not None:
        table(out/"cross_deg.csv", cross_rows)
    lines = [f"# S800 HIP_ROLL · Step 2.5 · {generation} 代", "",
             "物理 1000 Hz，PD 500 Hz，指令和计分 200 Hz。延迟单位为 ms。各组独立搜索，取截至该代的历史最佳参数。", "",
             "|实验|参数来源|最佳代|延迟|惯量 L/R|黏性阻尼 L/R|库仑摩擦 L/R|拟合 RMSE (°)|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in param_rows:
        values = [f"{r[k+'_L']:.5f}/{r[k+'_R']:.5f}" for k in ("armature","viscous","friction")]
        lines.append(f"|{r['case']}|{r['source']}|{r['best_generation']}|{r['delay_ms']}|"
                     + "|".join(values) + f"|{r['fit_deg']:.5f}|")
    if cross is not None:
        lines.extend(["", "## 重新回放的双侧 RMSE（°）", "",
                      "列为目标增益，行内固定全部来源参数。对角线在独立仿真位置重放，可能与拟合值略有不同。", "",
                      "|实验|来源|高 Kp|低 Kp|高 Kd|", "|---|---|---:|---:|---:|"])
        for row in cross_rows:
            lines.append(f"|{row['case']}|{row['source']}|" + "|".join(f"{row[g]:.5f}" for g in CAPTURES) + "|")
        lines.extend(["", "## 相比自由延迟的变化", "",
                      "惯量极差按单侧三套辨识结果的最大值减最小值计算。跨工况均值排除三项同工况回放。", "",
                      "|实验|惯量极差 L / R|六项跨工况均值 (°)|最大误差 (°)|", "|---|---:|---:|---:|"])
        for case in DELAYS:
            ranges = [r["range"] for r in spread if r["case"]==case and r["parameter"]=="armature"]
            errors = [r[g] for r in cross_rows if r["case"]==case for g in CAPTURES if g != r["source"]]
            lines.append(f"|{case}|{ranges[0]:.6f} / {ranges[1]:.6f}|{sum(errors)/6:.5f}|{max(errors):.5f}|")
    lines.extend(["", timing, "", "固定延迟后极差缩小可以提示补偿关系，不能单独确定真实硬件时延。"])
    atomic(out/"report.md", "\n".join(lines)+"\n")


def run(args):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401
    from pace_sim2real import CMAESOptimizer

    out = args.output
    pop = args.population
    arms = args.profile == "arms"
    if arms:
        from experiments.hip_roll import step25_arms
        cells = [(case, src) for case in DELAYS for src in step25_arms.SOURCES]
        recordings = step25_arms.TARGETS
        prior_file = step25_arms.PRIOR
    else:
        cells, recordings, prior_file = CELLS, CAPTURES, PRIOR
    fit_count = len(cells)*pop
    num_targets = len(recordings)
    replicas = len(cells)*num_targets
    # The replay slots use the TARGET's gains, commands and initial position.
    targets = [s for _, s in cells for _ in range(pop)] + [s for _ in cells for s in recordings]
    task = "Isaac-Pace-S800-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=len(targets))
    cfg.seed = 0
    if arms:
        data, ix = step25_arms.load_arms(cfg)
    else:
        ix = select_leg_sweep(cfg.sim2real.joint_order, "hip_roll")
        data = load_data(cfg.sim2real.joint_order, ix)
    names = cfg.sim2real.joint_order
    n = len(names)
    first = data[cells[0][1]]
    configure_s800_multirate(cfg, first, "torque")
    base = cfg.scene.robot.actuators["joints"]
    for attr, key in (("stiffness", "kp"), ("damping", "kd")):
        setattr(base, attr, {k: float(first["experiment"][key][i]) for i, k in enumerate(names)
                             if not arms or "WRIST_" not in k})
    env = gym.make(task, cfg=cfg)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    ids = torch.tensor([robot.joint_names.index(k) for k in names], device=device, dtype=torch.int32)
    sim_order = torch.tensor([names.index(k) for k in robot.joint_names], device=device)
    order = torch.tensor([list(recordings).index(k) for k in targets], device=device)
    source_indices = [list(recordings).index(k) for _, k in cells]
    drives = [(drive, sim_order[drive.joint_indices]) for drive in robot.actuators.values()]
    gains = {}
    for attr, key in (("stiffness", "kp"), ("damping", "kd")):
        values = torch.stack([d["experiment"][key] for d in data.values()]).to(device)
        gains[attr] = values[order]
    steps = (512 if arms else 64) if args.smoke else len(first["time"])
    command = torch.stack([d["des_dof_pos"][:steps] for d in data.values()]).to(device)
    real = torch.stack([d["dof_pos"][:steps] for d in data.values()]).to(device)
    initial = real[order, 0]
    observed = real[:, :, ix]
    prior = torch.load(prior_file, map_location="cpu", weights_only=True)
    original = cfg.sim2real.bounds_params.cpu()

    def report(generation, best, joint_deg, timing):
        if arms:
            step25_arms.publish_arms(out, generation, best, joint_deg, ix, names, timing, cells, table, atomic)
        else:
            rms = None if joint_deg is None else joint_deg.square().mean(-1).sqrt()
            publish(out, generation, best, rms, ix, n, timing)

    opts = []
    for case, source in cells:
        fixed = DELAYS[case]
        bounds, warm = params_for_case(original, ix, prior, fixed)
        d = dict(data[source])
        if args.smoke:
            for k, v in d.items():
                if torch.is_tensor(v) and v.ndim and len(v) == len(first["time"]):
                    d[k] = v[:steps]
        d["fit"] = dict(timing=multirate_metadata(), delay_mode="torque", fix_delay=fixed,
                        seed=0, leg_sweep=None if arms else "hip_roll", wrist_hold=arms, groups=[args.profile], fitted_joints=ix,
                        partial_diagnostic=args.smoke, data_file=d["recording_path"],
                        bounds_scale=3., sigma=.5, warm_start=str(prior_file), input_delay_step_ms=5,
                        population=pop, max_iterations=args.iterations, preserve_unfitted_prior=True,
                        fix_bias=None, original_bounds=original, usd_path=cfg.scene.robot.spawn.usd_path)
        opts.append(CMAESOptimizer(bounds=bounds.to(device), population_size=pop,
                    log_dir=out/case/source, joint_order=names, max_iteration=args.iterations,
                    data=d, device=device, epsilon=0., sigma=.5, save_interval=10,
                    segment_edges_hz=(), groups={args.profile:ix}, active_groups=[args.profile],
                    warm_start=warm, opt_delay=fixed is None, loss_joints=ix, seed=0))

    def status(msg):
        line = f"{datetime.now():%F %T}  {msg}"
        atomic(out/"status.txt", line+"\n")
        print("[step25]", line, flush=True)

    # The same PACE parameter writer sets motor properties, encoder bias, and
    # delay queues for all populations and cross-replays simultaneously.
    writer = SimpleNamespace(device=device, armature_idx=slice(0,n), damping_idx=slice(n,2*n),
                             friction_idx=slice(2*n,3*n), bias_idx=slice(3*n,4*n), delay_idx=4*n)
    best = [None] * len(cells)
    elapsed = []
    with torch.inference_mode():
        for gen in range(1, args.iterations+2):
            started = time.monotonic()
            final = gen > args.iterations
            train = torch.cat([opt.sim_params for opt in opts])
            validation = (torch.stack([entry[2] for entry in best]).to(device) if gen > 1
                          else train[::pop])
            writer.sim_params = torch.cat((train, validation.repeat_interleave(num_targets, dim=0)))
            env.reset()
            for drive, indices in drives:
                for attr, values in gains.items():
                    getattr(drive, attr).copy_(values[:, indices])
            CMAESOptimizer.update_simulator(writer, robot, ids, initial)
            if gen == 1:
                meta = actuator_metadata(env, cfg, ids, "torque")
                for j, d in enumerate(data.values()):
                    for attr, key in (("stiffness","kp"), ("damping","kd")):
                        values = torch.empty(n, device=device)
                        for drive, indices in drives:
                            values[indices] = getattr(drive, attr)[fit_count + j]
                        meta[key] = values.cpu()
                    validate_recording(d, names, ix, meta, allow_real_delay_override=True, s800_multirate=True)
                print(f"[step25] verified {num_targets} recordings", multirate_metadata(), flush=True)
            for j, (case, _) in enumerate(cells):
                if DELAYS[case] is not None and not torch.all(train[j*pop:(j+1)*pop,-1] == DELAYS[case]):
                    raise RuntimeError("fixed delay changed")
            actions = torch.zeros(env.action_space.shape, device=device)
            check = torch.empty(replicas, steps, len(ix), device=device)
            for frame in range(steps):
                if frame % 1100 == 0:
                    eta = (f"  {sum(elapsed)/len(elapsed):.1f} s/gen  ETA "
                           f"{(args.iterations+2-gen)*sum(elapsed)/len(elapsed)/3600:.2f} h" if elapsed else "")
                    label = "final replay" if final else f"generation {gen}/{args.iterations}"
                    status(f"{label}  frame {frame}/{steps}{eta}")
                q = robot.data.joint_pos[:,ids]
                if not final:
                    for j, opt in enumerate(opts):
                        opt.sim_dof_pos_buffer[:,frame] = q[j*pop:(j+1)*pop]
                check[:,frame] = q[fit_count:][:,ix]
                actions[:,ids] = command[order, frame] if arms else command[0, frame]
                env.step(actions)
            if any((d.physics_ticks,d.pd_ticks)!=(5*steps,(5*steps+1)//2) for d, _ in drives):
                raise RuntimeError("Physics / PD timing mismatch or reset mid-trajectory")
            if gen > 1:
                check = check.reshape(len(cells),num_targets,steps,len(ix))
                bias = validation[:,3*n:4*n][:,ix]
                errors = check - observed[None] - bias[:,None,None,:]
                cross = torch.rad2deg(errors.square().mean(2).sqrt()).cpu()
                if not torch.isfinite(cross).all():
                    raise ValueError("Nonfinite cross-replay")
                report(gen-1, best, cross, "最终回放完成" if final else "中间结果，优化仍在进行")
                if final:
                    torch.save(dict(params=validation.cpu(), trajectory=check.cpu(), measured=observed.cpu(),
                                    cells=cells, targets=list(recordings), joint_order=names, fitted_joints=ix, timing=multirate_metadata()),
                               out/"final_cross.pt")
                    break
            for j, opt in enumerate(opts):
                case, source = cells[j]
                diff = opt.sim_dof_pos_buffer[:,:,ix] - observed[source_indices[j]] - opt.sim_params[:,3*n:4*n][:,None,ix]
                opt.scores = diff.square().sum((1,2))
                opt.scores_counter = steps
                if not torch.isfinite(opt.scores).all():
                    raise ValueError(f"Nonfinite scores for {case}/{source}")
                score = float(opt.scores.min())/steps
                opt.evolve()
                if best[j] is None or score < best[j][0]:
                    best[j] = (score, gen, opt._last_best_params.clone())
                    directory = out/case/source
                    for name, tensor in (("historical_best_params",best[j][2]),
                                         ("historical_best_trajectory",opt._last_best_trajectory)):
                        tmp = directory/(name+".tmp")
                        torch.save(tensor,tmp)
                        tmp.replace(directory/(name+".pt"))
                if gen==args.iterations:
                    opt.finished()
            if gen == 1:
                report(gen, best, None, "第一代，等待交叉回放")
            elapsed = (elapsed+[time.monotonic()-started])[-10:]
            status(f"completed {gen}/{args.iterations} in {elapsed[-1]:.1f}s  "
                   f"physics={drive.physics_ticks} pd={drive.pd_ticks} loss_samples={steps}")
    for opt in opts:
        opt.close()
    env.close()
    status(f"DONE {args.iterations}/{args.iterations}, {replicas} cross-replays")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--population",type=int,default=256)
    parser.add_argument("--iterations",type=int,default=1000)
    parser.add_argument("--profile", choices=("hip_roll", "arms"), default="hip_roll")
    parser.add_argument("--smoke",action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.population < 2 or args.iterations < 1:
        parser.error("Invalid population or iteration count")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    atomic(args.output/"status.txt","Starting Isaac Lab\n")
    log = (args.output/"run.log").open("a", buffering=1)
    os.dup2(log.fileno(),1)
    os.dup2(log.fileno(),2)
    try:
        launcher = AppLauncher(args)
        run(args)
    except BaseException:
        traceback.print_exc()
        atomic(args.output/"status.txt","FAILED - see run.log\n")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    launcher.app.close()


if __name__ == "__main__":
    main()
