"""Offline HIP_ROLL sensitivity experiment. Replay fixed parameters only.

For each PD recording evaluate three parameter anchors in parallel, symmetric
perturbations, discrete lag neighbours, and all swaps of five parameter groups
between each source and this target. Does not call a fitting routine.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT

REPORTS = ROOT / "docs/reports/s800_real"
OUT = REPORTS / "hip_roll_fim_20261215"
SOURCES = {
    "high_kp": "26_11_28_10-24-19",
    "low_kp": "26_11_28_21-39-25",
    "high_kd": "26_11_29_19-32-46",
}
STEPS = (.005, .005, .1, .1, .1, .1, .002, .002)


def load(group, name):
    directory = REPORTS / f"hip_roll_{group}_free_bias_delay_fit_{SOURCES[group]}"
    return torch.load(directory / (name + ".pt"), map_location="cpu", weights_only=True)


def design(target, indices, width):
    """Case names identify anchors, sensitivity steps and group-swap bit masks."""
    columns = [k * width + i for k in range(4) for i in indices] + [4 * width]
    anchors = {g: load(g, "historical_best_params_from_tensorboard") for g in SOURCES}
    frozen = [i for i in range(4 * width) if i not in columns]
    cases = {}
    for g, p in anchors.items():
        assert torch.equal(p[frozen], anchors[target][frozen])
        cases[g] = p
        for scale in (0.5, 1, 2):
            for k, step in enumerate(STEPS):
                for sign in (-1, 1):
                    trial = p.clone()
                    trial[columns[k]] += sign * scale * step
                    cases[f"{g}/{scale}/{k}/{sign}"] = trial
        for sign in (-1, 1):
            trial = p.clone()
            trial[-1] = p[-1].round() + sign
            cases[f"{g}/delay/{sign}"] = trial
        if g != target:
            for mask in range(32):
                trial = p.clone()
                for k, col in enumerate(columns):
                    if mask & (1 << (k // 2)):
                        trial[col] = anchors[target][col]
                cases[f"{g}/swap/{mask}"] = trial
    params = torch.stack(list(cases.values()))
    assert params.isfinite().all() and (params[:, :3 * width] >= 0).all()
    return list(cases), params, columns


def replay(target, device, repeat_check):
    import gymnasium as gym
    import numpy as np
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401
    from pace_sim2real import CMAESOptimizer
    from experiment_utils import configure_delay, actuator_metadata, validate_recording, select_leg_sweep

    data = load(target, "snapshot_config")
    recorded, names = data["experiment"], data["joint_order"]
    ix = select_leg_sweep(names, "hip_roll")
    n = len(names)
    for g in SOURCES:
        src = load(g, "snapshot_config")
        assert src["joint_order"] == names and src["fit"]["fitted_joints"] == ix
        assert src["fit"]["delay_mode"] == "torque" and src["fit"]["usd_path"] == data["fit"]["usd_path"]
        assert src["capture_status"]["result"] == "complete" and not src["fit"]["partial_diagnostic"]
        assert torch.equal(src["des_dof_pos"], data["des_dof_pos"])
    keys, p, cols = design(target, ix, n)
    if repeat_check:
        # Keep the same robot and recorded signals. Vary the location in the
        # parallel scene, since a small numerical change can affect contacts.
        subset = ['low_kp/swap/' + str(k) for k in (0, 1, 2, 4, 8, 16, 31)]
        order = [k for r in range(6) for k in (subset[r:] + subset[:r])]
        p = p[[keys.index(k) for k in order]]
        keys = order
    task = "Isaac-Pace-S800-v0"
    cfg = parse_env_cfg(task, device=device, num_envs=len(p))
    cfg.seed = 0
    cfg.scene.ground = cfg.scene.sky_light = None  # same suspended setup as Step 1
    assert list(cfg.sim2real.joint_order) == names
    assert Path(cfg.scene.robot.spawn.usd_path).name == Path(data["fit"]["usd_path"]).name
    cfg.sim.dt = recorded["physics_dt"]
    cfg.decimation = recorded["decimation"]
    for attr, key in [("stiffness", "kp"), ("damping", "kd")]:
        setattr(cfg.scene.robot.actuators["joints"], attr, dict(zip(names, recorded[key].tolist())))
    configure_delay(cfg, "torque")
    env = gym.make(task, cfg=cfg)
    robot = env.unwrapped.scene["robot"]
    device = env.unwrapped.device
    ids = torch.tensor([robot.joint_names.index(name) for name in names], device=device, dtype=torch.int32)
    validate_recording(data, names, ix, actuator_metadata(env, cfg, ids, "torque"),
                       allow_real_delay_override=True)
    # Use only PACE's physics writer, without constructing the optimizer.
    fixed = SimpleNamespace(sim_params=p.to(device), device=device,
                            armature_idx=slice(0, n), damping_idx=slice(n, 2*n),
                            friction_idx=slice(2*n, 3*n), bias_idx=slice(3*n, 4*n), delay_idx=4*n)
    obs, cmd = data["dof_pos"].to(device), data["des_dof_pos"].to(device)
    env.reset()
    CMAESOptimizer.update_simulator(fixed, robot, ids, obs[0].repeat(len(p), 1))
    physical = torch.empty(len(p), len(obs), 2, device=device)
    with torch.inference_mode():
        actions = torch.zeros(env.action_space.shape, device=device)
        for i in range(len(obs)):
            physical[:, i] = robot.data.joint_pos[:, ids][:, ix]
            actions[:, ids] = cmd[i].expand(len(p), -1)
            _, _, terminated, truncated, _ = env.step(actions)
            if torch.any(terminated | truncated):
                raise RuntimeError(f"Unexpected episode reset at sample {i}")
            if i % 1000 == 0:
                print("CHECK", target, i, len(p))
    env.close()
    assert physical.isfinite().all()
    q = physical.cpu() - p[:, None, 3*n:4*n][:, :, ix]
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_repeats" if repeat_check else ""
    np.savez_compressed(OUT / (target + suffix + ".npz"), cases=keys, time=data["time"].numpy(),
                        params=p[:, cols].numpy(), steps=STEPS, observed=obs.cpu()[:, ix].numpy(),
                        predicted=q.numpy(), command=cmd.cpu()[:, ix].numpy(),
                        kp=recorded["kp"][ix].numpy(), kd=recorded["kd"][ix].numpy(), device=str(device))
    print("RESULT", target, len(keys), q.shape)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=SOURCES)
    parser.add_argument("--repeat-check", action="store_true", help="High Kp only, repeat the low Kp transfers")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.repeat_check and args.target != "high_kp":
        parser.error("--repeat-check requires high_kp")
    launcher = AppLauncher(args)
    try:
        replay(args.target, args.device, args.repeat_check)
    finally:
        launcher.app.close()
