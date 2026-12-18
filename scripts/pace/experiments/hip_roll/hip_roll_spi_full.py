"""Independent, uninterrupted 22 s S800 replays for PACE and segmented fits."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiment_utils import actuator_metadata, validate_recording
from experiments.hip_roll.hip_roll_spi_data import extra_recordings
from experiments.hip_roll.hip_roll_step32 import N, ROOT, setup, status, table


BASELINES = ("high_kp", "low_kp", "high_kd")
TARGETS = BASELINES + ("mid_kp", "holder")
REPLICAS = 2


def load_fitted(path):
    if path is None:
        return {}
    fitted = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(fitted, dict) or not fitted:
        raise ValueError("--fitted must contain a nonempty dict of named parameter vectors")
    for name, p in fitted.items():
        if not isinstance(name, str) or not name.strip() or name in BASELINES:
            raise ValueError(f"Invalid or reserved fitted model label {name!r}")
        if not isinstance(p, torch.Tensor) or p.shape != (89,) or not p.is_floating_point():
            raise ValueError(f"{name}: expected a floating 89-vector")
        if not torch.isfinite(p).all() or not torch.isclose(p[-1], p.new_tensor(10.), atol=.001):
            raise ValueError(f"{name}: expected finite parameters with delay fixed at 10 ms")
    return fitted


@torch.inference_mode()
def replay(s, fitted, out):
    from pace_sim2real import CMAESOptimizer

    s.records.update(extra_recordings(s.names, s.ix))
    records = [s.records[k] for k in TARGETS]
    models = {k: s.models["B_10ms"][k] for k in BASELINES}
    models.update(fitted)
    params = torch.stack(list(models.values())).float()
    if (not torch.isfinite(params).all() or (params < s.bounds[:, 0] - 1e-6).any()
            or (params > s.bounds[:, 1] + 1e-6).any() or not (params[:, -1].round() == 10).all()):
        raise ValueError("Parameters outside the PACE bounds or incompatible delay")
    params[:, -1] = 10.
    n = len(s.names)
    shape = REPLICAS, len(models), len(records)
    if n != 22 or s.env.unwrapped.num_envs != np.prod(shape):
        raise ValueError("Unexpected S800 environment layout")
    if any(len(d["time"]) != N for d in records):
        raise ValueError(f"Expected {N} frames per recording")

    # Flatten in replica, model, recording order. A separate environment owns
    # each trajectory, including its PD clock, held effort and delay queue.
    order = torch.arange(len(records), device=s.device).repeat(REPLICAS * len(models))
    p = params.to(s.device).repeat_interleave(len(records), dim=0).repeat(REPLICAS, 1)
    s.env.reset()
    attrs = (("stiffness", "kp"), ("damping", "kd"))
    for attr, key in attrs:
        gains = torch.stack([d["experiment"][key] for d in records]).to(s.device)
        getattr(s.drive, attr).copy_(gains[order][:, s.drive_ix])
    writer = SimpleNamespace(sim_params=p, device=s.device, armature_idx=slice(0, n),
                             damping_idx=slice(n, 2*n), friction_idx=slice(2*n, 3*n),
                             bias_idx=slice(3*n, 4*n), delay_idx=4*n)
    initial = torch.stack([d["dof_pos"][0] for d in records]).to(s.device)
    # PACE adds candidate bias to the encoder position and sets all velocities to zero.
    CMAESOptimizer.update_simulator(writer, s.robot, s.ids, initial[order])
    meta = actuator_metadata(s.env, s.cfg, s.ids, "torque")
    for j, d in enumerate(records):
        for attr, key in attrs:
            meta[key][s.drive_ix.cpu()] = getattr(s.drive, attr)[j].cpu()
        validate_recording(d, s.names, s.ix, meta, allow_real_delay_override=True, s800_multirate=True)

    command = torch.stack([d["des_dof_pos"] for d in records], dim=1).to(s.device)
    actions = torch.zeros(s.env.action_space.shape, device=s.device)
    physical = torch.empty(len(order), N, n, device=s.device)
    for frame in range(N):
        if frame % 1100 == 0:
            status(out, f"full replay frame {frame}/{N}")
        physical[:, frame] = s.robot.data.joint_pos[:, s.ids]
        actions[:, s.ids] = command[frame, order]
        s.env.step(actions)
    if (s.drive.physics_ticks, s.drive.pd_ticks) != (5*N, 5*N//2):
        raise RuntimeError("Physics or PD clock mismatch, possible reset during replay")
    if not torch.isfinite(physical).all():
        raise ValueError("Nonfinite full-trajectory simulation")
    encoder = physical[:, :, s.ix] - p[:, None, 3*n:4*n][:, :, s.ix]
    observed = torch.stack([d["dof_pos"][:, s.ix] for d in records])
    pred = encoder.reshape(*shape, N, 2).cpu()
    torch.testing.assert_close(pred[:, :, :, 0], observed[:, 0].expand_as(pred[:, :, :, 0]),
                               rtol=0, atol=1e-6)
    return (tuple(models), params.numpy(), pred.numpy(), observed.numpy(),
            physical.reshape(*shape, N, n)[0].cpu().numpy())


def summarize(out, names, labels, params, pred, observed, physical, geometry=True):
    np.savez_compressed(out/"full.npz", labels=labels, targets=TARGETS, pred=pred[0],
                        observed=observed, repeat=pred[1], params=params, joint_names=names,
                        physical=physical, physics_dt=.001, pd_dt=.002, sample_dt=.005)
    if geometry:
        from s800_clearance import LegClearance, with_midpoints
        checker = LegClearance(ROOT/"assets_robot/robot_s/urdf/serial_robot_s_pace_22dof.urdf", names)
    error = np.rad2deg(pred[0].astype(float) - observed[None])
    repeat = np.rad2deg(pred[1].astype(float) - pred[0])
    rows = []
    for i, label in enumerate(labels):
        for j, target in enumerate(TARGETS):
            side = np.sqrt(np.mean(error[i, j]**2, axis=0))
            row = dict(model=label, target=target, rmse_deg=np.sqrt(np.mean(error[i, j]**2)),
                       repeat_deg=np.sqrt(np.mean(repeat[i, j]**2)), left_deg=side[0], right_deg=side[1])
            row["active_1_5s_deg"] = np.sqrt(np.mean(error[i,j,200:1000]**2))
            if geometry:
                prefix = checker.check(with_midpoints(physical[i,j,:1001]),margin=.02,joint_margin=.01)
                row.update(prefix_0_5s_pass=prefix["passed"],prefix_gap_m=prefix["min_gap_lower_bound_m"])
                check = checker.check(with_midpoints(physical[i, j]), margin=.02, joint_margin=.01)
                row.update(geometry_pass=check["passed"], gap_m=check["min_gap_lower_bound_m"],
                           ground_m=check["min_ground_gap_m"], limit_rad=check["min_joint_limit_gap_rad"])
            rows.append(row)
    table(out/"full.csv", rows)
    status(out, f"DONE {len(labels)} models, {len(TARGETS)} records, {REPLICAS} replicas")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fitted", type=Path, nargs="+", default=[])
    parser.add_argument("--geometry", action=argparse.BooleanOptionalAction, default=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    fitted = {}
    for path in args.fitted:
        incoming = load_fitted(path)
        if fitted.keys() & incoming.keys():
            parser.error("Duplicate fitted label")
        fitted.update(incoming)
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    try:
        s = setup(REPLICAS * (len(BASELINES) + len(fitted)) * len(TARGETS), args.device)
        try:
            results = replay(s, fitted, args.output)
        finally:
            s.env.close()
        summarize(args.output, s.names, *results, geometry=args.geometry)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
