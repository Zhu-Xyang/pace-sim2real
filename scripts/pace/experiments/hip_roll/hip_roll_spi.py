"""S800 real-data, shared-parameter clip replay. Running this file never fits parameters."""
import argparse
from pathlib import Path

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from spi import replay
from spi.replay import loss
from experiments.hip_roll.hip_roll_step32 import ROOT, N, STEPS, GROUPS, setup as setup_step32, status
from experiments.hip_roll.hip_roll_spi_data import extra_recordings

OUT = ROOT / "logs/pace/hip_roll_spi_20261216"
HORIZONS = (10, 40, 100, 200, 400)  # 200 Hz observations
TRAIN = ("low_kp", "high_kd")
SEED = 331
HISTORY = 10  # ms, fixed delay
PARAMS = ("armature_L", "armature_R", "viscous_L", "viscous_R",
          "friction_L", "friction_R", "bias_L", "bias_R")
LABELS = (*GROUPS, "repeat", "cold", "zero_v", *PARAMS)


def setup(count, device):
    """Adapt the archived 22-DoF single-drive scene to the shared replay core."""
    s = setup_step32(count, device)
    s.drives = [(s.drive, s.drive_ix)]
    return s


def clips(count, seed=SEED):
    """Keep the original 1–19 s starts and 50 ms–2 s duration distribution."""
    return replay.clip_plan(count, seed, first=200, last=4200,
                            minimum=min(HORIZONS), maximum=max(HORIZONS))


def columns(s):
    return [k*len(s.names)+j for k in range(4) for j in s.ix]


def models_for_probe(s, targets):
    """A fixed bank of previously fitted parameters. No search and no per-clip fit."""
    models = s.models["B_10ms"]
    out = []
    for target in targets:
        ref = models.get(target, models["high_kd"])
        rows = [models[g] for g in GROUPS] + [ref]*3
        for col, step in zip(columns(s), STEPS):
            p = ref.clone()
            p[col] += step
            rows.append(p)
        out.append(torch.stack(rows))
    return torch.stack(out, dim=1)  # model, recording, parameter


def make_batch(s, targets, count, starts, steps, *, probe=False, continuous=False):
    """Retain the historical cold-start and zero-velocity diagnostic replicas."""
    if probe and continuous:
        raise ValueError("Diagnostic replicas require segmented replay")
    for target in targets:
        d = s.records[target]
        if d["dof_vel"].shape != d["dof_pos"].shape or not torch.isfinite(d["dof_vel"]).all():
            raise ValueError(f"Missing or invalid initial velocities in {target}")
    return replay.make_batch(s, targets, count, starts, steps, delay_ms=HISTORY,
                             continuous=continuous,
                             cold_model=LABELS.index("cold") if probe else None,
                             zero_v_model=LABELS.index("zero_v") if probe else None)


def rollout(s, b, params):
    """Reject candidates outside the Step 2.5 bounds before replay."""
    if params.shape != (*b.shape[:2], 4*len(s.names)+1):
        raise ValueError("Expected one motor vector per candidate and recording")
    if (params < s.bounds[:, 0]-1e-6).any() or (params > s.bounds[:, 1]+1e-6).any():
        raise ValueError("Motor parameters outside Step 2.5 bounds")
    return replay.rollout(s, b, params)


def probe(args):
    starts, lengths = clips(args.clips)
    targets = (*GROUPS, "mid_kp", "holder")
    s = setup(len(targets)*len(LABELS)*len(starts),args.device)
    try:
        s.records.update(extra_recordings(s.names,s.ix))
        params = models_for_probe(s,targets)
        b = make_batch(s, targets, len(LABELS), starts, max(HORIZONS), probe=True)
        status(args.output,"Replaying frozen parameters on real clips")
        y = rollout(s,b,params)
        costs = loss(y,b.truth,lengths)
        np.savez_compressed(args.output/"probe.npz", labels=LABELS, targets=targets, starts=starts,
                            lengths=lengths, pred=y.cpu().numpy(), observed=b.truth.cpu().numpy(),
                            params=params.numpy(), mse=costs.cpu().numpy(), steps=STEPS)
        status(args.output,"DONE fixed-parameter replay")
    finally:
        s.env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"probe")
    parser.add_argument("--clips",type=int,default=64)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    app = AppLauncher(args)
    try:
        probe(args)
    finally:
        app.app.close()
