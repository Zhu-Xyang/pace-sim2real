"""Post-hoc local waveform amplitude x PD comparison. Keep the original results separate."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_joint_search import OUT, STEPS, N, envelope, evaluate
from experiments.hip_roll.hip_roll_joint_validate import (
    COUNT, SCALES, SCENARIOS, LABELS, analyze, setup, layout, simulate, status, table, atomic,
)
from experiments.hip_roll.hip_roll_step32 import CENTER


def local_designs(parent):
    with np.load(parent/"designs.npz") as d:
        assert list(d["labels"]) == list(LABELS) and d["simulation_only"]
        original, names, ix = d["template"], list(d["names"]), list(d["ix"])
        by_name = dict(zip(LABELS, zip(d["commands"], d["gains"])))
    # The fixed design itself is the first cell. Controls are not eligible for re-selection.
    rows = {"previous": by_name["previous"], "joint": by_name["joint"]}
    for kp in (300, 295, 290):
        for kd in (22.565, 23.):
            for percent in (100, 97):
                label = "fixed" if (kp, kd, percent) == (300, 22.565, 100) else f"f_{kp}_{kd:g}_{percent}"
                base = by_name["fixed"][0]
                cmd = base if percent == 100 else CENTER + (base-CENTER)*.97
                rows[label] = (cmd, [kp, kd])
    # This is a follow-up of a diagnostic grid point, kept separate from the local factorial.
    rows["grid_joint_250"] = (by_name["joint"][0], [250., 22.565])
    commands, gains = map(np.stack,zip(*rows.values()))
    assert np.all(envelope(commands) <= envelope(original[:,ix[0]]) + 1e-6)
    return tuple(rows), commands, gains, original, names, ix


def replay(parent, device):
    labels,cmd,pd,original,names,ix = local_designs(parent)
    out = parent/"refine"
    out.mkdir(exist_ok=False)
    shape = len(labels), len(SCENARIOS), COUNT
    s = setup(int(np.prod(shape)),device)
    assert list(s.names)==names and list(s.ix)==ix
    indices,targets,params,nom,cols = layout(s,len(labels),labels)
    _,y,extra = simulate(s,cmd,indices,targets,params,lambda msg:status(out,msg),nominal=nom,gains=pd)
    np.savez_compressed(out/"designs.npz",labels=labels,commands=cmd,gains=pd,
                        names=names,ix=ix,template=original,simulation_only=True)
    np.savez_compressed(out/"responses.npz",labels=labels,anchors=[a for a,l in SCENARIOS],
                        lags=[l for a,l in SCENARIOS],scales=SCALES,steps=STEPS,
                        pred=y.reshape(*shape,N,2),params=torch.stack(params)[:,cols].numpy().reshape(*shape,8),
                        **extra)
    s.env.close()
    status(out,"REPLAY DONE")


def compare(parent, idtd):
    out = parent/"refine"
    labels = local_designs(parent)[0]
    analyze(out,idtd,labels,exports=labels[2:])

    def load_rows(name):
        with (out/name).open(newline="") as f:
            return list(csv.DictReader(f))

    refs = {r["label"]: r for r in load_rows("references.csv")}
    motion, ratios = load_rows("motion.csv"), load_rows("ratios.csv")
    # Recreate the search screen on its original 12 trials at both delays.
    # The final three slots in each validation scenario are nominal repeats.
    take = np.r_[0, 17:25, 1:3, -1]
    with np.load(out/"responses.npz") as data:
        y = data["pred"][:, :2, take]
        p = data["params"][:, :2, take]
        physical = y + p[..., None, 6:8]
        extra = {key: data[key].reshape(len(labels), len(SCENARIOS), N, 2)[:, :2]
                 for key in ("speed", "torque")}
    stats = evaluate(y.reshape(-1, N, 2),physical.reshape(-1, N, 2),extra)
    ranking = []
    for i,k in enumerate(labels):
        group = [r for r in motion if r["label"]==k]
        row = dict(label=k,kp=refs[k]["kp"],kd=refs[k]["kd"],score=float(refs[k]["score"]),
                   pass_count=sum(r["passed"]=="True" for r in group),
                   min_roll=min(float(r["min_roll"]) for r in group),
                   gap_m=min(float(r["gap_m"]) for r in group))
        np.testing.assert_allclose(row["score"], stats["score"][i], atol=1e-6)
        row["search_pass"] = bool(stats["feasible"][i])
        for ref in ("previous","fixed"):
            vals = [r for r in ratios if r["label"]==k and r["reference"]==ref]
            assert len(vals)==18
            for key in ("arm","visc","friction","bias"):
                row[f"{key}_vs_{ref}"] = np.median([float(r[key]) for r in vals])
        ranking.append(row)
    table(out/"ranking.csv",ranking)
    eligible = [r for r in ranking if r["search_pass"] and r["pass_count"]==len(SCENARIOS) and r["label"] in labels[2:-1]]
    if eligible:
        best = max(eligible,key=lambda r:r["score"])
        atomic(out/"best.json",json.dumps(best,indent=2))
        print("Highest scoring eligible local design", best)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--analyze",action="store_true")
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    if "--analyze" in sys.argv:
        args=parser.parse_args()
        compare(args.output,args.idtd)
    else:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args=parser.parse_args()
        app=AppLauncher(args)
        try:
            replay(args.output,args.device)
        finally:
            app.app.close()
