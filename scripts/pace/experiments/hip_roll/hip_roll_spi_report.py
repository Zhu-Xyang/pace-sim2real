"""Offline comparison of frozen PACE parameters on identical timestamps, with and without restarts."""
import argparse
from pathlib import Path

import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_fim import conditional
from experiments.hip_roll.hip_roll_spi import OUT, GROUPS, LABELS, HORIZONS, clips, TRAIN
from experiments.hip_roll.hip_roll_step32 import table


def rms(x):
    return np.rad2deg(np.sqrt(np.mean(np.square(x, dtype=float))))


def analyze(out):
    with np.load(out/"probe/probe.npz") as d, np.load(out/"full/full.npz") as f:
        targets = list(d["targets"])
        assert targets == list(f["targets"]) and list(d["labels"]) == list(LABELS)
        assert list(f["labels"])[:3] == GROUPS
        p, steps, starts, lengths = d["pred"], d["steps"], d["starts"], d["lengths"]
        y, q = d["observed"], f["observed"]
        continuous = f["pred"][:3]
        mse = d["mse"]
        for i in range(len(targets)):
            np.testing.assert_array_equal(d["params"][:3,i], f["params"][:3])
    frames = np.arange(1,p.shape[-2]+1)
    idx = starts[:,None] + frames
    np.testing.assert_array_equal(q[:,idx],y)
    full = continuous[:,:,idx]
    errors = p - y
    full_errors = full - y
    scores, diagnostics, joint = [], [], []
    masks = {str(5*h): np.broadcast_to(frames <= h, idx.shape) for h in HORIZONS}
    masks["uniform"] = frames <= lengths[:,None]
    table(out/"clips.csv", [dict(start_frame=i,start_sec=i*.005,steps=h,duration_ms=h*5)
                            for i,h in zip(starts,lengths)])
    for label,mask in masks.items():
        # For each objective compute the joint norm over the two training records.
        combined = []
        for i, name in enumerate(targets):
            ref = GROUPS.index(name) if name in GROUPS else GROUPS.index("high_kd")
            row = dict(target=name,horizon_ms=label,predictions=int(mask.sum()),
                       unique_frames=len(np.unique(idx[mask])))
            for j,source in enumerate(GROUPS):
                a = rms(errors[j,i][mask])
                b = rms(full_errors[j,i][mask])
                row[source] = a
                row["continuous_"+source] = b
                if label == "uniform":
                    np.testing.assert_allclose(a,np.rad2deg(np.sqrt(mse[j,i])),rtol=1e-5)
            scores.append(row)
            if name in TRAIN:
                combined.append([[row[k],row["continuous_"+k]] for k in GROUPS])
            delta = p[6:,i,:, :, :].astype(float)-p[ref,i]
            jmat = (delta[:,mask,:]/steps[:,None,None]).transpose(1,2,0)
            _,cos,info,_ = conditional(jmat)
            arm, visc, friction, bias = info.reshape(4,2).mean(-1)/mask.sum()
            diagnostics.append(dict(target=name,reference=GROUPS[ref],horizon_ms=label,
                clip_deg=row[GROUPS[ref]],continuous_deg=row["continuous_"+GROUPS[ref]],
                cold_deg=rms(errors[4,i][mask]),zero_v_deg=rms(errors[5,i][mask]),
                repeat_deg=rms((p[3,i]-p[ref,i])[mask]),
                arm_per_frame=arm, visc_per_frame=visc, friction_per_frame=friction, bias_per_frame=bias,
                visc_friction_cos=(cos[2,4]+cos[3,5])/2,
                arm_response_deg=rms(delta[:2,mask,:])))
        for k,source in enumerate(GROUPS):
            both = np.sqrt(np.mean(np.array(combined)[:,k]**2,axis=0))
            joint.append(dict(horizon_ms=label,source=source,clip_deg=both[0],matched_continuous_deg=both[1],
                              full_22s_deg=rms((continuous[k]-q)[[targets.index(t) for t in TRAIN]])))
    table(out/"scores.csv",scores)
    table(out/"diagnostics.csv",diagnostics)
    table(out/"joint.csv",joint)
    # Rescore identical simulations under different horizon draws. This measures
    # sensitivity to the random mask only, not to independent measurements.
    draws = []
    for seed in range(100):
        sampled, h = clips(len(starts), seed)
        np.testing.assert_array_equal(starts,sampled)
        mask = frames<=h[:,None]
        row = dict(seed=seed)
        for i,name in enumerate(targets):
            vals = np.array([rms(errors[j,i][mask]) for j in range(3)])
            row[name] = GROUPS[vals.argmin()]
        draws.append(row)
    table(out/"horizon_draws.csv",draws)
    for t in targets:
        print(t, {g:sum(row[t]==g for row in draws) for g in GROUPS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    analyze(parser.parse_args().output)
