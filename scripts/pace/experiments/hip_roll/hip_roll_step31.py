"""Compare closed-loop sensitivities without modifying a PACE fit or using new measurements."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_fim import NAMES, BLOCKS, conditional, attribution, idtd_score, DEG, OUT as OLD
from experiments.hip_roll.hip_roll_step31_replay import GROUPS, SCALES, OUT


def rms(x):
    return np.sqrt(np.mean(x*x))*DEG


def derivative(pred, params, prefix, scale, steps):
    """Use only feasible perturbations, never a phantom half derivative at a bound."""
    x = pred[prefix]
    columns, sides, bend = [], [], []
    for k, h in enumerate(scale * steps):
        key = f"{prefix}/d/{scale}/{k}/"
        hi, lo = key+"1", key+"-1"
        upper, lower = params[hi][k], params[lo][k]
        center = params[prefix][k]
        np.testing.assert_allclose(upper-center, h, atol=6e-7)
        if lower == center:
            columns.append((pred[hi]-x)/h)
            sides.append("forward")
            bend.append(np.nan)
        else:
            np.testing.assert_allclose(center-lower, h, atol=6e-7)
            columns.append((pred[hi]-pred[lo])/(2*h))
            sides.append("central")
            bend.append(np.linalg.norm(pred[hi]+pred[lo]-2*x)/max(np.linalg.norm(pred[hi]-pred[lo]),1e-14))
    return np.stack(columns,axis=-1), sides, bend


def windows(t):
    result = {"full": t>=0, "first9": t<9, "middle9_13": (t>=9)&(t<13),
              "outside9_13": (t<9)|(t>=13), "last9": t>=13}
    for i in range(4):
        result[f"seg{i+1}"] = (t>=i*5.5)&(t<(i+1)*5.5)
    return result


def inspect_batch(path, tables, mats):
    with np.load(path) as d:
        hz, keys = int(d["hz"]), list(d["keys"])
        assert list(d["targets"]) == GROUPS and len(set(keys)) == len(keys)
        pred = dict(zip(keys, d["pred"].astype(float)))
        params = dict(zip(keys, d["params"].astype(float)))
        obs, steps, t = d["observed"].astype(float), d["steps"], d["time"]
        assert len(t)==4400 and np.allclose(np.diff(t), .005) and np.isfinite(d["pred"]).all()
        cells = [tuple(c) for c in d["cells"]]
        prior = d["prior_cross"].astype(float)
        for i,target in enumerate(GROUPS):
            with np.load(OLD/f"{target}.npz") as old:
                for a,b in ((t,old["time"]), (obs[i],old["observed"]), (steps,old["steps"]),
                            (d["command"],old["command"])):
                    np.testing.assert_array_equal(a,b)
                for g in GROUPS:
                    j = list(old["cases"]).index(g)
                    previous = old["params"][j].copy()
                    previous[-1] = 5*np.round(previous[-1])
                    np.testing.assert_array_equal(params[f"legacy/{target}/{g}"],previous)
    wins = windows(t)
    for case in dict.fromkeys(k.split('/')[0] for k in keys):
        for i,target in enumerate(GROUPS):
            y = obs[i]
            root = f"{case}/{target}/"
            def states(g):
                key = root+g
                return [pred[key]]+[pred[f"{key}/d/1/{k}/1"] for k in range(8)]
            batch = np.stack([v for g in GROUPS for v in states(g)],axis=1)
            coverage, cost = idtd_score(batch,steps)
            for gi,g in enumerate(GROUPS):
                prefix = root+g
                base = dict(hz=hz, case=case, target=target, anchor=g)
                x, p = pred[prefix], params[prefix]
                tables["idtd"].append(dict(**base,cost=cost[gi],**dict(zip(NAMES,coverage[gi]))))
                repeats = [pred[f"{prefix}/rep/{j}"] for j in range(4)]
                if case == "legacy":
                    with np.load(OLD/f"{target}.npz") as old:
                        ref = old["predicted"][list(old["cases"]).index(g)].astype(float)
                else:
                    ref = prior[cells.index((case,g)), i]-p[6:8]
                tables["checks"].append(dict(**base,delay_ms=p[-1],rmse=rms(x-y),reference_rmse=rms(ref-y),
                    reference_shift=rms(ref-x),max_repeat_shift=max(rms(v-x) for v in repeats),
                    min_repeat_rmse=min(rms(v-y) for v in [x]+repeats),
                    max_repeat_rmse=max(rms(v-y) for v in [x]+repeats),**dict(zip(NAMES,p[:8]))))
                for dt in ([1,5] if hz==1000 else [5]):
                    a,b = pred[f"{prefix}/lag/{-dt}"],pred[f"{prefix}/lag/{dt}"]
                    tables["delay"].append(dict(**base,lag_ms=p[-1],step_ms=dt,minus=rms(a-y),
                        nominal=rms(x-y),plus=rms(b-y),minus_shift=rms(a-x),plus_shift=rms(b-x)))
                for scale in SCALES:
                    j, sides, bend = derivative(pred,params,prefix,scale,steps)
                    for win,mask in wins.items():
                        if scale!=1 and win.startswith("seg"):
                            continue
                        f,cos,info,ratio = conditional(j[mask])
                        tag=f"{hz}_{case}_{target}_{g}_{scale}_{win}"
                        mats[tag+"_F"], mats[tag+"_cos"] = f,cos
                        proxy = {}
                        if win=="full" and scale==1:
                            for delta in ([1,5] if hz==1000 else [5]):
                                v = (pred[f"{prefix}/lag/{delta}"]-pred[f"{prefix}/lag/{-delta}"])/(2*delta)
                                proxy[delta]=conditional(np.concatenate((j,v[:,:,None]),axis=-1))[2]
                        for k,name in enumerate(NAMES):
                            paired = np.argmax(abs(cos[k]-np.eye(8)[k]))
                            tables["information"].append(dict(**base,window=win,step_factor=scale,
                                parameter=name,difference=sides[k],raw_fii=f[k,k],schur=info[k],
                                independent_fraction=ratio[k],conditional_rms_per_step_deg=DEG*steps[k]*np.sqrt(info[k]/(2*mask.sum())),
                                strongest_pair=NAMES[paired],pair_cosine=cos[k,paired],viscous_friction_cos=cos[2+k%2,4+k%2],
                                schur_lag1=proxy[1][k] if 1 in proxy else "",schur_lag5=proxy[5][k] if 5 in proxy else "",
                                full_bend=bend[k]))
                if g==target:
                    for key in keys:
                        if key.startswith(prefix+"/mass/"):
                            tables["mass_scan"].append(dict(**base,both_armatures=params[key][0],
                                **{w:rms((pred[key]-y)[m]) for w,m in wins.items()}))
                    continue
                variants = np.stack([pred[f"{prefix}/swap/{m}"] for m in range(32)])
                for idx, name in ((0,prefix),(31,root+target)):
                    np.testing.assert_array_equal(params[f"{prefix}/swap/{idx}"],params[name])
                mse = np.mean((variants-y)**2,axis=(1,2))*DEG**2
                shap = attribution(mse)
                for k, block in enumerate(BLOCKS):
                    tables["swaps"].append(dict(**base,block=block,source_deg=mse[0]**.5,
                        target_deg=mse[31]**.5,restore_only_deg=mse[1<<k]**.5,change_only_deg=mse[31^(1<<k)]**.5,
                        shapley_mse_deg2=shap[k],source_shift=rms(variants[0]-x),target_shift=rms(variants[31]-pred[root+target])))
                for win,mask in wins.items():
                    a, b = rms((pred[root+target]-y)[mask]),rms((variants[30]-y)[mask])
                    tables["armature_test"].append(dict(**base,window=win,target_rmse_deg=a,changed_rmse_deg=b,
                        delta_mse_deg2=b*b-a*a,frames=mask.sum()))
        print("Analyzed",hz,case,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    sys.path.insert(0,str(args.idtd.resolve()))
    tables = {k:[] for k in ("information","idtd","checks","delay","mass_scan","swaps","armature_test")}
    mats = {}
    for hz in (200,1000):
        inspect_batch(args.out/f"replay_{hz}.npz",tables,mats)
    for name,rows in tables.items():
        with (args.out/f"{name}.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(args.out/"matrices.npz", axes=NAMES, **mats)


if __name__ == "__main__":
    main()
