"""Independent batches for the original Chirp and two selected simulation references."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_step32 import (
    OUT, MODES, TARGETS, GROUPS, DT, STEPS, N, CENTER, envelope, setup, simulate, statistics,
    status, atomic, table, generate, verify_official,
)
from experiments.hip_roll.hip_roll_fim import conditional, NAMES, DEG
from experiments.hip_roll.hip_roll_step31 import windows

LABELS = ("chirp", *MODES, "matched")
CASES = ("B_10ms", "A_free")
SCALES = (.5, 1., 2.)
REPEATS = 3
PER_MODEL = 1 + 16*len(SCALES) + REPEATS
SCENARIOS = [(c,t,g) for c in CASES for t in GROUPS for g in GROUPS]


def matched_chirp(baseline, mixed):
    ratio = envelope(mixed)[3]/envelope(baseline)[3]
    if not 0 < ratio <= 1.:
        raise ValueError("Unexpected amplitude budget")
    return (CENTER+(baseline.astype(float)-CENTER)*ratio).astype(np.float32)


def finalists(out):
    if "SEARCH DONE" not in (out/"status.txt").read_text():
        raise ValueError("The search must complete before choosing winners")
    selection=json.loads((out/"best.json").read_text())
    with np.load(out/"round_1.npz") as data:
        baseline=data["commands"][0]
    chosen=[baseline]
    for key in MODES:
        score,gen,i=selection[key]
        with np.load(out/f"round_{gen}.npz") as data:
            assert data["feasible"][i] and np.isclose(score,data[key][i].max())
            x=generate(data["z"][i-1],baseline)[0]
            np.testing.assert_array_equal(x,data["commands"][i])
            chosen.append(x)
    chosen.append(matched_chirp(baseline,chosen[-1]))
    return np.stack(chosen)


def layout(s):
    indices,targets,params,nominal=[],[],[],[]
    cols=[k*len(s.names)+j for k in range(4) for j in s.ix]
    for i in range(len(LABELS)):
        for c,t,g in SCENARIOS:
            p=s.models[c][g]
            nominal.append(len(params))
            trials=[p]
            for scale in SCALES:
                for sign in (1,-1):
                    for col,step in zip(cols,STEPS):
                        q=p.clone()
                        q[col]+=sign*scale*step
                        trials.append(q if q[col]>=s.bounds[col,0] else p)
            trials.extend([p]*REPEATS)
            assert len(trials)==PER_MODEL
            indices.extend([i]*len(trials))
            targets.extend([t]*len(trials))
            params.extend(trials)
    return indices,targets,params,nominal,cols


def replay(args):
    commands=finalists(args.output)
    s=setup(len(commands)*len(SCENARIOS)*PER_MODEL,args.device)
    original=s.records["low_kp"]["des_dof_pos"].numpy()
    np.testing.assert_array_equal(commands[0],original[:,s.ix[0]])
    indices,targets,params,nominal,cols=layout(s)
    _,y,extra=simulate(s,commands,indices,targets,params,
                       lambda m:status(args.output,"validation "+m),nominal)
    shape=(len(LABELS),len(SCENARIOS),PER_MODEL)
    y=y.reshape(*shape,N,2)
    p=torch.stack(params)[:,cols].numpy().reshape(*shape,8)
    np.savez_compressed(args.output/"validation.npz",pred=y,params=p,labels=LABELS,
                        scenarios=SCENARIOS,names=s.names,ix=s.ix,commands=commands,
                        t=np.arange(N)*DT,template=original,**extra)
    s.env.close()
    status(args.output,"REPLAY DONE")


def analyze(out, idtd):
    from s800_clearance import LegClearance, with_midpoints
    with np.load(out/"validation.npz") as d:
        y,p,cmd,t=d["pred"],d["params"],d["commands"],d["t"]
        names,ix=list(d["names"]),list(d["ix"])
        shape=(len(LABELS),len(SCENARIOS),N,-1)
        full=d["states"].reshape(shape)
        vel,tau=d["speed"].reshape(shape),d["torque"].reshape(shape)
        original=d["template"]
        assert list(d["labels"])==list(LABELS) and list(map(tuple,d["scenarios"]))==SCENARIOS
        for arr in (y,p,cmd,full,vel,tau):
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite validation data")
    plus=np.r_[0,17:25]
    yp=y[:,:,plus]
    st=statistics(yp)
    train=[SCENARIOS.index(("B_10ms",tg,tg)) for tg in TARGETS]
    sample=yp[:,train]
    delta=verify_official(sample,statistics(sample),idtd)
    atomic(out/"validation_official.json",json.dumps(delta,indent=2))
    checks,rows,measures,refs=[],[],[],[]
    checker=LegClearance(ROOT/"assets_robot/robot_s/urdf/serial_robot_s_pace_22dof.urdf",names)
    wins=windows(t)
    saved={}
    for i,label in enumerate(LABELS):
        env=envelope(cmd[i])
        refs.append(dict(trajectory=label,peak_rad=env[0],speed_rad_s=env[1],accel_rad_s2=env[2],
                         rms_rad=env[3],speed_rms_rad_s=env[4]))
        joint_cmd=original.copy()
        joint_cmd[:,ix]=np.stack([cmd[i],-cmd[i]],axis=-1)
        np.savez_compressed(out/f"{label}_sim_only.npz",joint_names=names,des_dof_pos=joint_cmd,
                            time=t,physics_dt=.001,pd_dt=.002,sample_dt=DT,simulation_only=True)
        for a,(case,target,anchor) in enumerate(SCENARIOS):
            meta=dict(trajectory=label,case=case,target=target,anchor=anchor)
            # The complete 22-DoF physical response, including intermediate samples.
            gap=checker.check(with_midpoints(full[i,a]),margin=.02,joint_margin=.01)
            rep=(y[i,a,-REPEATS:].astype(float)-y[i,a,0])
            checks.append(dict(**meta,min_gap_m=gap["min_gap_lower_bound_m"],passed=gap["passed"],
                limit_gap_rad=gap["min_joint_limit_gap_rad"],pair="/".join(gap["pair"]),
                peak_speed_rad_s=abs(vel[i,a]).max(),peak_torque_nm=abs(tau[i,a]).max(),
                repeat_shift_deg=DEG*np.sqrt(np.mean(rep**2,axis=(1,2))).max()))
            measures.append(dict(**meta,default=st["default"][i,a],mixed=st["mixed"][i,a],
                second=st["second"][i,a].mean(),**dict(zip(NAMES,st["coverage"][i,a]))))
            for k,scale in enumerate(SCALES):
                idx=1+k*16
                up=y[i,a,idx:idx+8].astype(float)
                lo=y[i,a,idx+8:idx+16].astype(float)
                forward=np.all(p[i,a,idx+8:idx+16]==p[i,a,0],axis=1)
                lo[forward]=y[i,a,0]
                j=((up-lo)/(scale*np.asarray(STEPS)*np.where(forward,1,2))[:,None,None]).transpose(1,2,0)
                for w in (("full","first9","middle9_13","last9","outside9_13") if scale==1 else ("full",)):
                    f,cos,info,fraction=conditional(j[wins[w]])
                    saved[f"{label}_{case}_{target}_{anchor}_{scale}_{w}"]=f
                    rows.append(dict(**meta,scale=scale,window=w,arm=info[:2].mean(),visc=info[2:4].mean(),
                        friction=info[4:6].mean(),bias=info[6:].mean(),cos=(cos[2,4]+cos[3,5])/2,
                        visc_fraction=fraction[2:4].mean(),friction_fraction=fraction[4:6].mean(),
                        **dict(zip(NAMES,info))))
        print("checked",label,flush=True)
    table(out/"validation.csv",rows)
    table(out/"coverage.csv",measures)
    table(out/"motion.csv",checks)
    table(out/"references.csv",refs)
    np.savez_compressed(out/"fim.npz",axes=NAMES,**saved)
    np.savez_compressed(out/"nominal.npz",labels=LABELS,scenarios=SCENARIOS,time=t,command=cmd,
                        physical=full[:,:,:,ix],velocity=vel,applied_torque=tau)
    status(out,"DONE 4 trajectories, 18 scenarios each, 3 perturbation scales")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    parser.add_argument("--analyze",action="store_true")
    if "--analyze" in sys.argv:
        args=parser.parse_args()
        analyze(args.output,args.idtd)
    else:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args=parser.parse_args()
        app=AppLauncher(args)
        try:
            replay(args)
        finally:
            app.app.close()
