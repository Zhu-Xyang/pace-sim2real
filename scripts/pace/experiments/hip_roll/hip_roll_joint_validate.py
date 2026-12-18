"""Matched waveform × PD replays of frozen finalists. Offline only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_step32 import GROUPS, setup, simulate, status, table, atomic, statistics, verify_official
from experiments.hip_roll.hip_roll_joint_search import (
    ACTIVE, DIM, FIXED, MAX_SPEED, MAX_TORQUE, OUT, LAGS, N, STEPS, previous, generate,
    decode, envelope, score, layout as search_layout, evaluate, SIZE,
)
from experiments.hip_roll.hip_roll_fim import conditional, NAMES, DEG
from s800_clearance import LegClearance, with_midpoints

# Same physical parameters at 8 and 10 ms. Only the high Kp anchor is used by search.
SCENARIOS = [(g,lag) for g in GROUPS for lag in LAGS]
SCALES = (.5,1.,2.)
COUNT = 1+len(SCALES)*16+3
LABELS = ("chirp","previous","fixed","joint","joint_at_fixed","fixed_at_joint",
          "chirp_at_joint","previous_at_joint","fixed_low_kp","joint_low_kp",
          "fixed_high_kd","joint_high_kd")
BASELINES = ("fixed","previous")
GRID = [(label,kp,kd) for label in ("previous","fixed","joint")
        for kp in (300.,250.,200.,150.,100.) for kd in (22.565,28.20625,33.8475)]


def designs(s,out):
    best = json.loads((out/"best.json").read_text())
    raw,ref,_ = previous(s)
    selected = {}
    for branch,row in best.items():
        with np.load(out/f"round_{row['generation']}.npz") as data:
            i = row["index"]
            x = generate(data["z"][i-1,:DIM],raw)[0]
            np.testing.assert_array_equal(x,data["commands"][i])
            gain = FIXED if branch=="fixed" else decode(data["z"][i-1])
            np.testing.assert_array_equal(gain,data["gains"][i])
            assert data["feasible"][i] and np.isclose(data["score"][i],row["score"])
            selected[branch] = (x,gain)
    fixed,_ = selected["fixed"]
    joint,pd = selected["joint"]
    commands = np.stack([raw,ref,fixed,joint,joint,fixed,raw,ref,fixed,joint,fixed,joint])
    gains = np.stack([FIXED,FIXED,FIXED,pd,FIXED,pd,pd,pd,[100,22.565],[100,22.565],
                      [200,33.8475],[200,33.8475]])
    assert np.all(envelope(commands)<=envelope(raw)+1e-6)
    return commands,gains


def layout(s,n,labels=LABELS):
    cols = [k*len(s.names)+j for k in range(4) for j in s.ix]
    batch = []
    for anchor,lag in SCENARIOS:
        p = s.models["B_10ms"][anchor].clone()
        p[-1] = lag
        batch.append(p)
        for scale in SCALES:
            for sign in (1,-1):
                for col,h in zip(cols,STEPS):
                    v = p.clone()
                    v[col] += sign*scale*h
                    batch.append(v if v[col]>=s.bounds[col,0] else p)
        batch.extend([p]*3)
    assert len(batch)==COUNT*len(SCENARIOS)
    indices = np.repeat(np.arange(n),len(batch)).tolist()
    # Keep the original postures for validation at the two recorded lower gains.
    initial = ["low_kp" if labels[i].endswith("low_kp") else
               "high_kd" if labels[i].endswith("high_kd") else "high_kp" for i in indices]
    return indices,initial,batch*n,list(range(0,len(indices),COUNT)),cols


def replay(out,device):
    nmain = len(LABELS)*len(SCENARIOS)*COUNT
    s = setup(nmain+len(GRID)*len(LAGS)*SIZE,device)
    commands,gains = designs(s,out)
    indices,targets,params,nom,cols = layout(s,len(LABELS))
    # Predefined diagnostic grid only. Do not reselect either winner from this set.
    gi,gt,gp,gn = search_layout(s,len(GRID))
    all_cmd = np.vstack([commands,commands[[LABELS.index(k) for k,_,_ in GRID]]])
    all_pd = np.vstack([gains, np.array([[kp,kd] for _,kp,kd in GRID])])
    physical,all_y,extra = simulate(s,all_cmd,indices+[j+len(LABELS) for j in gi],targets+gt,params+gp,
                       lambda m:status(out,"validation "+m),nominal=nom+[nmain+j for j in gn],gains=all_pd)
    y = all_y[:nmain]
    grid_state = {k:v[len(nom):] for k,v in extra.items()}
    extra = {k:v[:len(nom)] for k,v in extra.items()}
    dg = evaluate(all_y[nmain:],physical[nmain:],grid_state)
    grid = []
    for i,(label,kp,kd) in enumerate(GRID):
        row = dict(label=label,kp=kp,kd=kd)
        for key in ("feasible","score","low","high","speed","torque","bend","repeat"):
            row[key] = dg[key][i].item()
        for j,metric in enumerate(("arm","visc","friction","bias")):
            row[metric] = dg["ratios"][i,:,j].min()
        grid.append(row)
    table(out/"gain_grid.csv",grid)
    np.savez_compressed(out/"gain_grid.npz",**dg)
    shape = len(LABELS),len(SCENARIOS),COUNT
    original = s.records["high_kp"]["des_dof_pos"].numpy()
    np.savez_compressed(out/"designs.npz",labels=LABELS,commands=commands,gains=gains,
                        names=s.names,ix=s.ix,template=original,simulation_only=True)
    np.savez_compressed(out/"responses.npz",labels=LABELS,anchors=[a for a,l in SCENARIOS],
                        lags=[l for a,l in SCENARIOS],scales=SCALES,steps=STEPS,
                        pred=y.reshape(*shape,N,2),params=torch.stack(params)[:,cols].numpy().reshape(*shape,8),
                        **extra)
    s.env.close()
    status(out,"REPLAY DONE")


def derivatives(y,p,k):
    """Centered differences except for infeasible negative perturbations at the lower bound."""
    j = 1+16*k
    up = y[j:j+8].astype(float)
    lo = y[j+8:j+16].astype(float)
    one = (p[j+8:j+16]==p[0]).all(axis=-1)
    lo[one] = y[0]
    denom = np.asarray(STEPS)*SCALES[k]*np.where(one,1.,2.)
    return ((up-lo)/denom[:,None,None]).transpose(1,2,0)


def write_summary(out,rows,motion,labels=LABELS):
    summary,ratios = [],[]
    for label in labels:
        a = [r for r in rows if r["label"]==label]
        b = [r for r in motion if r["label"]==label]
        row = dict(label=label,kp=a[0]["kp"],kd=a[0]["kd"],
                   geometry_pass=sum(r["geometry_pass"] for r in b),
                   min_gap=min(r["gap_m"] for r in b),peak_speed=max(r["speed"] for r in b),
                   peak_torque=max(r["torque"] for r in b),max_repeat_deg=max(r["repeat_deg"] for r in b),
                   max_arm_spread=max(r["arm_spread"] for r in b),
                   screen_pass=sum(r["passed"] for r in b))
        for key in ("arm","visc","friction","bias","cos"):
            row[key] = np.median([r[key] for r in a])
        summary.append(row)
        for ref in BASELINES:
            references = [r for r in rows if r["label"]==ref]
            assert len(references)==len(a)==18
            for r,q in zip(a,references):
                meta = {k:r[k] for k in ("anchor","delay_ms","scale")}
                assert all(q[k]==v for k,v in meta.items())
                ratios.append(dict(label=label,reference=ref,**meta,
                                   **{k:r[k]/q[k] for k in ("arm","visc","friction","bias")},
                                   cos_drop=abs(q["cos"])-abs(r["cos"])))
    table(out/"summary.csv",summary)
    table(out/"ratios.csv",ratios)


def analyze(out,idtd,labels=LABELS,exports=("fixed","joint")):
    with np.load(out/"designs.npz") as d:
        assert list(d["labels"])==list(labels)
        commands,gains,original = d["commands"],d["gains"],d["template"]
        names,ix = list(d["names"]),list(d["ix"])
    with np.load(out/"responses.npz") as data:
        assert list(data["labels"])==list(labels)
        assert list(zip(data["anchors"],data["lags"]))==SCENARIOS
        y,p = data["pred"],data["params"]
        shape = len(labels),len(SCENARIOS),N,-1
        states,speed,torque = (data[k].reshape(*shape) for k in ("states","speed","torque"))
    assert all(np.isfinite(a).all() for a in (y,p,states,speed,torque))
    pred = y[:,:,np.r_[0,17:25],ACTIVE]
    stats = statistics(pred)
    # The previous default trajectory is the common within-delay reference.
    order = [labels.index("previous")] + [i for i,k in enumerate(labels) if k!="previous"]
    validation_score,_ = score(stats["info"][order,:2],stats["coverage"][order,:2])
    subset = pred[[labels.index(k) for k in ("previous","fixed","joint")],:2]
    crosscheck = verify_official(subset,statistics(subset),idtd)
    atomic(out/"validation_official.json",json.dumps(crosscheck,indent=2))
    checker = LegClearance(ROOT/"assets_robot/robot_s/urdf/serial_robot_s_pace_22dof.urdf",names)
    rows,motion,refs,coverage = [],[],[],[]
    matrices = {}
    for i,label in enumerate(labels):
        kp,kd = gains[i]
        budget = envelope(commands[i])
        refs.append(dict(label=label,kp=kp,kd=kd,peak=budget[0],peak_speed=budget[1],peak_accel=budget[2],
                         rms=budget[3],speed_rms=budget[4],score=validation_score[order.index(i)]))
        for a,(anchor,lag) in enumerate(SCENARIOS):
            meta = dict(label=label,kp=kp,kd=kd,anchor=anchor,delay_ms=lag)
            check = checker.check(with_midpoints(states[i,a]),margin=.02,joint_margin=.01)
            r = y[i,a]
            repeat = DEG*np.mean((r[-3:].astype(float)-r[0])**2,axis=(1,2))**.5
            v = abs(speed[i,a]).max()
            tau = abs(torque[i,a]).max()
            outward = states[i,a][:,ix]*[1.,-1.]
            arm_info = []
            coverage.append(dict(**meta,**dict(zip(NAMES,stats["coverage"][i,a]))))
            for k,scale in enumerate(SCALES):
                d = derivatives(r,p[i,a],k)
                f,cos,info,frac = conditional(d[ACTIVE])
                matrices[f"{label}_{anchor}_{lag}_{scale}"] = f
                arm_info.append(info[:2].mean())
                rows.append(dict(**meta,scale=scale,arm=info[:2].mean(),visc=info[2:4].mean(),
                                 friction=info[4:6].mean(),bias=info[6:].mean(),cos=(cos[2,4]+cos[3,5])/2,
                                 **dict(zip(NAMES,info))))
            spread = max(arm_info)/min(arm_info)
            passed = (check["passed"] and repeat.max()<=.001 and spread<=1.5 and
                      v<=MAX_SPEED and tau<=MAX_TORQUE and outward.min()>=0. and outward.max()<=.65)
            motion.append(dict(**meta,geometry_pass=check["passed"],gap_m=check["min_gap_lower_bound_m"],
                               limit_rad=check["min_joint_limit_gap_rad"],speed=v,torque=tau,repeat_deg=repeat.max(),
                               min_roll=outward.min(),max_roll=outward.max(),arm_spread=spread,passed=bool(passed)))
        print("Checked",label,flush=True)
    table(out/"validation.csv",rows)
    table(out/"coverage.csv",coverage)
    table(out/"motion.csv",motion)
    table(out/"references.csv",refs)
    write_summary(out,rows,motion,labels)
    np.savez_compressed(out/"fim.npz",axes=NAMES,**matrices)
    for label in exports:
        i = labels.index(label)
        cmd = original.copy()
        cmd[:,ix] = np.stack([commands[i],-commands[i]],axis=1)
        np.savez_compressed(out/f"{label}_sim_only.npz",joint_names=names,des_dof_pos=cmd,hip_roll_indices=ix,
                            hip_roll_kp=gains[i,0],hip_roll_kd=gains[i,1],time=np.arange(N)*.005,
                            physics_dt=.001,pd_dt=.002,sample_dt=.005,simulation_only=True,
                            all_checks_passed=all(r["passed"] for r in motion if r["label"]==label))
    status(out,f"DONE {len(labels)} designs, 6 model/lag pairs, 3 derivative scales")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--analyze",action="store_true")
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    if "--analyze" in sys.argv:
        args = parser.parse_args()
        analyze(args.output,args.idtd)
    else:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args=parser.parse_args()
        if "SEARCH DONE" not in (args.output/"status.txt").read_text():
            parser.error("Expected a completed search")
        app=AppLauncher(args)
        try:
            replay(args.output,args.device)
        finally:
            app.app.close()
