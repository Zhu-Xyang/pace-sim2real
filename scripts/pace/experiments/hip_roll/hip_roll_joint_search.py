"""Step 3.2.1. Compare fixed-PD and joint reference/PD design in offline PACE."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_step32 import (
    DIM, N, STEPS, OUT as PRIOR, atomic, table, generate, envelope,
    setup, simulate, statistics, status, verify_official,
)

OUT = ROOT/"logs/pace/step321_hip_roll_pd_20261216"
FIXED = np.array([300.,22.565])
LOW = np.array([100.,22.565])
HIGH = np.array([300.,33.8475])
LAGS = (8,10)
ACTIVE = slice(200,4200)
SIZE = 12  # nominal, eight forward perturbations, two half inertia steps and a duplicate
MAX_SPEED = 3.4
MAX_TORQUE = 152.
ARMS = ("fixed","joint")


def decode(z):
    z = np.asarray(z)
    if z.shape[-1]!=DIM+2 or not np.isfinite(z).all() or (z<0).any() or (z>1).any():
        raise ValueError("Invalid normalized reference and gain vector")
    return LOW + (HIGH-LOW)*z[...,DIM:]


def previous(s):
    with np.load(PRIOR/"default_sim_only.npz") as d:
        assert list(d["joint_names"])==s.names and d["simulation_only"]
        x = d["des_dof_pos"][:,s.ix[0]]
    with np.load(PRIOR/"round_2.npz") as d:
        seed = d["z"][23].copy()
    raw = s.records["high_kp"]["des_dof_pos"][:,s.ix[0]].numpy()
    np.testing.assert_array_equal(generate(seed,raw)[0],x)
    return raw, x, seed


def layout(s, count):
    """Change only delay, never the continuous anchor, between paired trials."""
    cols = [b*len(s.names)+j for b in range(4) for j in s.ix]
    batch = []
    for lag in LAGS:
        p = s.models["B_10ms"]["high_kp"].clone()
        p[-1] = lag
        batch.append(p)
        for j in range(10):
            k = j % 8
            aux = p.clone()
            aux[cols[k]] += STEPS[k]*(1 if j<8 else .5)
            batch.append(aux)
        batch.append(p)
    assert len(batch)==len(LAGS)*SIZE
    ids = np.repeat(np.arange(count),len(batch)).tolist()
    return ids,["high_kp"]*len(ids),batch*count,list(range(0,len(ids),SIZE))


def score(info, coverage):
    """Paired log improvement over previous IDTD, robust to weak axes and delay."""
    groups = info.reshape(*info.shape[:2],4,2).mean(-1)
    rel = groups/groups[:1]
    log = np.log(rel)
    axes = log[:,:,:3]
    decoupling = np.log((coverage[:,:,:6]+1e-6)/(coverage[:1,:,:6]+1e-6)).mean(-1)
    by_lag = (.55*axes.min(-1) + .35*axes.mean(-1) + .10*decoupling
              + .10*np.minimum(0.,log[:,:,3]))
    return np.min(by_lag,axis=1),rel


def evaluate(y, physical, extra):
    count = len(y)//(len(LAGS)*SIZE)
    pred = y.reshape(count,len(LAGS),SIZE,N,2)
    used = pred[:,:,:,ACTIVE].astype(float)
    stats = statistics(used[:,:,:9])
    value,ratios = score(stats["info"],stats["coverage"])
    nominal = used[:,:,:1]
    # Detect spurious large derivatives from changes in the simulation regime.
    large = used[:,:,1:3]-nominal
    small = 2*(used[:,:,9:11]-nominal)
    bend = (np.linalg.norm(large-small,axis=(-2,-1))/
            np.maximum(np.linalg.norm(large,axis=(-2,-1)),1e-12)).max(axis=(1,2))
    repeat = np.rad2deg(np.mean((used[:,:,11]-used[:,:,0])**2,axis=(2,3))**.5).max(1)
    outward = physical.reshape(count,-1,2)*[1.,-1.]
    low,high = outward.min((1,2)),outward.max((1,2))
    speed = abs(extra["speed"]).reshape(count,-1).max(1)
    torque = abs(extra["torque"]).reshape(count,-1).max(1)
    violations = (np.maximum(0.,-low)*10 + np.maximum(0.,high-.65)*10
                  + np.maximum(0.,speed/MAX_SPEED-1) + np.maximum(0.,torque/MAX_TORQUE-1)
                  + np.maximum(0.,bend-.35) + np.maximum(0.,repeat-.001))
    ok = violations==0
    if not np.isfinite(value).all() or not np.isfinite(violations).all():
        raise ValueError("Nonfinite trial")
    return dict(**stats,score=value,ratios=ratios,low=low,high=high,speed=speed,
                torque=torque,bend=bend,repeat=repeat,feasible=ok,
                loss=np.where(ok,-value,100+violations))


def run(args):
    from cmaes import CMA
    out,pop = args.output,args.population
    count = 1+2*pop
    s = setup(count*SIZE*len(LAGS),args.device)
    raw,ref,seed = previous(s)
    indices,targets,params,nom = layout(s,count)
    mu = .55*seed+.45*np.r_[np.linspace(.11,.85,DIM//2),np.full(DIM//2,.74)]
    # Use identical 20-D random draws initially. Fixed-PD ignores the last
    # two coordinates when scoring, so all first-round waveforms are paired.
    mean = np.r_[mu,.79,.32]
    opts = [CMA(mean.copy(),sigma=.24,bounds=np.tile([0.,1.],(DIM+2,1)),
                population_size=pop,seed=args.seed,n_max_resampling=8) for _ in ARMS]
    rows,best = [],{}
    for gen in range(1,args.generations+1):
        z = np.array([[opt.ask() for _ in range(pop)] for opt in opts])
        if gen==1:
            np.testing.assert_array_equal(z[0],z[1])
        z = z.reshape(2*pop,-1)
        commands = np.vstack([ref,generate(z[:,:DIM],raw)])
        gains = np.vstack([FIXED,decode(z)])
        gains[1:pop+1] = FIXED
        tag = f"search {gen}/{args.generations}"
        q,y,extra = simulate(s,commands,indices,targets,params,lambda m:status(out,f"{tag} {m}"),
                             nominal=nom,gains=gains)
        d = evaluate(y,q,extra)
        if gen==1:
            yp = y.reshape(count,2,SIZE,N,2)[:3,:,:9,ACTIVE]
            delta = verify_official(yp,d,args.idtd)
            atomic(out/"official_check.json",json.dumps(delta,indent=2))
        np.savez_compressed(out/f"round_{gen}.npz",z=z,gains=gains,commands=commands,
                            lags=LAGS,steps=STEPS,**d)
        for i in range(count):
            arm = "previous" if i==0 else ARMS[(i-1)//pop]
            r = dict(generation=gen,index=i,branch=arm,kp=gains[i,0],kd=gains[i,1])
            for k in ("feasible","score","low","high","speed","torque","bend","repeat"):
                r[k] = d[k][i].item()
            for j,key in enumerate(("arm","visc","friction","bias")):
                r[key+"_worst_ratio"] = d["ratios"][i,:,j].min()
            rows.append(r)
            if i and r["feasible"] and (arm not in best or r["score"]>best[arm]["score"]):
                best[arm] = r
        for k,opt in enumerate(opts):
            opt.tell([(z[i].copy(),float(d["loss"][i+1])) for i in range(k*pop,(k+1)*pop)])
        table(out/"search.csv",rows)
        atomic(out/"best.json",json.dumps(best,indent=2))
        status(out,f"{tag} complete, feasible {sum(d['feasible'][1:])}/{2*pop}, "
                   f"best {[(k,round(r['score'],4)) for k,r in best.items()]}")
    s.env.close()
    if len(best)!=2:
        raise RuntimeError("A branch had no qualifying trial")
    status(out,"SEARCH DONE")


if __name__=="__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--population",type=int,default=40)
    parser.add_argument("--generations",type=int,default=4)
    parser.add_argument("--seed",type=int,default=321)
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    parser.add_argument("--output",type=Path,default=OUT)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.generations<1 or args.population<2:
        parser.error("Need at least one round and two samples")
    args.output.mkdir(parents=True,exist_ok=False)
    atomic(args.output/"config.json",json.dumps(vars(args),default=str,indent=2))
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
