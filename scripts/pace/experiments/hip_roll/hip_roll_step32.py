"""Step 3.2. Offline S800 trajectory search only. No parameter fitting or hardware I/O."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from datetime import datetime

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiments.hip_roll.hip_roll_step31_replay import STEPS, GROUPS, inputs
from experiments.hip_roll.hip_roll_step25 import atomic, table
from experiment_utils import configure_s800_multirate, actuator_metadata, validate_recording

OUT = ROOT / "logs/pace/step32_hip_roll_20261216"
TARGETS = ("low_kp", "high_kd")
MODES = ("default", "mixed")
ALPHA = np.repeat([.3, .8, .8, .5], 2)
N = 4400
KNOTS = 9
DIM = 2*KNOTS
CENTER = .37
DT = .005


def envelope(x):
    """Peak deviation, speed, acceleration, rms deviation, rms speed, per left joint."""
    y = np.asarray(x,dtype=float)-CENTER
    v = np.diff(y,axis=-1)/DT
    a = np.diff(v,axis=-1)/DT
    return np.stack([abs(y).max(-1),abs(v).max(-1),abs(a).max(-1),
                     np.mean(y*y,axis=-1)**.5,np.mean(v*v,axis=-1)**.5],axis=-1)


def generate(z, baseline):
    """Mirrored, continuously phased sine with PCHIP amplitude and frequency knots."""
    t = np.arange(4000)*DT
    knots = np.linspace(0,20,KNOTS)
    u = PchipInterpolator(knots, np.asarray(z).reshape(-1,2,KNOTS), axis=-1)(t)
    freq = .15 + 2.60*u[:,0]
    amp = .035 + .235*u[:,1]
    phase = (np.cumsum(freq,axis=1)-freq)*DT*2*np.pi
    edge = np.minimum(t,t[-1]-t).clip(0,2)
    y = np.pad(amp*np.sin(phase)*(.5-.5*np.cos(np.pi*edge/2)), ((0,0),(200,200)))
    limit = envelope(baseline)
    scale = np.minimum(1.,np.min(limit / np.maximum(envelope(y+CENTER),1e-12),axis=-1))
    x = (CENTER+y*scale[:,None]*.999).astype(np.float32)
    if not np.isfinite(x).all() or (envelope(x)>limit+1e-6).any():
        raise ValueError("Reference budget exceeded")
    return x


def statistics(pred):
    """Input [candidate,PD,9,time,side]. Same segment normalization as IDTD."""
    j = (pred[:,:,1:].astype(float)-pred[:,:,:1])/np.array(STEPS)[None,None,:,None,None]
    j = j.reshape(*j.shape[:3],4,-1).swapaxes(2,3)
    f = (j@j.swapaxes(-1,-2))/(pred.shape[-2]//4)
    diag = f.diagonal(axis1=-2,axis2=-1)
    schur = 1 / np.maximum(np.linalg.inv(f+1e-12*np.eye(8)).diagonal(axis1=-2,axis2=-1),1e-12)
    if np.min(diag)<=1e-12:
        raise ValueError("Near-zero sensitivity")
    full = f.sum(2)*(pred.shape[-2]//4)
    info = 1/np.linalg.inv(full).diagonal(axis1=-2,axis2=-1)
    cos = full[:,:,[2,3],[4,5]]/np.sqrt(full[:,:,[2,3],[2,3]]*full[:,:,[4,5],[4,5]])
    pure = (schur/diag).max(2)
    weighted = (schur/diag**ALPHA).max(2)
    default = -np.log(pure+1e-6).sum(-1)
    mixed = -np.log(weighted+1e-6).sum(-1)
    # Reward inertia information in the second-best segment, too.
    second = np.sort(schur[...,:2],axis=2)[:,:,-2]
    mixed -= .35*np.log(second+1e-12).sum(-1)
    return dict(default=default,mixed=mixed,coverage=pure,info=info,cos=cos,
                second=second,weighted=weighted,segment_schur=schur)


def verify_official(pred, stats, idtd):
    """Compare both vectorized formulas to the local IDTD checkout on actual candidates."""
    sys.path.insert(0,str(idtd))
    from consysid.active.env_partitioner import EnvPartitioner, EnvPartitionConfig
    from consysid.active.fim_evaluator import FIMConfig, FIMEvaluator
    device = torch.device("cpu")
    part = EnvPartitioner(EnvPartitionConfig(num_groups=2),8,device,
                          delta_vec=STEPS,num_candidates=len(pred))
    out = {}
    for key,power in (("coverage",1.),("weighted",ALPHA)):
        ev = FIMEvaluator(part,FIMConfig(expected_horizon=pred.shape[-2],num_segments=4,schur_eps=1e-12,
                                        decoupling_power=power),device)
        ev.reset()
        for frame in torch.from_numpy(pred).permute(3,0,1,2,4):
            ev.accumulate_step(frame.reshape(-1,2))
        ref = ev.compute_fim_objective()["decoupling_per_param_c"].numpy()
        np.testing.assert_allclose(stats[key][:len(pred)],ref,rtol=.003,atol=.00002)
        out[key] = float(abs(stats[key][:len(pred)]-ref).max())
    return out


def setup(count,device):
    import gymnasium as gym
    import isaaclab_tasks  # noqa
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa
    names,ix,records,models,bounds,_ = inputs()
    task = "Isaac-Pace-S800-v0"
    cfg = parse_env_cfg(task, device=device, num_envs=count)
    cfg.seed = 0
    assert list(cfg.sim2real.joint_order)==names
    first=records["high_kp"]
    configure_s800_multirate(cfg,first,"torque")
    for attr,key in (("stiffness","kp"),("damping","kd")):
        setattr(cfg.scene.robot.actuators["joints"],attr,dict(zip(names,first["experiment"][key].tolist())))
    env = gym.make(task,cfg=cfg)
    robot = env.unwrapped.scene["robot"]
    device = env.unwrapped.device
    ids = torch.tensor([robot.joint_names.index(k) for k in names],device=device,dtype=torch.int32)
    drive = robot.actuators["joints"]
    drive_ix = torch.tensor([names.index(k) for k in robot.joint_names],device=device)[drive.joint_indices]
    assert len(drive_ix)==len(names)
    return SimpleNamespace(**{k:v for k,v in locals().items() if k in
        ("names","ix","records","models","bounds","env","robot","device","ids","drive","drive_ix","cfg")})


def override_hip_gains(s, gains, idx, count):
    """Map one PD pair per command to both hip rolls in actuator order."""
    pd = torch.as_tensor(gains, device=s.device, dtype=s.drive.stiffness.dtype)
    if pd.shape != (count,2) or not torch.isfinite(pd).all() or (pd <= 0).any():
        raise ValueError("Expected a positive finite Kp/Kd pair per candidate")
    cols = torch.isin(s.drive_ix, torch.as_tensor(s.ix, device=s.device)).nonzero().flatten()
    if len(cols) != 2:
        raise ValueError("Expected exactly two hip roll actuator columns")
    for k, values in enumerate((s.drive.stiffness,s.drive.damping)):
        expected = values.clone()
        expected[:,cols] = pd[idx,k,None]
        values[:,cols] = pd[idx,k,None]
        if not torch.equal(values,expected):
            raise RuntimeError("Gain override changed an unrelated actuator")


@torch.inference_mode()
def simulate(s,commands,indices,targets,params,status,nominal=None,gains=None):
    """Vectorized replay of independently indexed commands, gains and parameter vectors."""
    from pace_sim2real import CMAESOptimizer
    env,robot,ids,ix,device = s.env,s.robot,s.ids,s.ix,s.device
    p=torch.stack(params)
    n=len(s.names)
    assert len(p)==len(indices)==len(targets)==env.unwrapped.num_envs
    assert torch.isfinite(p).all() and (p>=s.bounds[:,0]-1e-6).all() and (p<=s.bounds[:,1]+1e-6).all()
    order=torch.tensor([GROUPS.index(t) for t in targets],device=device)
    env.reset()
    attrs=(("stiffness","kp"),("damping","kd"))
    for attr,key in attrs:
        vals=torch.stack([s.records[t]["experiment"][key] for t in GROUPS]).to(device)
        getattr(s.drive,attr).copy_(vals[order][:,s.drive_ix])
    writer=SimpleNamespace(sim_params=p.to(device),device=device,armature_idx=slice(0,n),
        damping_idx=slice(n,2*n),friction_idx=slice(2*n,3*n),bias_idx=slice(3*n,4*n),delay_idx=4*n)
    pos=torch.stack([s.records[g]["dof_pos"][0] for g in GROUPS]).to(device)
    CMAESOptimizer.update_simulator(writer,robot,ids,pos[order])
    meta=actuator_metadata(env,s.cfg,ids,"torque")
    for g in set(targets):
        for attr,key in attrs:
            meta[key][s.drive_ix.cpu()]=getattr(s.drive,attr)[targets.index(g)].cpu()
        validate_recording(s.records[g],s.names,ix,meta,allow_real_delay_override=True,s800_multirate=True)
    idx=torch.tensor(indices,device=device)
    # Validate the original recording first. This override is a simulation
    # design variable and must never change the recorded gain metadata.
    if gains is not None:
        override_hip_gains(s,gains,idx,len(commands))
    cmd=torch.as_tensor(commands,dtype=torch.float32,device=device).T.contiguous()
    actions=torch.zeros(env.action_space.shape,device=device)
    actions[:,ids]=s.records["high_kp"]["des_dof_pos"][0].to(device)
    hip=ids[ix]
    q=torch.empty(len(p),N,2,device=device)
    if nominal is not None:
        sel=torch.tensor(nominal,device=device)
        states=torch.empty(len(sel),N,n,device=device)
        speeds=torch.empty(len(sel),N,2,device=device)
        torque=torch.empty_like(speeds)
    for i in range(N):
        if i%1100==0:
            status(f"frame {i}/{N}")
        q[:,i]=robot.data.joint_pos[:,hip]
        if nominal is not None:
            states[:,i]=robot.data.joint_pos[sel][:,ids]
            speeds[:,i]=robot.data.joint_vel[sel][:,hip]
        ref=cmd[i,idx]
        actions[:,hip[0]]=ref
        actions[:,hip[1]]=-ref
        env.step(actions)
        if nominal is not None:
            torque[:,i]=robot.data.applied_torque[sel][:,hip]
    if (s.drive.physics_ticks,s.drive.pd_ticks)!=(22000,11000):
        raise RuntimeError("Clock mismatch or unexpected reset")
    physical=q.cpu().numpy()
    if not np.isfinite(physical).all():
        raise ValueError("Nonfinite simulation")
    extra={} if nominal is None else dict(states=states.cpu().numpy(),speed=speeds.cpu().numpy(),
                                          torque=torque.cpu().numpy())
    return physical,physical-p[:,None,3*n:4*n][:,:,ix].numpy(),extra


def search_layout(s,count):
    indices,targets,params=[],[],[]
    for i in range(count):
        for t in TARGETS:
            p=s.models["B_10ms"][t]
            for k in range(-1,8):
                q=p.clone()
                if k>=0:
                    q[(k//2)*len(s.names)+s.ix[k%2]]+=STEPS[k]
                indices.append(i)
                targets.append(t)
                params.append(q)
        indices.append(i)
        targets.append("high_kp")
        params.append(s.models["B_10ms"]["high_kp"])
    return indices,targets,params


def status(out,msg):
    line=f"{datetime.now():%F %T}  {msg}"
    print(line,flush=True)
    atomic(out/"status.txt",line+"\n")


def search(args):
    from cmaes import CMA
    out=args.output
    pop=args.population
    count=pop*2+1
    s=setup(count*19,args.device)
    base=s.records["high_kp"]["des_dof_pos"][:,s.ix].numpy()
    np.testing.assert_array_equal(base[:,0],-base[:,1])
    baseline=base[:,0]
    indices,targets,params=search_layout(s,count)
    # One common initial population, followed by two equal-budget independent updates.
    start=np.r_[np.linspace(.11,.85,KNOTS),np.full(KNOTS,.74)]
    opts=[CMA(mean=start,sigma=.27,bounds=np.tile([0.,1.],(DIM,1)),population_size=pop,
              seed=args.seed,n_max_resampling=5) for mode in MODES]
    rows=[]
    best={}
    for gen in range(1,args.generations+1):
        batches=[np.stack([opt.ask() for _ in range(pop)]) for opt in opts]
        if gen==1:
            np.testing.assert_array_equal(*batches)
            # Preserve equal initial conditions. Add an independent shared pilot pool.
            batches[1]=np.random.default_rng(args.seed+1).uniform(.05,.98,size=batches[1].shape)
        z=np.concatenate(batches)
        commands=np.vstack([baseline,generate(z,baseline)])
        label=f"search {gen}/{args.generations}"
        physical,y,_=simulate(s,commands,indices,targets,params,lambda msg:status(out,label+" "+msg))
        pred=y.reshape(count,19,N,2)[:,:18].reshape(count,2,9,N,2)
        st=statistics(pred)
        if gen==1:
            delta=verify_official(pred[:3],st,args.idtd)
            atomic(out/"official_check.json",json.dumps(delta,indent=2))
        # High Kp affects the motion screen only. A negative roll is an inward excursion.
        outward=physical.reshape(count,19,N,2)*np.array([1.,-1.])
        margin=outward.min(axis=(1,2,3))
        peak=outward.max(axis=(1,2,3))
        feasible=(margin>=0.) & (peak<=.65)
        # Original Chirp remains the reference even when outside the candidate screen.
        penalty=1e4*((-margin).clip(min=0)+(peak-.65).clip(min=0)) + (~feasible)*1e3
        scores={key:st[key].max(axis=1) for key in MODES}
        np.savez_compressed(out/f"round_{gen}.npz",z=z,commands=commands,**st,margin=margin,peak=peak,
                            feasible=feasible,alpha=ALPHA,targets=TARGETS,steps=STEPS)
        for i in range(count):
            row=dict(generation=gen,index=i,source="chirp" if not i else ("shared" if gen==1 else MODES[(i-1)//pop]),
                     feasible=bool(feasible[i]),min_outward=margin[i],max_outward=peak[i],
                     default=scores["default"][i],mixed=scores["mixed"][i])
            for j,t in enumerate(TARGETS):
                row[t+"_arm"]=st["info"][i,j,:2].mean()
                row[t+"_cos"]=st["cos"][i,j].mean()
            rows.append(row)
        for j,(mode,opt) in enumerate(zip(MODES,opts)):
            subset=np.arange(1,count) if gen==1 else np.arange(1+j*pop,1+(j+1)*pop)
            ranked=subset[np.argsort((scores[mode]+penalty)[subset])]
            # Shared pilot pool initializes each strategy using its own objective.
            opt.tell([(z[i-1].copy(),float(scores[mode][i]+penalty[i])) for i in ranked[:pop]])
            for i in ranked:
                if feasible[i] and (mode not in best or scores[mode][i]<best[mode][0]):
                    best[mode]=(float(scores[mode][i]),gen,int(i))
        table(out/"search.csv",rows)
        atomic(out/"best.json",json.dumps(best,indent=2))
        status(out,f"{label} completed, feasible {feasible[1:].sum()}/{2*pop}, best {best}")
    if len(best)!=2:
        raise RuntimeError("No feasible winner")
    s.env.close()
    status(out,"SEARCH DONE")


if __name__=="__main__":
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser()
    parser.add_argument("--population",type=int,default=40)
    parser.add_argument("--generations",type=int,default=3)
    parser.add_argument("--seed",type=int,default=32)
    parser.add_argument("--idtd",type=Path,default=ROOT.parent/"IDTD")
    parser.add_argument("--output",type=Path,default=OUT)
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    if args.generations<1 or args.population<2:
        parser.error("Need at least one generation and two samples")
    args.output.mkdir(parents=True,exist_ok=False)
    atomic(args.output/"config.json",json.dumps(vars(args),default=str,indent=2))
    app=AppLauncher(args)
    try:
        search(args)
    finally:
        app.app.close()
