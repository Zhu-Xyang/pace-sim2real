"""T800 Pro suspension cycle. Offline only. Run --headless, then --analyze.

Use the recorded initial state and the SDK entry path, followed by a manual
switch to PD Stand. No reset of the robot or torque queue across transitions.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
import t800pro_fim as fim
from t800pro_fim import check

DT = .002
LAGS = (0, 8, 10, 12, 14, 16)
SOURCE = fim.REPORT/'idtd_batch/suspended'
OUT = SOURCE/'cycle'
SDK = fim.ROOT.parent/'engineai_robotics_native_sdk'
PROFILES = {
    'hip_roll': dict(group=0, center=[.50,-.50], holds={},
                     raw='hip_roll_hA1nH1/chirp_1797754983260858490_190324'),
    'knee_pitch': dict(group=9, center=[1.05,1.05],
                       holds={'HIP_PITCH':(810.,18.75),'HIP_ROLL':(360.,18.75),'HIP_YAW':(440.,12.5)},
                       raw='knee_pitch_ljY4Ta/chirp_1797756061205338820_222918'),
}


def plan_pd(names, base, pair, sweep, holds):
    """Build Chirp-only gains. Leave the Stand config and recording unchanged."""
    names = list(names)
    gains = np.array(base, dtype='f', copy=True)
    check(gains.shape == (2,len(names)) and pair.upper() not in holds, 'Overlapping PD assignments')
    for kind, values in [(pair.upper(),sweep), *holds.items()]:
        matches = [i for i,n in enumerate(names) if n[4:-2]==kind]
        check(len(matches)==2 and {names[i][-2:] for i in matches}=={'_L','_R'}, 'Invalid pair')
        check(np.shape(values)==(2,) and np.isfinite(values).all() and min(values)>0, 'Invalid gains')
        gains[:,matches] = np.asarray(values)[:,None]
    return gains


def blend(s):
    return s**3*(10+s*(-15+6*s))


def entry_path(start, points, ticks):
    check(ticks%len(points)==0, 'Entry timing')
    n = ticks//len(points)
    w = blend(np.arange(1,n+1)/n)[:,None]
    path = np.vstack([start,points])
    return np.vstack([a+w*(b-a) for a,b in zip(path,path[1:])]).astype('f')


def inputs(pair, sdk):
    profile = PROFILES[pair]
    d, p, _ = fim.baseline_anchor(pair)
    d, p = d['baseline'], p['baseline']
    m, rec, names, ix = d['capture_manifest'],d['experiment'],d['joint_order'],d['fit']['fitted_joints']
    full = m['full_joint_names']
    ids = [full.index(n) for n in names]
    check(len(names)==22 and len(full)==43 and round(float(p[-1]))==6, 'Wrong model')
    stand = yaml.safe_load((sdk/'assets/config/t800pro/pd_stand/robot.yaml').read_text())
    stand43 = np.array([sum(stand[k],[]) for k in ('desired_joint_position','stiffness','damping')])
    zero,kp,kd = stand43[:,ids].astype('f')
    check(stand['duration']==3. and stand['initial_joint_position_bias_threshold']==1.2,'Stand changed')
    path = fim.ROOT/'logs/t800pro_real'/profile['raw']
    check(yaml.safe_load((path/'status.yaml').read_text())['result']=='complete','Incomplete input')
    with (path/'raw.csv').open() as f:
        r = next(csv.DictReader(f))
    q,v = np.array([[float(r[k+'/'+n]) for n in names] for k in ('q','qd')],dtype='f')
    check(int(r['tick'])==int(r['phase'])==0 and np.isfinite([q,v]).all(),'Bad entry state')
    root = sdk/'tools/sys_id'
    spec = importlib.util.spec_from_file_location('sdk_chirp',root/'prepare_chirp.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    config = yaml.safe_load(tool.T800_CONFIG.read_text())
    config['joint_names'] = names
    center = d['des_dof_pos'][0].numpy().copy()
    center[ix] = profile['center']
    target = np.array(m['hold_position'])
    target[ids] = center
    guards = tool.t800_motion_guards(config,pair,full,stand43[0],target)
    check(guards['sweep_tracking_error_limit']==m['sweep_tracking_error_limit'],'Sweep guard changed')
    waypoints = np.array(guards.get('entry_waypoints',[target]))[:,ids]
    stop = round(guards.get('entry_duration',m['entry_duration'])/DT)
    check(stop==round(m['entry_duration']/DT) and m['gain_ramp_duration']==2, 'Entry timing changed')
    entry = entry_path(q,waypoints,stop)
    check(abs(waypoints[0]-q).max()<=m['initial_error_limit'],'Entry too far')
    if len(waypoints)>1:
        check(abs(q-zero).max()<=guards['entry_waypoint_tolerance'],'Start outside waypoint tolerance')
    with np.load(SOURCE/f"test{profile['group']}_12.npz") as z:
        refs, pd, scale = z['refs'],z['pd'],z['scale']
    check(refs.shape==(3,11000,2) and np.isfinite(refs).all(),'Bad references')
    base = np.stack([rec['kp'],rec['kd']])
    gains = np.stack([plan_pd(names,base,pair,s,profile['holds']) for s in pd])
    np.testing.assert_allclose(gains[0],base*scale,atol=1e-6)
    np.testing.assert_array_equal(gains[0],gains[1])
    plan = np.tile(center,(3,11000,1))
    plan[:,:,ix] = refs
    np.testing.assert_allclose(plan[:,[0,-1]],np.tile(center,(3,2,1)),atol=1e-6)
    refs = np.concatenate([np.tile(entry,(3,1,1)),np.tile(center,(3,1000,1)),plan,
                           np.tile(center,(3,250,1))],axis=1)
    return SimpleNamespace(pair=pair,profile=profile,d=d,p=p,m=m,rec=rec,names=names,ix=ix,
                           stand=stand,stand43=stand43,zero=zero,kp=kp,kd=kd,q=q,v=v,center=center,
                           waypoints=waypoints,stop=stop,base=base,pd=pd,gains=gains,plan=plan,refs=refs)


def probes(sdk):
    """Change one factor at a time. A reverse approach is simulation-only."""
    from copy import copy
    baseline = inputs('hip_roll',sdk)
    variants = []
    for name,kp,kd in [('yaw110',110.,5.),('yaw220',220.,8.),('yaw440',440.,12.5)]:
        b = copy(baseline)
        b.gains = np.stack([plan_pd(b.names,b.base,b.pair,s,{'HIP_YAW':(kp,kd)}) for s in b.pd])
        b.pair = name
        variants.append(b)
    b = copy(baseline)
    b.pair = 'approach'
    reverse = entry_path(b.center,[b.zero],2500)
    b.refs = np.concatenate([b.refs,np.tile(reverse,(3,1,1)),np.tile(b.zero,(3,500,1))],axis=1)
    variants.append(b)
    d,point,_ = fim.baseline_anchor('hip_yaw')
    for pair in PROFILES:
        b = inputs(pair,sdk)
        b.pair = pair+'_yawfit'
        cols = [j+22*k for k in range(4) for j in d['baseline']['fit']['fitted_joints']]
        b.p = b.p.clone()
        b.p[cols] = point['baseline'][cols]
        variants.append(b)
    return variants


def study(sdk,mode):
    if mode=='probe':
        return probes(sdk)
    if mode=='confirm':
        # Retest the smallest changed holding PD with both models, including A and B.
        src = {b.pair:b for b in probes(sdk)}
        base, other = src['yaw110'],src['hip_roll_yawfit']
        base.pair, other.pair = 'hold110','hold110_yawfit'
        other.gains = base.gains.copy()
        base.profile = other.profile = dict(base.profile,holds={'HIP_YAW':(110.,5.)})
        return [base,other]
    return [inputs(pair,sdk) for pair in PROFILES]


def simulate(device,sdk,mode,*,jobs=None,folder=OUT,fixture=None,return_stand=True,trace_axes=None):
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa
    from pace_sim2real import CMAESOptimizer
    from experiment_utils import configure_t800pro_hands,configure_recording_clock,configure_delay

    preview = mode in ('preview','coupled_preview')
    if not preview:
        folder.mkdir(parents=True,exist_ok=True)
    if jobs is None:
        records = study(sdk,mode)
        jobs = [(r,k,lag) for r in records for lag in LAGS for k in ((2,) if mode=='probe' else range(3))]
    records = list({id(b):b for b,k,lag in jobs}.values())
    r = records[0]
    tail = 2500 if return_stand else 0
    task = 'Isaac-Pace-T800Pro-v0'
    n = len(jobs)
    cfg = parse_env_cfg(task,device=device,num_envs=n)
    cfg.seed = r.d['fit']['seed']
    configure_t800pro_hands(cfg,r.d)
    configure_recording_clock(cfg,r.rec)
    configure_delay(cfg,'torque')
    check(cfg.decimation==1 and abs(cfg.sim.dt-DT)<1e-9,'Clock mismatch')
    if preview:
        check(n==1 and not return_stand and (fixture is not None)==(mode=='preview'),
              'Expected one seated or free coupled preview')
        cfg.sim.render_interval = round(.020 / cfg.sim.dt)
        cfg.viewer.eye = (2.20,-2.15,1.52)
        cfg.viewer.lookat = (.14,0.,.93)
    state = cfg.scene.robot.init_state
    state.pos = (*state.pos[:2],1.2 if fixture is None else fixture['base_height_m'])
    if fixture is not None:
        from s800_fixture import add_fixture_to_scene,add_contact_sensor
        add_fixture_to_scene(cfg.scene,fixture,state.pos,state.rot,root='{ENV_REGEX_NS}')
        add_contact_sensor(cfg.scene)
        cfg.scene.robot.spawn.activate_contact_sensors = True
    for attr,k in [('stiffness','kp'),('damping','kd')]:
        setattr(cfg.scene.robot.actuators['joints'],attr,dict(zip(r.names,r.rec[k].tolist())))
    if 'self_collisions' in r.rec:
        cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = r.rec['self_collisions']
    for b in records:
        check(b.names==r.names and b.rec['asset']==r.rec['asset'] and
              b.rec.get('self_collisions')==r.rec.get('self_collisions'),'Incompatible models')
    env = gym.make(task,cfg=cfg)
    try:
        robot = env.unwrapped.scene['robot']
        device = env.unwrapped.device
        ids = torch.tensor([robot.joint_names.index(k) for k in r.names],device=device,dtype=torch.int32)
        drive = robot.actuators['joints']
        drive_ids = torch.arange(22,device=device)[drive.joint_indices]
        order = ids.long().argsort()[drive_ids]
        check(torch.equal(ids[order].long(),drive_ids) and len(order)==22,'Joint mapping')
        def tensor(values):
            return torch.as_tensor(np.stack(values),device=device,dtype=torch.float32)
        params = torch.stack([b.p for b,k,lag in jobs]).to(device)
        params[:,88] = torch.tensor([lag//2 for b,k,lag in jobs],device=device)
        fixed = SimpleNamespace(sim_params=params,device=device,delay_idx=88,
                                armature_idx=slice(0,22),damping_idx=slice(22,44),
                                friction_idx=slice(44,66),bias_idx=slice(66,88))
        def assign(rows,pd):
            for j,a in enumerate((drive.stiffness,drive.damping)):
                a[rows] = pd[rows,j][:,order]
                check(torch.equal(a[rows][:,order.argsort()],pd[rows,j]),'PD mapping')
        with torch.inference_mode():
            env.reset()
            CMAESOptimizer.update_simulator(fixed,robot,ids,tensor([b.q for b,k,lag in jobs]))
            robot.write_joint_velocity_to_sim(tensor([b.v for b,k,lag in jobs]),joint_ids=ids)
            check(torch.equal(drive.torques_delay_buffer.time_lags,params[:,88].int()),'Delay mismatch')
            pd = tensor([b.gains[k] for b,k,lag in jobs])
            stand = tensor([[b.kp,b.kd] for b,k,lag in jobs])
            assign(slice(None),pd)
            m = max(b.refs.shape[1] for b in records)+tail
            cmd = torch.zeros((n,m,22),device=device)
            target_v = torch.zeros_like(cmd)
            history = torch.empty((n,m+1,2,22),device=device)
            tau = torch.empty_like(cmd)
            if fixture is not None:
                sensor = env.unwrapped.scene.sensors['fixture_contact']
                forces = torch.empty((n,m),device=device)
            action = torch.zeros(env.action_space.shape,device=device)
            reset = torch.zeros(n,dtype=torch.bool,device=device)
            transitions = {}
            for b in records:
                rows = [i for i,(sample,_,_) in enumerate(jobs) if b is sample]
                length = b.refs.shape[1]
                cmd[rows,:length] = tensor([b.refs[jobs[i][1]] for i in rows])
                transitions.setdefault(length,[]).extend(rows)
            for i in range(m+1):
                history[:,i,0] = robot.data.joint_pos[:,ids]
                history[:,i,1] = robot.data.joint_vel[:,ids]
                if i==m:
                    break
                if return_stand and i in transitions:
                    rows = transitions[i]
                    assign(rows,stand)
                    # PD Stand Enter reads current encoder, then uses a quintic with velocity target.
                    start = history[rows,i,0]-params[rows,66:88]
                    delta = tensor([jobs[j][0].zero for j in rows])-start
                    u = (torch.arange(m-i,device=device)/1500).clamp(max=1)
                    cmd[rows,i:] = start[:,None]+blend(u)[None,:,None]*delta[:,None]
                    target_v[rows,i:] = (10*u**2*(1-u)**2)[None,:,None]*delta[:,None]
                action[:,ids] = cmd[:,i]
                if return_stand and i>=min(transitions):
                    robot.set_joint_velocity_target(target_v[:,i],joint_ids=ids)
                _,_,term,trunc,_ = env.step(action)
                reset |= term|trunc
                tau[:,i] = robot.data.applied_torque[:,ids]
                if fixture is not None:
                    forces[:,i] = sensor.data.net_forces_w.norm(dim=-1).amax(1)
                if i%2500==0:
                    print('CYCLE',n,i,m,flush=True)
            check(not reset.any() and all(torch.isfinite(batch).all() for x in (history,tau) for batch in x.split(4)), 'Reset or nonfinite')
            if preview:
                print(f'[preview] Completed {m*DT:g} s. No files written.',flush=True)
                return
            if trace_axes is not None:
                check(not return_stand and fixture is not None,'Sensitivity mode requires a fixture')
                return (history[:,:-1,0,trace_axes].cpu().numpy(),
                        forces.amax(dim=1).cpu().numpy())
            for i,(b,k,lag) in enumerate(jobs):
                end = b.refs.shape[1]+tail
                extras = {} if fixture is None else {'force':forces[i,:end].cpu().numpy()}
                np.savez(folder/f'{b.pair}_{"ABC"[k]}_{lag}.npz',history=history[i,:end+1].cpu().numpy(),
                         cmd=cmd[i,:end].cpu().numpy(),target_v=target_v[i,:end].cpu().numpy(),
                         tau=tau[i,:end].cpu().numpy(),pd=pd[i].cpu().numpy(),stand=stand[i].cpu().numpy(),
                         params=params[i].cpu().numpy(),**extras)
            print('COMPLETED cycles',n,flush=True)
    finally:
        env.close()


def phase_ranges(entry):
    t = entry+1000
    end = t+11000
    return dict(entry=(0,entry),settle=(entry,t),rest1=(t,t+500),active=(t+500,end-500),
                rest2=(end-500,end),center=(end,end+250),return_stand=(end+250,end+1750),
                final=(end+1750,end+2750),plan22=(t,end),cycle=(0,end+2750))


def metrics(b,k,lag,shape):
    from s800_clearance import with_midpoints, box_gap
    case = 'ABC'[k]
    with np.load(OUT/f'{b.pair}_{case}_{lag}.npz') as z:
        h, cmd, tv, tau, pd, stand, par = [z[key] for key in
            ('history','cmd','target_v','tau','pd','stand','params')]
    cut = b.refs.shape[1]
    np.testing.assert_array_equal(cmd[:cut],b.refs[k])
    np.testing.assert_array_equal(pd,b.gains[k])
    np.testing.assert_array_equal(stand,[b.kp,b.kd])
    np.testing.assert_array_equal(par[:-1],b.p.numpy()[:-1])
    check(par[-1]*2==lag and len(h)==cut+2501,'Incorrect lag or length')
    q, v = h[:,0],h[:,1]
    enc = q-par[66:88]
    np.testing.assert_allclose(enc[0],b.q,atol=1e-6)
    np.testing.assert_allclose(cmd[cut],enc[cut],atol=1e-6)
    np.testing.assert_allclose(cmd[-1],b.zero,atol=1e-6)
    check(not tv[:cut].any() and not tv[-999:].any(),'Unexpected velocity reference')
    limits = np.array([shape.limits[n] for n in b.names])
    margin = np.minimum(q-limits[:,0],limits[:,1]-q)
    enc_margin = np.minimum(enc-limits[:,0],limits[:,1]-enc)
    eff = b.rec['effort_limit'].numpy()
    held = np.setdiff1d(np.arange(22),b.ix)
    pre = cmd-enc[:-1]
    err = abs(cmd-enc[1:])
    speed = abs(v)
    pred = pre*pd[0]+(tv-v[:-1])*pd[1]
    pred[cut:] = pre[cut:]*stand[0]+(tv[cut:]-v[cut:-1])*stand[1]
    demand = abs(pred)/eff
    tol = b.m['tracking_error_limit']
    cap = np.full_like(err,tol)
    cap[b.stop+1500:b.stop+11500,b.ix] = b.m['sweep_tracking_error_limit']
    wp = np.zeros_like(err)
    if len(b.waypoints)>1:
        for j,point in enumerate(b.waypoints):
            t = (j+1)*b.stop//len(b.waypoints)
            wp[t-1] = abs(enc[t]-point)
            if j+1<len(b.waypoints):
                check(abs(enc[t]-b.waypoints[j+1]).max()<=b.m['initial_error_limit'],'Next segment too far')
    events = dict(tracking=err>cap,speed=speed[1:]>b.m['measured_velocity_limit'],
                  torque=abs(tau)>eff,pd=demand>1,encoder=enc_margin[1:]<0,
                  waypoint=wp>b.m.get('entry_waypoint_tolerance',np.inf))
    handoff = float(abs(enc[cut]-b.zero).max())
    events['stand'] = np.zeros_like(err,dtype=bool)
    events['stand'][cut] = abs(enc[cut]-b.zero)>b.stand['initial_joint_position_bias_threshold']
    stride = 1 if lag==12 or case=='C' else 5
    dense = with_midpoints(q) if stride==1 else q[::5]
    frames = shape.frames(dense)
    gap = np.minimum.reduce([box_gap(*frames[a],*frames[c]) for a,c in shape.pairs])
    ground = np.minimum.reduce([p[:,2]+shape.base_height-(abs(r[:,2,:])*half).sum(1)
                                for p,r,half in frames.values()])
    result = []
    phases = phase_ranges(b.stop)
    if b.pair=='approach':
        phases.update(approach=(cut-3000,cut),return_stand=(cut,cut+1500),
                      final=(cut+1500,cut+2500),cycle=(0,cut+2500))
    for name,(a,c) in phases.items():
        sl = slice(a,c)
        post = slice(a+1,c+1)
        geom = slice(2*a,2*c+1) if stride==1 else slice(a//5,c//5+1)
        moving = err[sl][:,b.ix]
        violations = []
        for key,bad in events.items():
            ii,jj = np.nonzero(bad[sl])
            if len(ii):
                violations.append((int(a+ii[0]+(key not in ('pd','stand'))),key,b.names[jj[0]]))
        when,issue,joint = min(violations,default=(None,'',''))
        gap_min = gap[geom].min()
        geo = gap_min>=.02 and ground[geom].min()>=.02 and margin[a:c+1].min()>=.01
        fast = np.unravel_index(speed[post].argmax(),speed[post].shape)[1]
        row = dict(pair=b.pair,case=case,lag_ms=lag,phase=name,start_s=a*DT,duration_s=(c-a)*DT,
                   rms_rad=np.sqrt((moving**2).mean()),peak_rad=moving.max(),hold_rad=err[sl][:,held].max(),
                   max_speed=speed[post].max(),fastest=b.names[fast],torque_Nm=abs(tau[sl]).max(),
                   sweep_Nm=abs(tau[sl][:,b.ix]).max(),pd_fraction=demand[sl].max(),
                   tau_fraction=(abs(tau[sl])/eff).max(),margin_rad=margin[a:c+1].min(),
                   gap_mm=gap_min*1000,ground_mm=ground[geom].min()*1000,dense=stride==1,
                   wp_rad=wp[sl].max(),stand_entry_rad=handoff,endpoint_rad=err[c-1].max(),
                   endpoint_speed=speed[c].max(),geometry=bool(geo),pass_motion=not violations,
                   issue=issue,axis=joint,first_s=when*DT if when is not None else '',
                   failures=' '.join(e[1] for e in sorted(violations)))
        result.append(row)
    return result


def export_review(b,rows,folder=OUT):
    """Export references for the SDK offline checker, never a runnable hardware plan."""
    import hashlib
    folder.mkdir(parents=True,exist_ok=True)
    pair = 'hip_roll' if b.pair=='hold110' else b.pair
    file = folder/f'{pair}_C.csv'
    np.savetxt(file,np.column_stack([np.arange(11000)*DT,b.plan[2]]),delimiter=',',
               fmt='%.17g',header=','.join(['time',*b.names]),comments='')
    row, = [r for r in rows if r['pair']==b.pair and r['case']=='C' and
            r['phase']=='cycle' and r['lag_ms']==12]
    item = dict(pair=pair,case='C',allow_hardware=False,kind='suspended_cycle_review',
                trajectory_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                names=b.names,center=b.center.tolist(),sweep_pd=b.pd[2].tolist(),
                hold_pd=b.profile['holds'],plan_pd=b.gains[2].tolist(),stand=b.stand43.tolist(),
                entry=b.waypoints.tolist(),entry_ticks=b.stop,
                nominal_motion=bool(row['pass_motion']),nominal_geometry=bool(row['geometry']))
    (folder/f'{pair}_review.json').write_text(json.dumps(item,indent=2,allow_nan=False)+'\n')


def analyze(sdk,mode):
    probe = mode=='probe'
    from s800_clearance import LegClearance
    rows = []
    for b in study(sdk,mode):
        pair = b.pair
        shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf'/b.rec['asset'],b.names,base_height=1.2)
        for lag in (12, *[x for x in LAGS if x!=12]):
            for k in ((2,) if probe else (2,0,1)):
                block = metrics(b,k,lag,shape)
                rows.extend(block)
                print(pair,lag,'ABC'[k],[(r['phase'],r['issue'],round(r['gap_mm'],1))
                     for r in block[:8] if r['issue'] or not r['geometry']],flush=True)
        if mode=='phases':
            export_review(b,rows)
            if pair=='knee_pitch':
                export_review(b,rows,OUT/'hold110')
        if mode=='confirm' and pair=='hold110':
            export_review(b,rows,OUT/'hold110')
    with (OUT/('probes.csv' if probe else mode+'.csv')).open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk',type=Path,default=SDK)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--probe',dest='study',action='store_const',const='probe')
    stages.add_argument('--confirm',dest='study',action='store_const',const='confirm')
    parser.set_defaults(study='phases')
    parser.add_argument('--analyze',action='store_true')
    if parser.parse_known_args()[0].analyze:
        args = parser.parse_args()
        analyze(args.sdk,args.study)
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    app = AppLauncher(args)
    try:
        simulate(args.device,args.sdk,args.study)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


if __name__=='__main__':
    main()
