"""Offline seated knee design. Does not generate or activate hardware plans."""
import argparse
import csv
from copy import copy

import numpy as np
import t800pro_cycle as c
from s800_fixture import load_fixture_spec

OUT = c.fim.REPORT/'idtd_batch/knee_stand'
PITCH = [0,6]
KNEE = [3,9]
PD = [(540,18.75),(810,18.75),(810,25),(1080,18.75),(1080,25),(1080,32)]
POSTURES = [(1.45,.22,1.25),(1.55,.18,1.35),(1.60,.22,1.40),(1.66,.18,1.45)]
LAGS = (0,8,10,12,14,16)


def posture(pitch,roll,knee,arms=.55):
    center = np.zeros(22,dtype='f')
    center[PITCH] = -pitch
    center[[1,7]] = roll,-roll
    center[KNEE] = knee
    center[[13,18]] = arms,-arms
    return center


def design(base,name,pose,pd,scale=1.,anti=False):
    b = copy(base)
    b.pair = name
    b.center = posture(*pose)
    b.pose = pose
    b.hip = pd
    b.anti = anti
    b.scale = scale
    b.gains = base.gains.copy()
    b.gains[:,:,PITCH] = np.array(pd)[:,None]
    b.plan = np.tile(b.center,(3,11000,1))
    wave = base.plan[:,:,KNEE]-base.center[KNEE]
    np.testing.assert_allclose(wave[:,:,0],wave[:,:,1],atol=1e-6)
    if anti:
        wave[:,:,1]*=-1
    b.plan[:,:,KNEE] += scale*wave
    b.q,b.v = b.center.copy(),np.zeros(22,dtype='f')
    b.stop = 0
    b.refs = np.concatenate([np.tile(b.center,(3,1000,1)),b.plan],axis=1)
    return b


def search(base):
    for i,pose in enumerate(POSTURES):
        for j,pd in enumerate(PD):
            for k,(scale,anti) in enumerate([(1.,False),(.8,False),(1.,True)]):
                b = design(base,f'p{i}_g{j}_w{k}',pose,pd,scale,anti)
                yield b,2,12
            if j in (1,4):
                yield design(base,f'p{i}_g{j}_a',pose,pd),0,12


def alternate(b,which):
    p=b.p.clone()
    for pair in which:
        d,v,_=c.fim.baseline_anchor(pair)
        ix=[j+22*k for k in range(4) for j in d['baseline']['fit']['fitted_joints']]
        p[ix]=v['baseline'][ix]
    return p


def sequence(b, start):
    # The existing single folded knee approach would command >1 rad at the first segment.
    # Keep every segment within the original limit, including the waypoint tolerance.
    ready=posture(.51,.34,.05)
    points=np.stack([ready,posture(.94,.32,.40),posture(1.32,.28,.90),b.center])
    b.q = start.copy()
    b.waypoints=points
    c.check(np.abs(np.diff(np.vstack([start,points]),axis=0)).max()+.15<=1.,'Entry segment')
    b.stop=5000
    entry=c.entry_path(start,points,b.stop)
    reverse=c.entry_path(b.center,points[-2::-1],3750)
    b.refs=np.concatenate([np.tile(entry,(3,1,1)),b.refs,np.tile(b.center,(3,250,1)),
                           np.tile(reverse,(3,1,1)),np.tile(ready,(3,500,1))],axis=1)
    return b


def verify(base):
    models=[base.p,alternate(base,('hip_pitch',)),alternate(base,('hip_pitch','hip_roll','hip_yaw'))]
    for label,g,scale,anti,m in [('same',4,1,False,0),('damped',5,1,False,0),
                                ('soft',1,1,False,0),('small',5,.8,False,0),
                                ('opposite',5,1,True,0),('pitchfit',5,1,False,1),
                                ('allfit',5,1,False,2),('all25',4,1,False,2),
                                ('smallfit',5,.8,False,2)]:
        b=design(base,label,POSTURES[2],PD[g],scale,anti)
        b.p=models[m]
        sequence(b,posture(.51,.34,.05))
        for lag in (LAGS if not anti else (12,)):
            yield b,2,lag
            if lag==12 and label in ('same','damped','small','allfit'):
                yield b,0,lag
    # Explicit overlap check at the measured, near-zero start on the stand.
    b=design(base,'standing',POSTURES[2],PD[5])
    path=next((c.fim.ROOT/'logs/t800pro_real/hip_pitch_gv1smq0u').glob('chirp*/raw.csv'))
    with path.open() as f:
        first=next(csv.DictReader(f))
    b.q,b.v=np.array([[float(first[key+'/'+n]) for n in b.names] for key in ('q','qd')],dtype='f')
    yield sequence(b,b.q),2,12


def seated_cycle(base,name,pd,scale=1.,anti=False):
    b=design(base,name,(1.60,.24,1.40),pd,scale,anti)
    b.center[[2,8]]=[-.15,.15]
    b.plan[:,:,[2,8]]=b.center[[2,8]]
    b.refs[:,:,[2,8]]=b.center[[2,8]]
    return sequence(b,posture(.51,.34,.05))


def preview_job(base,reduced=False):
    name,scale=('reduced0',.8) if reduced else ('preferred0',1.)
    return seated_cycle(base,name,PD[5],scale),2,12


def revised(base):
    models=[base.p,alternate(base,('hip_pitch','hip_roll','hip_yaw'))]
    for name,j,amp,anti in [('preferred',5,1.,False),('reduced',5,.8,False),('anti',5,1.,True),
                            ('stock',4,1.,False),('previous',1,1.,False)]:
        for s,p in enumerate(models):
            b=seated_cycle(base,name+str(s),PD[j],amp,anti)
            b.p=p
            for lag in (LAGS if name in ('preferred','reduced','stock') else (12,)):
                yield b,2,lag
                if name in ('preferred','reduced') and lag==12:
                    yield b,0,lag


def information(args,base):
    """A and C under identical held gains and amplitudes. Reuse the five-step knee stencil."""
    import t800pro_idtd as idtd
    cfg,pt,_=c.fim.baseline_anchor('knee_pitch')
    keys,values,cols=c.fim.design(cfg,pt)
    ix=[i for i,k in enumerate(keys) if k=='baseline' or len(k.split('/'))==4]
    keys=[keys[i] for i in ix]
    values=values[ix]
    jobs=[]
    labels=[]
    for b,k,lag in revised(base):
        if k!=0 or lag!=12:
            continue
        labels.append(b.pair)
        for which in (0,2):
            for v in values:
                r=copy(b)
                r.p=b.p.clone()
                r.p[cols]=v[cols]
                r.refs=b.refs[:,:17000]
                jobs.append((r,which,lag))
    q,forces=c.simulate(args.device,c.SDK,None,jobs=jobs,folder=OUT/'revised',
                        fixture=load_fixture_spec(),return_stand=False,trace_axes=KNEE)
    y=q[:,6000:].reshape(len(labels),2,len(keys),11000,2)-values[:,[69,75]].numpy()[None,None,:,None,:]
    forces=forces.reshape(len(labels),2,len(keys))
    np.savez(OUT/'revised/response.npz',y=y,forces=forces,labels=labels,keys=keys,selected=values[:,cols].numpy())
    rows=[]
    for i,name in enumerate(labels):
        for h in c.fim.SCALES:
            info=np.stack([idtd.stats(j)[0] for j in idtd.jacobian(y[i],keys,values[:,cols].numpy(),h)])
            ratio=info[1]/info[0]
            rows.append(dict(name=name,step=h,contact_A=forces[i,0].max(),contact_C=forces[i,1].max(),
                             min_ratio=ratio.min(),**dict(zip(c.fim.FIELDS,ratio.mean(0))),
                             **{'C_'+field:value for field,value in zip(c.fim.FIELDS,info[1].mean(0))}))
    write('revised/fim.csv',rows)
    print('FIM complete',len(jobs),flush=True)


def run(args,base):
    if args.stage=='preview':
        job=preview_job(base,args.reduced)
        print(f'[preview] {job[0].pair} C, 500 Hz, 12 ms, 43 s, ready -> seated -> ready',flush=True)
        c.simulate(args.device,c.SDK,'preview',jobs=[job],fixture=load_fixture_spec(),return_stand=False)
        return
    if args.stage=='fim':
        information(args,base)
        return
    if args.stage=='revised':
        c.simulate(args.device,c.SDK,None,jobs=list(revised(base)),folder=OUT/'revised',
                   fixture=load_fixture_spec(),return_stand=False)
        return
    c.check(args.stage=='verify','Unknown stage')
    c.simulate(args.device,c.SDK,None,jobs=list(verify(base)),folder=OUT/'verify',
               fixture=load_fixture_spec(),return_stand=True)


def reactions(asset,history):
    """Required rigid-body support wrench at pelvis, no fixture flexibility or contacts."""
    import pinocchio as pin
    from scipy.signal import savgol_filter
    model = pin.buildModelFromUrdf(str(asset),pin.JointModelFreeFlyer())
    data = model.createData()
    q = pin.neutral(model)
    v,a = np.zeros((2,model.nv))
    accel = savgol_filter(history[:,1].astype(float),11,3,deriv=1,delta=c.DT,axis=0)
    w = []
    for i in range(0,len(history),5):
        q[7:] = history[i,0]
        v[6:] = history[i,1]
        a[6:] = accel[i]
        w.append(pin.rnea(model,data,q,v,a)[:6].copy())
    w = np.stack(w)
    dynamic = w[100:2100]-w[100:2100].mean(axis=0)
    rms = np.sqrt((dynamic**2).mean(axis=0))
    return dict(static_pitch_Nm=w[10:90,4].mean(),fore_N=rms[0],side_N=rms[1],up_N=rms[2],
                roll_Nm=rms[3],pitch_Nm=rms[4],yaw_Nm=rms[5],
                total_dyn_Nm=np.linalg.norm(rms[3:]),peak_pitch_Nm=abs(w[:,4]).max())


def load(b,k,lag,folder):
    with np.load(OUT/folder/f'{b.pair}_{"ABC"[k]}_{lag}.npz') as z:
        d = dict(z)
    np.testing.assert_array_equal(d['cmd'][:b.refs.shape[1]],b.refs[k])
    np.testing.assert_array_equal(d['pd'],b.gains[k])
    np.testing.assert_array_equal(d['params'][:88],b.p.numpy()[:88])
    c.check(d['params'][-1]*2==lag,'Wrong lag')
    return d


def motion(b,k,lag,folder):
    d = load(b,k,lag,folder)
    path = d['history']
    q = path[:,0]
    enc = q-d['params'][66:88]
    v = path[:,1]
    start = b.stop+1000
    sl = slice(start,start+11000)
    post = slice(start+1,start+11001)
    error = d['cmd'][sl]-enc[post]
    dyn = error[:,PITCH]-error[:500,PITCH].mean(0)
    pd = d['pd']
    eff = b.rec['effort_limit'].numpy()
    req = (d['cmd'][sl]-enc[sl])*pd[0]-v[sl]*pd[1]
    x = d['tau'][sl]
    return dict(name=b.pair,case='ABC'[k],ms=lag,pitch=b.pose[0],spread=b.pose[1],knee=b.pose[2],
                kp=pd[0,0],kd=pd[1,0],scale=b.scale,anti=b.anti,
                hip_sag_deg=np.degrees(abs(error[:500,PITCH].mean(0))).mean(),
                hip_dyn_deg=np.degrees(np.sqrt((dyn[500:-500]**2).mean())),
                hip_peak_deg=np.degrees(abs(dyn).max()),hip_mean_Nm=abs(x[:500,PITCH].mean(0)).mean(),
                hip_Nm=abs(x[:,PITCH]).max(),knee_Nm=abs(x[:,KNEE]).max(),
                knee_rms=np.sqrt((error[:,KNEE]**2).mean()),knee_peak=abs(error[:,KNEE]).max(),
                held_peak=abs(np.delete(error,KNEE,axis=1)).max(),knee_min=q[post][:,KNEE].min(),
                knee_max=q[post][:,KNEE].max(),vmax=abs(v[post]).max(),
                pd_fraction=(abs(req)/eff).max(),yaw_speed=abs(v[post][:,[2,8]]).max(),
                peak_hip_speed=abs(v[post][:,PITCH]).max())


def write(file,rows):
    with (OUT/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def report():
    base=c.inputs('knee_pitch',c.SDK)
    write('search.csv',[motion(*t,'search') for t in search(base)])


def phases():
    return {'entry':(0,5000),'settle':(5000,6000),'sweep':(6000,17000),
            'center':(17000,17250),'back':(17250,21000),'ready':(21000,21500),
            'stand':(21500,24000)}


def audit(b,k,lag,shape,folder):
    from s800_clearance import with_midpoints
    d=load(b,k,lag,folder)
    pd=d['pd']
    q=d['history'][:,0]
    v=d['history'][:,1]
    enc=q-d['params'][66:88]
    cmd=d['cmd']
    if len(cmd)>21500:
        np.testing.assert_allclose(cmd[21500],enc[21500],atol=1e-6)
    error=abs(cmd-enc[1:])
    held=np.setdiff1d(np.arange(22),KNEE)
    eff=b.rec['effort_limit'].numpy()
    pred=(cmd-enc[:-1])*pd[0]-v[:-1]*pd[1]
    pred[21500:]=(cmd[21500:]-enc[21500:-1])*b.kp+(d['target_v'][21500:]-v[21500:-1])*b.kd
    bounds=np.array([shape.limits[n] for n in b.names])
    wp=np.zeros(len(cmd))
    for t in (1250,2500,3750,5000,18500,19750,21000):
        wp[t-1]=error[t-1].max()
    check=[]
    for name,(a,e) in phases().items():
        if a>=len(cmd):
            continue
        pos=q[a:e+1]
        geo=shape.check(with_midpoints(pos) if lag==12 else pos[::5])
        vel=abs(v[a:e+1])
        ratio=(abs(pred[a:e])/eff).max()
        torque=abs(d['tau'][a:e])
        contact=d['force'][a:e]
        x=error[a:e]
        gap=np.minimum(enc[a:e+1]-bounds[:,0],bounds[:,1]-enc[a:e+1]).min()
        events={'speed':vel.max()>12,'pd':ratio>1,'waypoint':wp[a:e].max()>.15,
                'effort':(torque/eff).max()>1,'tracking':x.max()>.75,
                'angle':gap<0,'legs':not geo['passed'],'contact':contact.max()>1.,
                'stand':name=='stand' and abs(enc[a]).max()>1.2}
        check.append(dict(name=b.pair,case='ABC'[k],ms=lag,phase=name,
                          knee_rms=np.sqrt(np.mean(x[:,KNEE]**2)),knee_error=x[:,KNEE].max(),
                          held_error=x[:,held].max(),speed=vel.max(),axis=b.names[vel.max(0).argmax()],
                          hip_torque=torque[:,PITCH].max(),pd_frac=ratio,waypoint=wp[a:e].max(),
                          leg_mm=1000*geo['min_gap_lower_bound_m'],ground_mm=1000*geo['min_ground_gap_m'],
                          contact_N=contact.max(),contact_frames=int((contact>1.).sum()),
                          issues=' '.join(label for label,bad in events.items() if bad)))
    return check


def summarize(final=False):
    folder="revised" if final else "verify"
    from s800_clearance import LegClearance
    base=c.inputs('knee_pitch',c.SDK)
    asset=c.fim.ROOT/'assets_robot/t800pro/urdf'/base.rec['asset']
    shape=LegClearance(asset,base.names,base_height=load_fixture_spec()['base_height_m'])
    summary,blocks=[],[]
    for b,k,lag in (revised(base) if final else verify(base)):
        d=load(b,k,lag,folder)
        m=motion(b,k,lag,folder)
        if lag==12:
            m.update(reactions(asset,d['history'][6000:17000]))
        blocks.extend(audit(b,k,lag,shape,folder))
        summary.append(m)
        print(b.pair,k,lag,[(r['phase'],r['issues']) for r in blocks[-6 if final else -7:] if r['issues']],flush=True)
    prefix='revised/' if final else ''
    write(prefix+'phases.csv',blocks)
    write(prefix+'performance.csv',sorted(summary,key=lambda r: r['ms']!=12))


def geometry(final=False):
    """Check leg-to-stand clearance, including geometry missing from PhysX contacts."""
    folder="revised" if final else "verify"
    import pinocchio as pin
    import hppfcl as f
    b=c.inputs('knee_pitch',c.SDK)
    asset=c.fim.ROOT/'assets_robot/t800pro/urdf'/b.rec['asset']
    m=pin.buildModelFromUrdf(str(asset))
    c.check(list(m.names)[1:]==b.names,'Wrong geometry order')
    data=m.createData()
    boxes=[(i['name'],f.Box(*i['size']),f.Transform3f(np.eye(3),np.array(i['center'])))
           for i in load_fixture_spec()['parts']]
    request=f.DistanceRequest()
    rows=[]
    for mode in ('COLLISION','VISUAL'):
        ge=pin.buildGeomFromUrdf(m,str(asset),getattr(pin.GeometryType,mode),package_dirs=[str(asset.parent)])
        gd=pin.GeometryData(ge)
        legs=[i for i,o in enumerate(ge.geometryObjects)
              if o.name.startswith(('LINK_HIP_','LINK_KNEE_','LINK_ANKLE_','LINK_FOOT_'))]
        for case in (('preferred0','preferred1','reduced0','reduced1') if final else ('damped','small','standing','allfit')):
            q=np.load(OUT/folder/f'{case}_C_12.npz')['history'][:,0]
            for phase,(a,e) in phases().items():
                if e>=len(q):
                    continue
                if case=='standing' and phase not in ('entry','stand'):
                    continue
                hits=0
                best=low=(float('inf'),'','',-1)
                for t in range(a,e+1,25):
                    pin.updateGeometryPlacements(m,data,ge,gd,q[t].astype(float))
                    hit=False
                    for i in legs:
                        o=ge.geometryObjects[i]
                        p=gd.oMg[i]
                        tf=f.Transform3f(p.rotation,p.translation)
                        for name,box,bt in boxes:
                            gap=f.distance(o.geometry,tf,box,bt,request,f.DistanceResult())
                            row=(gap,o.name,name,t)
                            best=min(best,row)
                            if not o.name.startswith('LINK_HIP_'):
                                low=min(low,row)
                            hit |= gap<=0
                    hits+=hit
                rows.append(dict(case=case,mode=mode,phase=phase,hits=hits,
                                 gap_mm=best[0]*1000,link=best[1],part=best[2],time=best[3]*c.DT,
                                 lower_mm=low[0]*1000,lower_link=low[1],lower_part=low[2]))
                print(case,mode,phase,hits,round(best[0]*1000,2),round(low[0]*1000,2),flush=True)
    write(('revised/' if final else '')+'geometry.csv',rows)


def export_review():
    """Export the two same-phase reference traces. Not executable SDK plans."""
    import json
    base=c.inputs('knee_pitch',c.SDK)
    for b,k,lag in revised(base):
        if b.pair not in ('preferred0','reduced0') or k!=2 or lag!=12:
            continue
        d=load(b,k,lag,'revised')
        label='full' if b.scale==1 else 'reduced'
        folder=OUT/'revised'
        np.savetxt(folder/f'{label}_simulation_only.csv',
                   np.column_stack((np.arange(21500)*c.DT,d['cmd'])),fmt='%.10g',
                   header=','.join(['time_s',*b.names]),comments='',delimiter=',')
        config=dict(offline_only=True,allow_hardware=False,delay_ms=lag,
                    sample_dt=c.DT,phase='same',source='joint design C, suspended study 9',
                    input_scale=b.scale,joint_names=b.names,center=b.center.tolist(),
                    kp=b.gains[k,0].tolist(),kd=b.gains[k,1].tolist(),
                    start=b.q.tolist(),waypoints=b.waypoints.tolist(),
                    ticks={name:[a,e] for name,(a,e) in phases().items() if name!='stand'})
        (folder/f'{label}_simulation_only.json').write_text(json.dumps(config,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('preview','search','report','verify','summary','geometry','revised','check','gaps','fim','export'))
    parser.add_argument('--reduced',action='store_true',help='Preview the 80%% amplitude variant')
    options=parser.parse_known_args()[0]
    if options.reduced and options.stage!='preview':
        parser.error('--reduced is only available for preview')
    if parser.parse_known_args()[0].stage=='export':
        export_review()
        return
    if parser.parse_known_args()[0].stage=='check':
        summarize(True)
        return
    if parser.parse_known_args()[0].stage=='gaps':
        geometry(True)
        return
    if parser.parse_known_args()[0].stage=='geometry':
        geometry()
        return
    if parser.parse_known_args()[0].stage=='summary':
        summarize()
        return
    if parser.parse_known_args()[0].stage=='report':
        report()
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    app = AppLauncher(args)
    try:
        base = c.inputs('knee_pitch',c.SDK)
        if args.stage=='search':
            c.simulate(args.device,c.SDK,None,jobs=list(search(base)),folder=OUT/'search',return_stand=False)
        else:
            run(args,base)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


if __name__=='__main__':
    main()
