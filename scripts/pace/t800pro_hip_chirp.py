"""PACE-only 3 Hz hip Chirp, from the recorded sweep pose. No hardware export.

--headless compares recorded A, tapered B and constant-amplitude C in Isaac Lab.
--analyze checks the saved traces on CPU. --preview hip_pitch or hip_yaw
plays one new trajectory in the GUI. No training or trajectory optimization.
"""
import argparse
import hashlib
import tempfile
from types import SimpleNamespace

import numpy as np

import t800pro_cycle as cycle
import t800pro_fim as fim
from s800_fixture import load_fixture_spec
from t800pro_fim import check

DT = .002
N = 11000
OUT = fim.REPORT/'hip_chirp_3hz'
# Smooth inverse-frequency roll-off, matched to the original peak target speeds.
ROLLOFF_HZ = {'hip_pitch': 1.55, 'hip_yaw': 1.78}
CASES = ('original','tapered','constant')


def chirp(pair, center, amplitude, *, tapered=True):
    """17 s linear frequency ramp + 3 s at 3 Hz, including a 2 s fade."""
    t = np.arange(N)*DT
    u = np.clip(t-1., 0., 20.)
    f = .1 + (2.9/17)*np.minimum(u,17.)
    cycles = .1*u + (.5*2.9/17)*(u**2-np.maximum(u-17.,0.)**2)
    envelope = (1.+(f/ROLLOFF_HZ[pair])**8)**(-1./8.) if tapered else np.ones_like(f)
    edge = np.clip(np.minimum(u, 20.-DT-u)/2,0.,1.)
    envelope *= .5-.5*np.cos(np.pi*edge)
    wave = envelope*np.sin(2*np.pi*cycles)
    cmd = (center[None,:]+wave[:,None]*amplitude[None,:]).astype('f')
    return cmd, np.where((t>=1)&(t<21),f,0.), envelope


def record(pair):
    load = fim.maintenance_anchor if pair=='hip_pitch' else fim.baseline_anchor
    configs, points, _ = load(pair)
    d, p = next(iter(configs.values())), next(iter(points.values()))
    rec, ix = d['experiment'], d['fit']['fitted_joints']
    asset = fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset']
    check(hashlib.sha256(asset.read_bytes()).hexdigest()==rec['urdf_sha256'], 'Wrong URDF')
    center, amp = (rec[k].numpy() for k in ('center_rad','signed_amplitude_rad'))
    a = d['des_dof_pos'].numpy()
    check(a.shape==(N,22) and list(np.flatnonzero(amp))==ix and
          np.array_equal(center,a[0]) and rec['sample_dt']==DT and
          rec['hand_configuration']=='no_hands', 'Unexpected reference')
    b, freq, envelope = chirp(pair, center, amp)
    c, _, flat = chirp(pair, center, amp, tapered=False)
    other = [i for i in range(22) if i not in ix]
    for ref in (b,c):
        check(np.array_equal(a[:,other],ref[:,other]) and np.array_equal(a[:500],ref[:500])
              and np.array_equal(a[-500:],ref[-500:]), 'Changed rest/hold')
    pd = np.stack([rec['kp'].numpy(),rec['kd'].numpy()])
    return SimpleNamespace(pair=pair,d=d,p=p,names=d['joint_order'],rec=rec,ix=ix,asset=asset,
                           refs=np.stack([a,b,c]),gains=np.stack([pd]*3),kp=pd[0],kd=pd[1],
                           q=d['dof_pos'][0].numpy(),v=np.zeros(22),freq=freq,envelopes=(None,envelope,flat),
                           lag=round(p[-1].item())*2)


def cases(r):
    """One fixed finite-difference stencil and the neighbouring discrete delays."""
    keys, values, cols = fim.design({'base':r.d},{'base':r.p})
    for key,v in zip(keys,values):
        if key in ('base','base/repeat') or '/lag/' in key or '/1.0/' in key:
            yield key, v, cols


def simulate(device, preview, variant):
    fixture = load_fixture_spec()
    if preview:
        r = record(preview)
        k = CASES.index(variant or 'tapered')
        cycle.simulate(device,None,'preview',jobs=[(r,k,r.lag)],fixture=fixture,return_stand=False)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    jobs, groups = [], []
    for pair in ROLLOFF_HZ:
        r = record(pair)
        bank = list(cases(r))
        for k in range(len(CASES)):
            if variant and CASES[k]!=variant:
                continue
            probes = []
            for name,p,cols in bank:
                item = SimpleNamespace(**vars(r))
                item.pair, item.p = f'probe{len(jobs)}', p
                lag = round(float(p[-1]))*2
                jobs.append((item,k,lag))
                probes.append((name,p,cols,f'{item.pair}_{"ABC"[k]}_{lag}.npz'))
            groups.append((r,k,probes))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        from pathlib import Path
        folder = Path(tmp)
        cycle.simulate(device,None,'chirp',jobs=jobs,folder=folder,fixture=fixture,return_stand=False)
        for r,k,probes in groups:
            traces,params,keys,contacts = [],[],[],[]
            for name,p,cols,path in probes:
                with np.load(folder/path) as z:
                    check(np.array_equal(z['cmd'],r.refs[k]) and np.array_equal(z['pd'],r.gains[k]),
                          'Command or gain mismatch')
                    if name=='base':
                        nominal = {a:z[a] for a in ('history','cmd','tau','pd','force','params')}
                    traces.append(z['history'][:-1,0,:][:,r.ix]-p[66:88].numpy()[r.ix])
                    params.append(p[cols].numpy())
                    keys.append(name)
                    contacts.append(z['force'].max())
            np.savez_compressed(OUT/f'{r.pair}_{"ABC"[k]}.npz',**nominal,keys=keys,encoder=traces,
                                selected=params,peaks=contacts,names=r.names)
            print('SAVED',r.pair,k,len(keys),flush=True)


def geometry_check(args):
    from t800pro_preview import stand_geometry
    return stand_geometry(*args,measure_all=True)


def analyze():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from s800_clearance import LegClearance, with_midpoints
    from s800_fixture import fixture_joint_limit_violation
    from t800pro_preview import write_table
    fixture = load_fixture_spec()
    rows, info, tasks, delays = [], [], [], []
    for pair in ROLLOFF_HZ:
        r = record(pair)
        idx = r.ix
        held = np.setdiff1d(np.arange(22),idx)
        checker = LegClearance(r.asset,r.names,base_height=fixture['base_height_m'])
        manifest = r.d['capture_manifest']
        effort = np.array(manifest['effort_limit'])
        reference = []
        for k,case in enumerate('ABC'):
            label = pair+'_'+case
            with np.load(OUT/(label+'.npz')) as z:
                cmd,pd,pos,vel,tau = z['cmd'],z['pd'],z['history'][:,0],z['history'][:,1],z['tau']
                np.testing.assert_array_equal(cmd,r.refs[k])
                np.testing.assert_array_equal(pd,r.gains[k])
                p = r.p.numpy().copy()
                p[-1] = r.lag//2
                np.testing.assert_array_equal(z['params'],p)
                keys = list(z['keys'])
                bank = list(cases(r))
                check(keys==[name for name,_,_ in bank], 'Stale perturbation layout')
                np.testing.assert_array_equal(z['selected'],np.stack([v[cols].numpy() for _,v,cols in bank]))
                q = dict(zip(keys,np.degrees(z['encoder'].astype(float))))
                params = dict(zip(keys,z['selected'].astype(float)))
                contact = float(z['peaks'].max())
                check(np.isfinite(contact), 'Invalid contact sensor')
            enc = pos-p[66:88]
            np.testing.assert_allclose(enc[0],r.q,atol=1e-6)
            targets = cmd+p[66:88]
            tasks.append((r.asset,r.names,fixture,[(label+'_target',0,targets),(label+'_sim',0,pos)]))
            plan = checker.check(with_midpoints(targets))
            actual = checker.check(with_midpoints(pos))
            check_range = all(fixture_joint_limit_violation(arr,r.names)['passed'] for arr in (targets,pos))
            err = enc[1:]-cmd
            active = slice(500,10500)
            limit = np.full_like(cmd,manifest['tracking_error_limit'])
            limit[active,idx] = manifest['sweep_tracking_error_limit']
            request = pd[0]*(cmd-enc[:-1])-pd[1]*vel[:-1]
            peak = lambda x: float(np.max(np.abs(x)))
            vref = np.diff(cmd.astype(float),axis=0)/DT
            peak_speed = peak(vel)
            effort_ratio = peak(request/effort)
            rep = fim.rms(q['base']-q['base/repeat'])
            orig = fim.rms(q['base']-np.degrees(r.d['dof_pos'][:,idx].double().numpy()))
            passed = (contact<=1. and check_range and plan['passed'] and actual['passed']
                      and peak_speed<manifest['measured_velocity_limit'] and effort_ratio<1.
                      and peak(tau/effort)<1. and (np.abs(err)<=limit).all())
            rows.append(dict(run=label,lag_ms=r.lag,reference_peak_rad_s=peak(vref),
                reference_peak_rad_s2=peak(np.diff(vref,axis=0))/DT,
                active_rmse_deg=np.degrees(fim.rms(err[active,idx].astype(float))),
                peak_rad=peak(err[:,idx]),held_peak_rad=peak(err[:,held]),
                speed_rad_s=peak(vel[:,idx]),all_speed_rad_s=peak_speed,
                applied_Nm=peak(tau[:,idx]),pd_fraction=effort_ratio,contact_max_N=contact,
                gap_mm=1000*actual['min_gap_lower_bound_m'],ground_mm=1000*actual['min_ground_gap_m'],
                joint_margin_rad=actual['min_joint_limit_gap_rad'],check_direction=check_range,
                sim_screen=bool(passed),repeat_deg=rep,original_fit_deg=orig if not k else '',
                plateau_encoder_pp_deg=np.ptp(q['base'][9000:9500],axis=0).mean() if k else ''))
            print(rows[-1],flush=True)
            if not k:
                anchor = fim.maintenance_anchor if pair=='hip_pitch' else fim.baseline_anchor
                expected = next(iter(anchor(pair)[2].values()))
                check(abs(orig-expected)<.0001,'Mismatch with fitted replay')
            j,dirs = fim.sensitivity(q,params,'base',1.)
            for side in range(2):
                x = fim.side_jacobian(j,side)
                _,_,ci,cond,rank = fim.information(x)
                if not k:
                    reference.append(ci)
                for i,param in enumerate(fim.FIELDS):
                    info.append(dict(run=label,side='LR'[side],parameter=param,
                                     direction=dirs[2*i+side],rank=rank,condition=cond,
                                     independent_deg=np.sqrt(ci[i]),info_ratio=ci[i]/reference[side][i]))
            for extra,tag in [(-2,'base/lag/-1'),(0,'base'),(2,'base/lag/1')]:
                diff = q[tag][1:]-np.degrees(cmd[:-1,idx].astype(float))
                delays.append(dict(run=label,lag_ms=r.lag+extra,peak_deg=peak(diff),rms_deg=fim.rms(diff[active])))
            if k:
                np.savetxt(OUT/f'{pair}_3hz_{CASES[k]}.csv', np.column_stack([np.arange(N)*DT,r.freq,r.envelopes[k],cmd]),
                           delimiter=',',fmt='%.10g',header=','.join(['time_s','frequency_hz','envelope',*r.names]),comments='')
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('spawn')) as pool:
        geometry = [g for results in pool.map(geometry_check,tasks) for g in results]
    for row in rows:
        found = [g for g in geometry if g['path'].startswith(row['run']+'_')]
        check(len(found)==4,'Missing geometry checks')
        row['intersections'] = sum(g['intersections'] for g in found)
        row['sim_screen'] &= row['intersections']==0
        row['stand_mm_50hz'] = min(g['min_mm_50hz'] for g in found) if not row['intersections'] else ''
    for name,table in [('metrics',rows),('fim',info),('geometry',geometry),('delays',delays)]:
        write_table(name+'.csv',table,OUT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--analyze',action='store_true')
    group.add_argument('--preview',choices=ROLLOFF_HZ)
    parser.add_argument('--variant',choices=CASES,help='One variant to simulate. Analysis needs all three.')
    if parser.parse_known_args()[0].analyze:
        parser.parse_args()
        analyze()
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    args.kit_args=pace_kit_args(args.kit_args)
    app=AppLauncher(args)
    try:
        simulate(args.device,args.preview,args.variant)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


if __name__=='__main__':
    main()
