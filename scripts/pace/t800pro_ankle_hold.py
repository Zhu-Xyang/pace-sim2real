"""Offline ankle hold-gain screen. No training, hardware IO or gain changes on the robot."""
import argparse
import csv
import json
from types import SimpleNamespace

import numpy as np
import yaml

import t800pro_coupled as model
import t800pro_cycle as cycle

ROOT = model.ROOT
BASE = cycle.SDK / 'tools/sys_id/t800pro_500hz/plans'
OUT = ROOT / 'docs/experiments/t800pro_ankle_hold'
LOG = ROOT / 'logs/pace/t800pro_ankle_hold'
LAGS = (0,4,8,10,12,16)
ACTIVE = slice(4000,14000)
# Keys are the excited pair. Only the OTHER pair changes on both sides.
GRID = {
    'ankle_pitch': [(17.16,.5),(17.16,1.),(30.,1.),(45.,1.5),(60.,2.),(80.,2.),(100.,2.)],
    'ankle_roll': [(90.,5.0268),(90.,6.),(120.,5.8),(150.,6.5),(180.,7.),(210.,7.5),(240.,8.),
                   (90.,2.5),(100.,2.5),(100.,3.),(105.,3.),(110.,2.8),(120.,3.),(150.,4.)],
}
SOURCES = {
    'ankle_pitch':'ankle_pitch_hanging_9o5sdz3_/chirp_1797850813436622310_218677',
    'ankle_roll':'ankle_roll_hanging_73z7373x/chirp_1797850560104176937_210552',
}


def load(pair):
    src = ROOT/'logs/t800pro_real'/SOURCES[pair]
    names,keys,rows = model.axes()
    meta = json.loads((BASE/pair/'experiment.json').read_text())
    cycle.check(meta['joint_names']==names and meta['sample_dt']==.002, 'Joint order or clock mismatch')
    assert (src/'trajectory.csv').read_bytes()==(BASE/pair/'trajectory.csv').read_bytes()
    assert yaml.safe_load((src/'status.yaml').read_text())['result']=='complete'
    with (src/'raw.csv').open() as f:
        header = next(csv.reader(f))
        cols = [header.index(k+'/'+n) for k in ('q','qd','q_des','kp','kd') for n in names]
        data = np.loadtxt(f,delimiter=',',usecols=[header.index(k) for k in ('tick','phase')]+cols)
    assert data.shape==(14500,112) and np.isfinite(data).all()
    np.testing.assert_array_equal(data[:,0],np.arange(14500))
    np.testing.assert_array_equal(data[:,1],np.repeat([0,1,2],[2500,1000,11000]))
    q,v,cmd,kp,kd = data[:,2:].reshape(-1,5,22).transpose(1,0,2)
    pd = np.array([meta['kp'],meta['kd']])
    assert np.all(kp==pd[0]) and np.all(kd==pd[1])
    ix = [names.index(n) for n in meta['excited']]
    hold = [5,11] if pair=='ankle_pitch' else [4,10]
    assert set(ix+hold)=={4,5,10,11}
    np.testing.assert_allclose(pd[:,hold].T,[GRID[pair][0]]*2,rtol=1e-6)
    np.testing.assert_array_equal(cmd[3500:],np.loadtxt(src/'trajectory.csv',delimiter=',',skiprows=1)[:,1:])
    assert not np.ptp(cmd[3500:,hold],axis=0).any()
    return SimpleNamespace(group=pair,held=False,names=names,keys=keys,rows=rows,pd=pd,
                           cycle=cmd.astype('f'),q=q,v=v,ix=ix,hold=hold,meta=meta)


def cases():
    for pair,settings in GRID.items():
        b = load(pair)
        for source in ('synthetic','pre'):
            for i,g in enumerate(settings):
                j = model.job(b,source)
                j.pair = f'{pair}_{source}_{i}'
                j.q,j.v = b.q[0].astype('f'),b.v[0].astype('f')
                j.gains = j.gains.copy()
                if i:
                    j.gains[0][:,b.hold] = np.array(g)[:,None]
                for lag in LAGS:
                    yield b,j,lag,source,i


def ptp_deg(x):
    return np.rad2deg(np.ptp(x[ACTIVE],axis=0))


def radius(mass, damping, kp, kd, delay):
    """Spectral radius of the same semi-implicit 2 ms update used below."""
    dt = .002
    states = np.eye(2+delay)
    x,v = states[:2]
    command = -kp*x-kd*v
    torque = command if delay==0 else states[2]
    v1 = v+dt*(torque-damping*v)/mass
    rows = [x+dt*v1,v1]
    if delay:
        rows.extend(states[3:])
        rows.append(command)
    return float(max(abs(np.linalg.eigvals(rows))))


def sensitivity():
    """Paired counterfactual, holding unknown disturbance fixed.

    Integrate the change in position and velocity about each measured trace.
    The unknown input cancels by subtraction, provided it does not change
    with gains. This is a local scalar proxy, not a parallel mechanism.
    """
    import pinocchio as pin
    robot = pin.buildModelFromUrdf(str(model.URDF))
    output = {}
    for pair,settings in GRID.items():
        b = load(pair)
        assert list(robot.names)[1:]==b.names
        inertia = np.diag(pin.crba(robot,robot.createData(),np.array(b.meta['center_rad'])))[b.hold]
        gains = np.asarray(settings)
        gains[0] = b.pd[:,b.hold[0]]
        kp,kd = gains.T[:,:,None,None]
        load_index = np.arange(len(LAGS))
        lags = np.array(LAGS)//2
        dt = .002
        err = b.cycle[:,b.hold]-b.q[:,b.hold]
        vel = b.v[:,b.hold]
        for source in ('synthetic','pre'):
            params = model.job(b,source).p.numpy()
            mass = inertia + params[:22][b.hold]
            damping = params[22:44][b.hold]
            size = (len(settings),len(LAGS),2)
            poles = np.array([[[radius(m,d,kp0,kd0,lag) for m,d in zip(mass,damping)]
                               for lag in lags] for kp0,kd0 in gains])
            # Do not extrapolate unstable cases. Report their poles separately.
            valid = poles < 1
            dx,dv = np.zeros((2,*size))
            delta = np.empty((len(err),*size))
            buf = np.zeros((1+max(lags),*size))
            for t in range(len(err)):
                delta[t] = dx
                buf[t%len(buf)] = ((kp-kp[0])*err[t]-(kd-kd[0])*vel[t]-kp*dx-kd*dv)
                delayed = buf[(t-lags)%len(buf),:,load_index,:].transpose(1,0,2)
                dv += dt*(delayed-damping*dv)/mass
                dv[~valid] = 0
                dx += dt*dv
            response = ptp_deg(b.q[:,None,None,b.hold]+delta)
            np.testing.assert_allclose(response[0],np.tile(ptp_deg(b.q[:,b.hold]),(len(LAGS),1)))
            for i in range(len(settings)):
                for k,lag in enumerate(LAGS):
                    output[pair,source,i,lag] = (np.where(valid[i,k],response[i,k],np.nan),poles[i,k])
    return output


def analyze():
    from xml.etree import ElementTree as ET
    limits = {j.get('name'):j.find('limit') for j in ET.parse(model.URDF).findall('joint')}
    rows,summary = [],[]
    est = sensitivity()
    for b,j,lag,source,i in cases():
        with np.load(LOG/f'{j.pair}_A_{lag}.npz') as trace:
            cmd,h,pd,params,tau = [trace[key] for key in ('cmd','history','pd','params','tau')]
        np.testing.assert_array_equal(cmd,b.cycle)
        np.testing.assert_array_equal(pd,j.gains[0].astype('f'))
        np.testing.assert_array_equal(params,np.r_[j.p.numpy()[:-1],lag//2])
        assert np.isfinite(h).all() and np.isfinite(tau).all()
        ix = np.setdiff1d(np.arange(22),b.hold)
        np.testing.assert_array_equal(pd[:,ix],b.pd[:,ix].astype('f'))
        q = h[:,0]-params[66:88]
        np.testing.assert_allclose(q[0],b.q[0],atol=1e-6)
        v = h[:,1]
        error = cmd-q[:-1]
        following = cmd-q[1:]
        eff = np.array(b.meta['effort_limit'])
        predicted = abs(pd[0]*error-pd[1]*v[:-1])
        bounds = np.array([[float(limits[n].get(k)) for n in b.names] for k in ('lower','upper')])
        margin = np.minimum(h[:,0]-bounds[0],bounds[1]-h[:,0]).min()
        span = ptp_deg(q[:,b.hold])
        real = ptp_deg(b.q[:,b.hold])
        proxy,poles = est[b.group,source,i,lag]
        sweep = np.rad2deg(np.sqrt(np.mean(error[ACTIVE,b.ix]**2)))
        # Static replay on the old feedback: a load diagnostic only.
        old_tau = abs((cmd-b.q)*pd[0]-b.v*pd[1])
        guard = (np.max(predicted/eff)<=1 and abs(v).max()<=b.meta['measured_velocity_limit']
                 and abs(following).max()<=b.meta['tracking_error_limit'] and margin>0)
        rows.append(dict(pair=b.group,case=i,model=source,delay_ms=lag,
            hold_kp=float(pd[0,b.hold[0]]),hold_kd=float(pd[1,b.hold[0]]),
            real_L_deg=real[0],real_R_deg=real[1],sim_L_deg=span[0],sim_R_deg=span[1],
            proxy_L_deg=proxy[0],proxy_R_deg=proxy[1],pole_radius=max(poles),
            proxy_stable=int(max(poles)<1), sweep_rms_deg=sweep,
            entry_peak_error_rad=abs(following[:3500]).max(),
            entry_peak_speed_rad_s=abs(v[:3500]).max(),entry_peak_pd_Nm=predicted[:3500].max(),
            hold_pd_Nm=predicted[:,b.hold].max(),old_feedback_hold_pd_Nm=old_tau[:,b.hold].max(),
            peak_pd_pct=100*np.max(predicted/eff),peak_speed_rad_s=abs(v).max(),
            peak_error_rad=abs(following).max(),min_margin_rad=margin,screen=int(guard)))
    for pair,settings in GRID.items():
        for i,(kp,kd) in enumerate(settings):
            subset = [r for r in rows if r['pair']==pair and r['case']==i]
            def col(k):
                return np.array([r[k] for r in subset])
            item = dict(pair=pair,case=i,hold_kp=kp,hold_kd=kd,passed=sum(col('screen')),count=len(subset))
            core = col('delay_ms')<=12
            item['screen_0_12'] = sum(col('screen')[core])
            item['proxy_stable_0_12'] = sum(col('proxy_stable')[core])
            item['proxy_worst_radius_0_12'] = max(col('pole_radius')[core])
            for key in ('sim_L_deg','sim_R_deg','proxy_L_deg','proxy_R_deg','sweep_rms_deg'):
                item['median_0_12_'+key] = np.nanmedian(col(key)[core])
                item['max_0_12_'+key] = np.nanmax(col(key)[core])
            item['stable_cases'] = sum(col('proxy_stable'))
            item['worst_pole'] = max(col('pole_radius'))
            for key in ('sim_L_deg','sim_R_deg','proxy_L_deg','proxy_R_deg','sweep_rms_deg'):
                item['median_'+key] = np.nanmedian(col(key))
                item['max_'+key] = np.nanmax(col(key))
            for key in ('entry_peak_error_rad','entry_peak_speed_rad_s','entry_peak_pd_Nm','hold_pd_Nm',
                        'old_feedback_hold_pd_Nm','peak_pd_pct','peak_speed_rad_s','peak_error_rad'):
                item['max_'+key] = np.nanmax(col(key))
            item['min_margin_rad'] = min(col('min_margin_rad'))
            summary.append(item)
    OUT.mkdir(exist_ok=True,parents=True)
    for row in rows:
        for k in ('proxy_L_deg','proxy_R_deg'):
            if not np.isfinite(row[k]):
                row[k] = ''
    model.write_rows(OUT/'cases.csv',rows)
    model.write_rows(OUT/'summary.csv',summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['synthetic','pre'],help='Run one model per GPU batch')
    parser.add_argument('--analyze',action='store_true')
    if parser.parse_known_args()[0].analyze:
        parser.parse_args()
        analyze()
        return
    if not parser.parse_known_args()[0].model:
        parser.error('Select one --model for simulation')
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    app = AppLauncher(args)
    try:
        jobs = [(j,0,lag) for _,j,lag,source,_ in cases() if source==args.model]
        cycle.simulate(args.device,cycle.SDK,'ankle_hold',jobs=jobs,folder=LOG,return_stand=False)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


if __name__=='__main__':
    main()
