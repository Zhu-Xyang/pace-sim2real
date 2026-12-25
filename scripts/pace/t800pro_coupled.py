"""Offline T800 Pro coupled linear chirps. No robot IO or fitting.

Use export for a command-only review, simulate --group legs --headless for the delay
screen, preview --group arms|legs for a single animation, then analyze.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'assets_robot/t800pro'
URDF = ASSETS / 'urdf/serial_t800pro_pace_22dof_no_hands.urdf'
OUT = ROOT / 'docs/experiments/t800pro_coupled_chirp'
TRACES = ROOT / 'logs/pace/t800pro_coupled_chirp'
HZ = 500
ACTIVE = {'arms': slice(3000,13000), 'legs': slice(5750,15750)}
LEG_PHASES = {'approach': (0,4250), 'settle': (4250,5750), 'sweep': (5750,15750),
              'hold': (15750,16750), 'return': (16750,21000)}
LAGS = (0, 6, 10, 12)
# Left center [rad], amplitude [rad], final Hz, phase [deg], right wave sign.
# Right centers are mirrored on roll and yaw axes. Pitch excursions on the two legs
# oppose each other to reduce fore-aft reaction at the fixed base.
SPECS = {
    'arms': {
        'SHOULDER_PITCH': (0., .18, 3.2, 0, 1),
        'SHOULDER_ROLL': (.48, .13, 2.8, 72, -1),
        'SHOULDER_YAW': (0., .12, 3.6, 144, -1),
        'ELBOW_PITCH': (-.45, .26, 2.4, 216, 1),
        'ELBOW_YAW': (0., .09, 4., 288, -1),
    },
    'legs': {
        'HIP_PITCH': (-1.55, .08, 1.75, 0, -1),
        'HIP_ROLL': (.28, .055, 2.5, 60, -1),
        'HIP_YAW': (-.12, .085, 2., 120, -1),
        'KNEE_PITCH': (1.12, .18, 3., 180, -1),
        'ANKLE_PITCH': (0., .12, 3.5, 240, -1),
        'ANKLE_ROLL': (0., .06, 4., 300, -1),
    },
}


SEATED_PD = {'HIP_PITCH': (810.,25.), 'HIP_ROLL': (360.,18.75), 'HIP_YAW': (180.,8.)}


def axes():
    with (ROOT / 'docs/t800pro_maintenance/pre_axes.csv').open(encoding='utf-8-sig') as f:
        rows = {(r['joint'].upper(),r['side']): r for r in csv.DictReader(f)}
    names = sorted(j.get('name') for j in ET.parse(URDF).findall('joint') if j.get('type') != 'fixed')
    keys = [(n[4:-2], n[-1]) for n in names]
    if len(names) != 22 or set(keys) != set(rows) or set(rows) != {
            (k,s) for g in SPECS.values() for k in g for s in 'LR'}:
        raise ValueError('Expected the 22 T800 Pro body axes')
    return names, keys, [rows[k] for k in keys]


def plan(group, held=False):
    names, keys, rows = axes()
    pd = np.array([[float(r[k]) for r in rows] for k in ('kp', 'kd')], dtype='f')
    center, amp, end, phase = np.zeros((4,22))
    for i, (kind, side) in enumerate(keys):
        if kind not in SPECS[group]:
            if kind == 'SHOULDER_ROLL':
                center[i] = .55 if side == 'L' else -.55
            continue
        if kind in SEATED_PD:
            pd[:,i] = SEATED_PD[kind]
        c, a, hz, deg, sign = SPECS[group][kind]
        center[i] = -c if side == 'R' and ('ROLL' in kind or kind == 'HIP_YAW') else c
        amp[i] = a if side == 'L' else a * sign
        end[i] = hz
        phase[i] = (deg if not held else 90 - deg) % 360
        if hz > float(rows[i]['f1_hz']) + 1e-6 or a > abs(float(rows[i]['signed_amp_rad'])) + 1e-6:
            raise ValueError(f'Exceeds individual chirp settings on {names[i]}')
    t = np.arange(20*HZ)[:,None] / HZ
    w = .5 - .5*np.cos(np.pi*np.minimum(1., np.minimum(t,t[-1]-t)/2))
    theta = 2*np.pi*(.1*t + .5*(end-.1)*t*t/20) + np.deg2rad(phase)
    commands = np.tile(center,(22*HZ,1))
    commands[HZ:-HZ] += amp*w*np.sin(theta)
    if group == 'legs':
        # Reuse the reviewed seated Knee approach. The zero-to-ready transfer
        # is deliberately excluded because of the stand model discrepancy.
        from t800pro_cycle import entry_path
        from t800pro_knee_stand import posture
        ready = posture(.51,.34,.05)
        waypoints = np.stack((posture(.94,.32,.40),posture(1.32,.28,.90),center))
        entry = entry_path(ready,waypoints,3750)
        rest = np.tile(ready,(HZ,1))
        cycle = np.vstack((rest,entry,np.tile(center,(2*HZ,1)),commands,
                           np.tile(center,(HZ,1)),entry[::-1],rest)).astype('f')
    else:
        u = np.arange(4*HZ)[:,None]/(4*HZ-1)
        entry = center * (u**3 * (10 - 15*u + 6*u**2))
        rest = np.tile(center,(HZ,1))
        cycle = np.vstack((entry,rest,commands,rest,entry[::-1],np.zeros((HZ,22)))).astype('f')
    selected = np.flatnonzero(amp)
    left = [i for i in selected if keys[i][1] == 'L']
    if len(selected) != 2*len(SPECS[group]) or cycle.shape != ((21000 if group == 'legs' else 16500),22):
        raise ValueError('Incomplete plan')
    return SimpleNamespace(group=group,held=held,names=names,keys=keys,rows=rows,pd=pd,
                           center=center,amp=amp,end=end,phase=phase,commands=commands,
                           cycle=cycle,selected=selected,left=left,active=ACTIVE[group])


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def checks(b):
    joints = {j.get('name'): j.find('limit') for j in ET.parse(URDF).findall('joint')}
    bounds = np.array([[float(joints[n].get(k)) for n in b.names] for k in ('lower','upper','velocity')])
    velocity = np.max(np.abs(np.diff(b.cycle,axis=0)),axis=0)*HZ
    if not (np.all(b.cycle > bounds[0]) and np.all(b.cycle < bounds[1]) and np.all(velocity < bounds[2])):
        raise ValueError('Command outside URDF limits')
    recording = b.cycle[b.active.start-HZ:b.active.stop+HZ]
    if not np.array_equal(b.cycle[0],b.cycle[-1]) or not np.allclose(recording,b.commands,atol=1e-7):
        raise ValueError('Transition error')
    corr = np.corrcoef(b.cycle[b.active,b.left].T)
    return velocity, np.max(abs(corr - np.eye(len(corr))))


def chart(b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes_ = plt.subplots(len(b.left),1,sharex=True,figsize=(12,1.6*len(b.left)+.9))
    fig.subplots_adjust(left=.15,right=.975,bottom=.09,top=.90,hspace=.23)
    label = 'Upper body' if b.group=='arms' else 'Lower body'
    fig.suptitle(f'{label}   /   {len(b.selected)} axes     •     500 Hz coupled Chirp     •     target angle (rad)',
                 x=.035,y=.971,ha='left',fontsize=14,fontweight='bold')
    t = np.arange(len(b.cycle))/HZ
    start, end, length = b.active.start/HZ, b.active.stop/HZ, len(b.cycle)/HZ
    for ax,i in zip(axes_,b.left):
        kind = b.keys[i][0]
        j = b.keys.index((kind,'R'))
        ax.plot(t,b.cycle[:,i],color='#00796e',lw=1.25,label='Left')
        ax.plot(t,b.cycle[:,j],color='#d67727',lw=1.1,ls='--',label='Right')
        for x,y in [(start,start+2),(end-2,end)]:
            ax.axvspan(x,y,color='#daeae8',alpha=.65)
        for x,y in [(0,start),(end,length)]:
            ax.axvspan(x,y,color='#f1f4f8')
        ax.set_xlim(0,length)
        ax.set_xticks([0,4,6,8,12,16,20,24,26,28,32,33] if b.group=='arms'
                      else [0,4,8.5,11.5,15,19,23,27,31.5,33.5,38,42])
        ax.set_ylabel(f"{kind.replace('_',' ').title()}\n{b.end[i]:g} Hz",rotation=0,
                      ha='left',va='center',fontsize=10)
        ax.yaxis.set_label_coords(-.158,.5)
        ax.spines[['right','top','left']].set_visible(False)
        ax.grid(alpha=.19)
        ax.tick_params(labelsize=9)
    axes_[0].legend(loc='lower right',bbox_to_anchor=(1.,1.02),ncol=2,frameon=False)
    axes_[-1].set_xlabel(f'Time (s)      |      active sweep {start:g}–{end:g} s')
    fig.savefig(OUT/f'{b.group}.png',dpi=140)
    plt.close(fig)


def stand_chart(b):
    """Side projections of URDF link hulls, not a contact test."""
    import pinocchio as pin
    from scipy.spatial import ConvexHull
    from s800_fixture import load_fixture_spec
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.font_manager import FontProperties
    spec = load_fixture_spec()
    m = pin.buildModelFromUrdf(str(URDF))
    ge = pin.buildGeomFromUrdf(m,str(URDF),pin.GeometryType.VISUAL,package_dirs=[str(URDF.parent)])
    data, gd = m.createData(), pin.GeometryData(ge)
    if list(m.names)[1:] != b.names:
        raise ValueError('Stand projection joint order')
    font = FontProperties(family=['Noto Sans CJK JP','sans-serif'])
    fig,panels = plt.subplots(1,3,figsize=(10,4.75))
    fig.subplots_adjust(left=.025,right=.975,top=.82,bottom=.12,wspace=.045)
    fig.text(.035,.92,'T800 Pro     /     支架版下肢耦合 Chirp',fontproperties=font,fontsize=16,color='#143445')
    fig.text(.96,.92,'左腿侧视图    ·    前方  →',fontproperties=font,fontsize=11,color='#095e59',ha='right')
    for ax,tick,name in zip(panels,[0,2999,4249],['01    预备姿态','02    分段抬腿','03    扫频中心姿态']):
        ax.set_title(name,fontproperties=font,fontsize=12,color='#274352')
        ax.set_aspect('equal')
        ax.set_xlim(-.27,.84)
        ax.set_ylim(-1.15,.19)
        ax.axis('off')
        ax.axhline(-spec['base_height_m'],color='#8196a5',lw=1)
        for p in spec['parts']:
            x,_,z = p['center']
            w,_,h = p['size']
            ax.add_patch(Rectangle((x-w/2,z-h/2),w,h,fc='#f4d5ae',ec='#ad672e',lw=.8))
        pin.updateGeometryPlacements(m,data,ge,gd,b.cycle[tick].astype(float))
        for i,obj in enumerate(ge.geometryObjects):
            if not obj.name.startswith('LINK_BASE') and not (
                    '_L_' in obj.name and obj.name.startswith(('LINK_HIP_','LINK_KNEE_','LINK_ANKLE_'))):
                continue
            tf = gd.oMg[i]
            vertices = np.asarray(obj.geometry.vertices()) @ tf.rotation.T + tf.translation
            xz = vertices[:,[0,2]]
            polygon = xz[ConvexHull(xz).vertices]
            ax.fill(*polygon.T,color='#14847c' if not obj.name.startswith('LINK_BASE') else '#24475d',
                    ec='#14394a',lw=.9,alpha=.88)
    fig.text(.035,.045,'橙色为近似支架，绿色为左腿目标姿态。侧视图省略横向距离，投影重叠不代表三维接触。',
             fontproperties=font,fontsize=10,color='#466476')
    fig.savefig(OUT/'stand_pose.png',dpi=140)
    plt.close(fig)


def export():
    rows = []
    for group in SPECS:
        for held in (False,True):
            b = plan(group,held)
            vel, corr = checks(b)
            tag = 'held' if held else 'base'
            name = f'{group}_{tag}'
            print(name,'max |r| within one side',round(corr,4))
            # Only the 22-second recording grid. Entry/exit are simulator-specific.
            np.savetxt(OUT/f'{name}.csv.gz',np.column_stack((np.arange(11000)/HZ,b.commands)),
                       fmt=['%.3f']+['%.8f']*22,delimiter=',',header=','.join(['time_s',*b.names]),comments='')
            for i,n in enumerate(b.names):
                rows.append(dict(name=name,joint=n,active=int(i in b.selected),center_rad=b.center[i],
                    signed_amp_rad=b.amp[i],f0_Hz=.1 if b.amp[i] else 0,f1_Hz=b.end[i],
                    phase_deg=b.phase[i],kp=b.pd[0,i],kd=b.pd[1,i],cycle_peak_rad_s=round(float(vel[i]),4)))
            if not held:
                chart(b)
                if group == "legs":
                    stand_chart(b)
    write_rows(OUT/'axes.csv',rows)


def job(b, model):
    import torch
    if model == 'pre':
        params = [[float(r[k]) for r in b.rows] for k in ('armature','viscous','friction','bias')]
    else:
        motors = json.loads((ASSETS/'motors.json').read_text())
        params = [[motors[n]['armature'] for n in b.names]]
        # Match data_collection.py's synthetic T800 Pro test parameters.
        damping, friction = {}, {}
        for kind in ('HIP_PITCH','HIP_ROLL','KNEE_PITCH'):
            damping[kind], friction[kind] = 1.6, 1.
        damping.update(HIP_YAW=1., ELBOW_YAW=.1)
        friction['ELBOW_YAW'] = .05
        params += [[lookup.get(k, default) for k,_ in b.keys]
                   for lookup,default in ((damping,.5),(friction,.3))]
        params.append([0.]*22)
    rec = dict(physics_dt=.002, sample_dt=.002, decimation=1, asset=URDF.name,
               hand_configuration='no_hands', kp=b.pd[0], kd=b.pd[1])
    zero = np.zeros(22,dtype='f')
    tag = ('stand_' if b.group=='legs' else '') + ('held' if b.held else 'base')
    return SimpleNamespace(names=b.names, pair=f'{b.group}_{tag}_{model}', rec=rec,
        d=dict(fit=dict(seed=42),experiment=rec), p=torch.tensor(np.r_[np.ravel(params),0.],dtype=torch.float32),
        q=b.cycle[0].copy(), v=zero, kp=rec['kp'], kd=rec['kd'], gains=b.pd[None], refs=b.cycle[None])


def cases():
    for group in SPECS:
        for held in (False,True):
            b = plan(group,held)
            for model in ('synthetic','pre'):
                j = job(b,model)
                for lag in LAGS:
                    yield b,j,lag


def collision_screen():
    """Inter-limb and arm/trunk URDF collision shapes. No support or D405."""
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(URDF))
    geom = pin.buildGeomFromUrdf(model,str(URDF),pin.GeometryType.COLLISION,
                                 package_dirs=[str(URDF.parent)])
    def group(obj):
        if obj.parentJoint == 0:
            return 'trunk'
        name = model.names[obj.parentJoint]
        return ('arm' if 'SHOULDER' in name or 'ELBOW' in name else 'leg')+name[-1]
    objects = list(geom.geometryObjects)
    for i,a in enumerate(objects):
        for j,b in enumerate(objects[:i]):
            groups = {group(a),group(b)}
            if len(groups)==2 and any(k.startswith('arm') for k in groups):
                geom.addCollisionPair(pin.CollisionPair(i,j))
    data = model.createData()
    gd = pin.GeometryData(geom)
    def screen(q):
        minimum = np.inf
        for frame in range(0,len(q),10):
            idx = pin.computeDistances(model,data,geom,gd,q[frame].astype(float))
            gap = gd.distanceResults[idx].min_distance
            if gap < minimum:
                minimum = gap
                pair = geom.collisionPairs[idx]
                names = '/'.join(objects[i].name for i in (pair.first,pair.second))
                tick = frame
        return dict(sampled_gap_mm=round(minimum*1000,3),pair=names,at_s=tick/HZ)
    return model,screen


def analyze_case(case):
    from s800_clearance import LegClearance
    from t800pro_knee_stand import reactions
    model, screen = collision_screen()
    names = list(model.names)[1:]
    from s800_fixture import load_fixture_spec
    group, held, source, lag = case
    b = plan(group,held)
    j = job(b,source)
    stand = group == 'legs'
    height = load_fixture_spec()['base_height_m'] if stand else 1.2
    shape = LegClearance(URDF,names,base_height=height)
    per_axis = []
    if names != b.names:
        raise ValueError('URDF and commands have different joint order')
    with np.load(TRACES/'simulate'/f'{j.pair}_A_{lag}.npz') as z:
        history, cmd, tau = z['history'], z['cmd'], z['tau']
        force = float(z['force'].max()) if stand else ''
        np.testing.assert_allclose(history[0,0]-z['params'][66:88],j.q,atol=1e-6)
        np.testing.assert_array_equal(cmd,b.cycle)
        np.testing.assert_array_equal(z['pd'],b.pd)
        np.testing.assert_array_equal(z['params'],np.r_[j.p.numpy()[:-1],lag//2])
        q,v = history[1:,0],history[1:,1]
        err = np.abs(cmd-(q-z['params'][66:88]))
    if not np.isfinite(history).all() or q.shape != cmd.shape:
        raise ValueError('Incomplete rehearsal')
    sel = b.selected
    metrics = dict(case=j.pair,lag_ms=lag)
    for i in sel:
        per_axis.append(dict(**metrics,joint=names[i],
            rms_deg=round(float(np.rad2deg(np.mean(err[b.active,i]**2)**.5)),4),
            peak_error_rad=round(float(err[b.active,i].max()),5),
            response_span_rad=round(float(np.ptp(q[b.active,i])),5),
            peak_rad_s=round(float(abs(v[:,i]).max()),4)))
    margin = np.minimum(model.upperPositionLimit-history[:,0],history[:,0]-model.lowerPositionLimit)
    legs = shape.check(history[:,0])
    active = shape.check(q[b.active])
    arm_gap = screen(history[:,0])
    # reactions() uses samples [100:2100] at 100 Hz, starting at the first rest.
    support = reactions(URDF,history[b.active.start-HZ:b.active.stop+HZ])
    summary = dict(**metrics,contact_peak_N=force,
        rms_deg=round(float(np.rad2deg(np.mean(err[b.active,sel]**2)**.5)),4),
        worst_axis=names[err.max(0).argmax()],peak_error_rad=round(float(err.max()),5),
        peak_rad_s=round(float(abs(v).max()),4),
        peak_effort_pct=round(float(100*(abs(tau)/model.effortLimit).max()),2),
        limit_margin_rad=round(float(margin.min()),5),
        legs_cycle_mm=round(1000*legs['min_gap_lower_bound_m'],2),
        legs_sweep_mm=round(1000*active['min_gap_lower_bound_m'],2),
        ground_mm=round(1000*legs['min_ground_gap_m'],2),
        support_dyn_Nm=round(float(support['total_dyn_Nm']),3),
        **arm_gap)
    geometry = []
    if stand:
        for row in fixture_screen()(history[:,0],LEG_PHASES):
            geometry.append(dict(**metrics,**row))
    print(j.pair,lag,'ms',summary['rms_deg'],'deg',flush=True)
    return summary,per_axis,geometry


def analyze():
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    summaries, tracking, geometry = [], [], []
    cases_to_read = product(SPECS,(False,True),('synthetic','pre'),LAGS)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row,axes_rows,checks in pool.map(analyze_case,cases_to_read):
            summaries.append(row)
            tracking.extend(axes_rows)
            geometry.extend(checks)
    write_rows(OUT/'simulation.csv',summaries)
    write_rows(OUT/'tracking.csv',tracking)
    write_rows(OUT/'stand_clearance.csv',geometry)
    check_zero_transfer()


def check_zero_transfer():
    # Geometry-only diagnostic. Never append this obstructed transfer to a replay.
    from t800pro_cycle import entry_path
    start = np.zeros(22)
    ready = plan('legs').cycle[0]
    path = np.vstack((start,entry_path(start,[ready],1250)))
    phases = {'zero':(0,0),'transfer':(0,1250),'ready':(1250,1250)}
    write_rows(OUT/'zero_diagnostic.csv',fixture_screen()(path,phases))


def fixture_screen():
    """Check stand clearances separately for collision solids and visual geometry."""
    import pinocchio as pin
    import hppfcl as fcl
    from s800_fixture import load_fixture_spec
    spec = load_fixture_spec()
    boxes = [(part['name'], fcl.Box(*part['size']),
              fcl.Transform3f(pin.rpy.rpyToMatrix(*part['rpy']),np.array(part['center'])))
             for part in spec['parts'] if part['collision']]
    model = pin.buildModelFromUrdf(str(URDF))
    if list(model.names)[1:] != axes()[0]:
        raise ValueError('Fixture geometry joint order')
    data = model.createData()
    request = fcl.DistanceRequest()
    def geometry(mode):
        ge = pin.buildGeomFromUrdf(model,str(URDF),getattr(pin.GeometryType,mode),
                                   package_dirs=[str(URDF.parent)])
        solids = []
        for i,o in enumerate(ge.geometryObjects):
            if o.name.startswith('LINK_HIP_'):
                part = 'hip'
            elif o.name.startswith(('LINK_KNEE_', 'LINK_ANKLE_', 'LINK_FOOT_')):
                part = 'distal'
            else:
                continue
            solids.append((i,o,part))
        return ge, pin.GeometryData(ge), solids
    shapes = {mode: geometry(mode) for mode in ('COLLISION','VISUAL')}
    def screen(q,phases,stride=25):
        results = []
        for mode,(ge,gd,solids) in shapes.items():
            for phase,(start,stop) in phases.items():
                best = {k:(np.inf,'','',-1) for k in ('hip','distal')}
                hits = 0
                for tick in range(start,stop+1,stride):
                    pin.updateGeometryPlacements(model,data,ge,gd,q[tick].astype(float))
                    hit = False
                    for i,obj,key in solids:
                        placement = gd.oMg[i]
                        tf = fcl.Transform3f(placement.rotation,placement.translation)
                        for name,box,bt in boxes:
                            gap = fcl.distance(obj.geometry,tf,box,bt,request,fcl.DistanceResult())
                            best[key] = min(best[key], (gap,obj.name,name,tick))
                            hit |= gap <= 0
                    hits += hit
                row = dict(mode=mode,phase=phase,hits=hits)
                for key,(gap,link,name,tick) in best.items():
                    if not np.isfinite(gap):
                        raise ValueError('Missing stand geometry')
                    row.update({key+'_mm':round(gap*1000,3),key+'_link':link,
                                key+'_part':name,key+'_s':tick/HZ})
                results.append(row)
        return results
    return screen


def run(args):
    import t800pro_cycle as c
    if args.stage == 'preview':
        j = job(plan(args.group,args.held),args.model)
        jobs = [(j,0,args.lag)]
    else:
        jobs = [(j,0,lag) for b,j,lag in cases() if b.group == args.group]
    from s800_fixture import load_fixture_spec
    stand = load_fixture_spec() if args.group == 'legs' else None
    mode = ('preview' if stand else 'coupled_preview') if args.stage == 'preview' else 'coupled'
    c.simulate(args.device,c.SDK,mode,jobs=jobs,
               folder=TRACES/args.stage,fixture=stand,return_stand=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('export','simulate','preview','analyze'))
    stage = parser.parse_known_args()[0].stage
    if stage in ('export','analyze'):
        parser.parse_args()
        OUT.mkdir(parents=True,exist_ok=True)
        (export if stage=='export' else analyze)()
        return
    parser.add_argument('--group', choices=SPECS, required=True)
    if stage == 'preview':
        parser.add_argument('--held',action='store_true')
        parser.add_argument('--lag',type=int,choices=LAGS,default=6)
        parser.add_argument('--model',choices=('synthetic','pre'),default='synthetic')
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    app = AppLauncher(args)
    try:
        run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.app.close()


if __name__=='__main__':
    main()
