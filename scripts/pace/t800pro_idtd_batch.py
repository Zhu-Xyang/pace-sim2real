"""Multi-recording T800 Pro IDTD search. Offline simulations only, no fitting or SDK output.

Run fixed, joint, focus, refine, validate, control in order with --headless, then report.
The original bank uses the recorded command. For the suspension study, run hang,
hang-refine, hang-check, hang-control, hang-centers and hang-hold with --headless,
then hang-report and hang-hold-report on CPU. Each comparison uses its own
matched Chirp, including the shifted center and held-axis gains.
"""
import argparse
import csv
import json

import numpy as np

import t800pro_fim as fim
import t800pro_idtd as idtd
from t800pro_fim import check

OUT = fim.REPORT / 'idtd_batch'
PAIRS = tuple(j for j in fim.BASELINE if j != 'hip_yaw' and not j.startswith('ankle'))
K = idtd.K
STAGES = ('fixed', 'joint', 'refine', 'validate', 'focus')


def settings(data):
    r, ix = data['experiment'], data['fit']['fitted_joints']
    base = data['des_dof_pos'][:, ix].numpy()
    center = r['center_rad'][ix].numpy()
    amplitude = r['signed_amplitude_rad'][ix].numpy()
    pd = np.array([r[key][ix[0]].item() for key in ('kp','kd')], dtype='f')
    f1 = float(r['f1_per_joint'][ix[0]])
    check(all(r[key][ix[0]] == r[key][ix[1]] for key in ('kp','kd','f1_per_joint'))
          and float(r['ramp']) == 2 and float(r['f0']) == .1 and f1 > .1
          and base.shape == (11000, 2) and (amplitude != 0).all(), 'Unexpected waveform')
    norm = (base-center)/amplitude
    np.testing.assert_allclose(norm[:, 0], norm[:, 1], atol=2e-6)
    np.testing.assert_allclose(base[[0,-1]], np.tile(center, (2,1)), atol=1e-6)
    return base, center, amplitude, pd, f1


def new_knots(size, rng):
    # Normalize the Hip Yaw generator to each pair's recorded bandwidth and amplitude.
    z = idtd.population(size, int(rng.integers(1, 10**7)))
    z[:, 0] = (z[:, 0]-.1)/1.9
    z[:, 1] /= .28
    return z


def render(data, knots):
    from scipy.interpolate import PchipInterpolator
    base, center, amp, _, f1 = settings(data)
    check(np.isfinite(knots).all() and knots.min() >= -1e-9 and knots.max() <= 1+1e-9, 'Knot bounds')
    knots = knots.copy()
    knots[:, 0] = .1 + (f1-.1)*knots[:, 0]
    t = np.arange(idtd.N)*idtd.DT
    curve = PchipInterpolator(np.linspace(0,20,K), knots, axis=-1)
    freq, amplitude = curve(t).transpose(1,0,2)
    check(freq.min() >= .1-1e-9 and freq.max() <= f1+1e-9, 'Carrier bounds')
    gate = .5-.5*np.cos(np.pi*np.minimum(t,t[-1]-t).clip(0,2)/2)
    phase = 2*np.pi*curve.antiderivative()(t)[:,0]
    y = np.pad(gate*amplitude*np.sin(phase), ((0,0),(500,500)))
    limit = idtd.budget((base-center).T)
    shape = y[:, :, None]*amp
    scale = np.minimum(1., (limit/idtd.budget(shape.transpose(0,2,1))).min((1,2)))*.998
    for _ in range(5):
        result = (center+shape*scale[:,None,None]).astype('f')
        costs = idtd.budget((result-center).transpose(0,2,1))
        if (costs <= limit+1e-6).all():
            return result, scale
        scale *= np.minimum(1., (limit/costs).min((1,2))*.999)
    raise ValueError('Quantized waveform exceeds recording budget')


def guarded_bank(pair, data, stage):
    """Additional asymmetric envelopes. Keep the rest pose, reduce travel toward the obstacle."""
    check(pair in ('hip_roll','knee_pitch'), 'Guard search is limited to hip roll and knee pitch')
    if stage == 'guardcheck':
        rows = pool(pair,['guard'])
        ids, labels = [0],['A']
        with np.load(OUT/pair/'guard.npz') as old:
            for mode in 'BC':
                group = [r for r in rows if r['label'].startswith(mode) and r['valid']]
                check(group,'No candidates with static margin')
                for r in group[:5]:
                    ids.append(list(old['labels']).index(r['label']))
                    labels.append(r['label'])
            return dict(commands=old['commands'][ids],pd=old['pd'][ids],labels=np.array(labels),
                        knots=old['knots'][np.array(ids[1:])-1],scale=old['scale'][np.array(ids[1:])-1])
    base, center, amp, pd, _ = settings(data)
    t = np.arange(idtd.N)*idtd.DT
    gate = np.pad(.5-.5*np.cos(np.pi*np.minimum(t,t[-1]-t).clip(0,2)/2),(500,500))
    fixed = pool(pair,['fixed','focus'])
    joint = pool(pair,['joint','refine'])
    seeds = fixed[:4]+joint[:4]
    z = np.stack([s['z'] for s in seeds])
    refs, _ = render(data,z)
    gains, waves, labels, knots, scales = [pd],[base],['A'],[],[]
    offsets = [.23,.34,.44] if pair=='hip_roll' else [-.07,-.16,-.26]
    for i, seed in enumerate(seeds):
        for h in offsets:
            delta = (refs[i]-center)*(1-abs(h))+gate[:,None]*amp*h
            limit = idtd.budget((base-center).T)
            scale = min(1.,float((limit/idtd.budget(delta.T)).min()))*.996
            wave = (center+delta*scale).astype('f')
            check((idtd.budget((wave-center).T)<=limit+1e-6).all(),'Guard budget')
            for factor in ([1.,1.],[.85,.65],[.75,.55],[.67,.51]):
                mode = 'B' if factor[0]==1 else 'C'
                gains.append(pd*factor)
                labels.append(f'{mode}G{len(labels)}')
                waves.append(wave)
                knots.append(seed['z'])
                scales.append(scale)
    return dict(commands=np.stack(waves),pd=np.asarray(gains,dtype='f'),labels=np.array(labels),
                knots=np.stack(knots),scale=np.array(scales))


# The two historical runs are parameter anchors only. A is a new simulated
# Chirp at the hanging pose. No changes to the recorded tensors or the SDK.
HANG = {'hip_roll': (.45,-.45), 'knee_pitch': (1.,1.)}
HANG_STAGES = ('hang', 'hang-refine', 'hang-check', 'hang-control', 'hang-report', 'hang-centers', 'hang-hold', 'hang-hold-report')


def hanging_bank(pair, data, stage):
    if stage != 'hang':
        return hanging_next(pair, data, stage)
    base, center, _, pd, _ = settings(data)
    target = np.array(HANG[pair],dtype='f')
    commands = [(base-center+target)[None]]
    gains, labels, knots, scales = [pd], ['A'], [], []
    for source in ('fixed','focus','joint','refine'):
        with np.load(OUT/pair/(source+'.npz')) as old:
            np.testing.assert_array_equal(old['commands'][0],base)
            np.testing.assert_array_equal(old['pd'][0],pd)
            commands.append(old['commands'][1:]-center+target)
            labels.extend(old['labels'][1:])
            gains.extend(old['pd'][1:])
            knots.extend(old['knots'])
            scales.extend(old['scale'])
    cmds = np.concatenate(commands)
    np.testing.assert_allclose(cmds[:,0],np.tile(target,(len(cmds),1)),atol=1e-6)
    return dict(commands=cmds,pd=np.stack(gains),labels=np.array(labels),
                knots=np.stack(knots),scale=np.array(scales))


def hanging_next(pair, data, stage):
    base, center, _, pd, _ = settings(data)
    target = np.array(HANG[pair], dtype='f')
    if stage == 'hang-refine':
        rows = pool(pair,['hang'])
        rng = np.random.default_rng(22550+list(HANG).index(pair))
        knots, gains, labels = [], [pd], ['A']
        for mode, count in [('B',32),('C',64)]:
            seeds = [r for r in rows if r['label'].startswith(mode) and r['valid']]
            check(len(seeds)>=8,'Too few usable seeds')
            for i in range(count):
                parent = seeds[i%8]
                z = mutate(parent['z'],rng,rng.uniform(.015,.15))
                factor = np.ones(2)
                if mode == 'C':
                    factor = np.clip(parent['pd']/pd + rng.normal(0,.06,2),[.60,.50],[1.35,1.25])
                    # Pull near-limit trajectories inside the Chirp motion envelope.
                    z[1] *= min(1., rng.uniform(.88,.98)/parent['motion'])
                knots.append(z)
                labels.append(f'{mode}H{i}')
                gains.append(pd*factor)
        knots = np.stack(knots)
        waves, scales = render(data,knots)
        return dict(commands=np.concatenate([base[None],waves])-center+target,
                    pd=np.array(gains,dtype='f'),labels=np.array(labels),knots=knots,scale=scales)
    if stage == 'hang-check':
        rows = pool(pair,['hang','hang-refine'])
        shortlist = [r for m in 'BC' for r in [x for x in rows if x['label'].startswith(m) and x['valid']][:10]]
        knots = np.stack([r['z'] for r in shortlist])
        waves, scales = render(data,knots)
        return dict(commands=np.concatenate([base[None],waves])-center+target,
                    pd=np.stack([pd]+[r['pd'] for r in shortlist]),
                    labels=np.array(['A']+[r['label'] for r in shortlist]), knots=knots,scale=scales)
    raise ValueError(stage)


def bank(pair, data, stage):
    if stage in HANG_STAGES:
        return hanging_bank(pair,data,stage)
    if stage in ('guard','guardcheck'):
        return guarded_bank(pair,data,stage)
    rng = np.random.default_rng(24022+PAIRS.index(pair)*10+STAGES.index(stage))
    base, _, _, pd, _ = settings(data)
    if stage == 'fixed':
        z = new_knots(28,rng)
        gains = np.tile(pd,(len(z),1))
        labels = [f'B{i}' for i in range(len(z))]
    else:
        z, gains, labels = candidates(pair, stage, pd, rng)
    refs, scale = render(data,z)
    return dict(commands=np.concatenate([base[None],refs]), pd=np.vstack([pd,gains]).astype('f'),
                labels=np.array(['A']+labels), knots=z, scale=scale)


def picks(pair,stage='validate'):
    """Keep the highest-ranked strict design, else retain one comparator for diagnostics."""
    rows = pool(pair,[stage])
    selected = []
    for mode in 'BC':
        group = [r for r in rows if r['label'].startswith(mode)]
        good = [r for r in group if r['valid'] and r['motion']<=1]
        selected.append((good or group)[0])
    return selected


def control_bank(pair, shift):
    b,c = picks(pair)
    with np.load(OUT/pair/'validate.npz') as z:
        labels = z['labels'].tolist()
        ib, ic = labels.index(b['label']),labels.index(c['label'])
        waves = [0,ib,ic]
        pd = [0,ib,ic]
        names = ['A','B','C']
        if shift == 0:
            waves.extend([ic,ib])
            pd.extend([0,ic])
            names.extend(['Cwave_Bpd','Bwave_Cpd'])
        return dict(commands=z['commands'][waves],pd=z['pd'][pd],labels=np.array(names),
                    knots=z['knots'][np.array(waves[1:])-1],scale=z['scale'][np.array(waves[1:])-1])


def control_stage(shift):
    return {0:'swap',-1:'earlier',1:'later'}[shift]


def hanging_controls(pair, ms, anchor):
    b, c = picks(pair,'hang-check')
    with np.load(OUT/pair/'hang-check.npz') as z:
        names = list(z['labels'])
        _, ib, ic = indices = [0,names.index(b['label']),names.index(c['label'])]
        swap = ms == anchor
        wave = indices+([ic,ib] if swap else [])
        gains = indices+([ib,ic] if swap else [])
        return dict(commands=z['commands'][wave],pd=z['pd'][gains],
                    labels=np.array(['A','B','C']+(['Cwave_Bpd','Bwave_Cpd'] if swap else [])),
                    knots=z['knots'][np.array(wave[1:])-1],scale=z['scale'][np.array(wave[1:])-1])


def run(args):
    import torch
    hanging = args.stage in HANG_STAGES
    batches, designs, banks, jobs = [], [], [], []
    for pair in args.pairs:
        configs, points, scores = fim.baseline_anchor(pair)
        data = configs['baseline']
        keys, values, cols = fim.design(configs, points)
        factors = fim.SCALES if args.stage in ('validate','guardcheck','hang-check') else (1.,)
        keep = [i for i,key in enumerate(keys) if key=='baseline' or
                (len(key.split('/')) == 4 and float(key.split('/')[2]) in factors)]
        shifts = [0,-1,1] if args.stage == 'control' else [0]
        anchor = round(points['baseline'][-1].item())
        if args.stage == 'hang-control':
            shifts = [k-anchor for k in range(11)]
        for shift in shifts:
            lag = anchor+shift
            if lag < 0:
                continue
            params = values[keep].clone()
            if args.stage == 'hang-control':
                params[:,-1] = lag
                b = hanging_controls(pair,2*lag,2*anchor)
                stage = f'hang-{2*lag:02d}ms'
            elif args.stage == 'control':
                params[:,-1] = lag
                b = control_bank(pair,shift)
                stage = control_stage(shift)
            else:
                b = bank(pair,data,args.stage)
                stage = args.stage
            batches.append((pair,data,[keys[i] for i in keep],scores,cols,params))
            b['lag_ms'] = 2*lag
            banks.append(b)
            jobs.append((pair,stage))
            designs.append((torch.from_numpy(b['commands']), b['pd']))
            print('BANK',pair,stage,len(b['pd']),len(keep),flush=True)
    y, (history, peaks) = fim.simulate(batches,args.device,designs=designs,hanging=hanging)
    start = row = 0
    for (pair,data,keys,scores,cols,params), b, (_, stage) in zip(batches,banks,jobs):
        ix = data['fit']['fitted_joints']
        n = len(b['pd'])
        stop = start + len(keys)*n
        enc = y[start:stop].reshape(n,len(keys),11000,2)-params[None,:,None,66:88][:,:,:,ix]
        if hanging:
            error = None  # no matched real recording exists at this center
        else:
            error = np.degrees((enc[0,0].double()-data['dof_pos'][:,ix]).square().mean().sqrt().item())
            print(pair, 'anchor error', error, 'expected', scores['baseline'],flush=True)
        target = OUT/pair
        target.mkdir(exist_ok=True,parents=True)
        np.savez(target/(stage+'.npz'), **b, cases=keys, ix=ix, selected=params[:,cols].numpy(),
                 predicted=enc.numpy(), physical=history[row:row+n].numpy(), peaks=peaks[row:row+n].numpy(),
                 names=data['joint_order'], factors=factors, generation=data['winner_generation'],
                 **({'error':error} if not hanging else {'center':HANG[pair]}))
        start, row = stop, row+n
    check(start==len(y) and row==len(history), 'Output indexing')
    print('SAVED',args.stage,flush=True)
    for pair, stage in jobs:
        evaluate(pair, stage)


def evaluate(pair, stage):
    """Same four-segment score as the Hip Yaw study; store both ratios and absolute information."""
    import xml.etree.ElementTree as ET
    configs, points, scores = fim.baseline_anchor(pair)
    data, p = configs['baseline'], points['baseline']
    rec, m = data['experiment'], data['capture_manifest']
    folder = OUT / pair
    with np.load(folder/(stage+'.npz')) as b:
        if not stage.startswith('hang') and stage not in ('earlier','later'):
            check(abs(float(b['error'])-scores['baseline'])<.0001, 'Original replay mismatch '+pair)
        y, refs, ix, peaks = b['predicted'], b['commands'], b['ix'], b['peaks']
        check(int(b['generation']) == data['winner_generation'], 'Stale baseline')
        base, center, _, _, _ = settings(data)
        if stage.startswith('hang'):
            base = base-center+np.array(HANG[pair],dtype='f')
        np.testing.assert_array_equal(refs[0],base)
        np.testing.assert_array_equal(b['pd'][0],settings(data)[3])
        z = b['knots']
        table = [[idtd.stats(j) for j in idtd.jacobian(y,b['cases'],b['selected'],h)] for h in b['factors']]
        info, cos, coverage = (np.array([[r[k] for r in block] for block in table]) for k in range(3))
        ratio = info/info[:,:1]
        cost = -np.log(coverage+1e-6).sum(-1).mean(-1)
        score = (cost[:,:1]-cost)*.25 + np.log(ratio[:,:,:,1:3]).mean((2,3))
        score += np.minimum(0,np.log(ratio[:,:,:,[0,3]])).sum((2,3))*.5
        score += .5*np.log(ratio[:,:,:,1:3]).min((2,3))
        check(np.isfinite(score).all(), 'Invalid score')
        residual = y[:,0]-refs
        error = np.abs(residual).max((1,2))
        rms = np.sqrt((residual**2).mean((1,2)))
        actuator = peaks[:,:,ix].max(2)
        motion = np.maximum((actuator/actuator[0]).max(1),error/error[0])
        held = np.setdiff1d(np.arange(22),ix)
        pos = b['physical']
        enc = pos-p[66:88].numpy()
        np.testing.assert_allclose(enc[:,:,ix],y[:,0],atol=1e-6)
        hold = np.abs(enc[:,:,held]-data['des_dof_pos'].numpy()[:,held]).max((1,2))
        effort = (peaks[:,1]/rec['effort_limit'].numpy()).max(1)
        speed = (peaks[:,0]/rec['velocity_limit'].numpy()).max(1)
        tree = ET.parse(fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset'])
        lo, hi = np.array([[float(tree.find(f".//joint[@name='{n}']/limit").get(k))
                            for k in ('lower','upper')] for n in data['joint_order']]).T
        margin = np.minimum(pos.min(1)-lo,hi-pos.max(1)).min(1)
        valid = ((hold < m['tracking_error_limit']) & (error < m['sweep_tracking_error_limit'])
                 & (effort < 1.) & (speed < 1.) & (peaks[:,0].max(1)<m['measured_velocity_limit'])
                 & (margin >= .01))
        if stage.startswith('hang') and pair == 'hip_roll':
            # Fast outward-pose filter only. Finalists get a separate dense OBB check.
            valid &= (pos[:,:,1].min(1)>=0) & (pos[:,:,7].max(1)<=0)
        if stage in ('guard','guardcheck') and pair == 'hip_roll':
            valid &= (pos[:,:,1].min(1)>=.15) & (pos[:,:,7].max(1)<=-.15)
        np.savez(folder/(stage+'_stats.npz'),labels=b['labels'],factors=b['factors'],pd=b['pd'],
                 knots=z,scale=b['scale'],info=info,cos=cos,ratio=ratio,cost=cost,score=score,valid=valid,
                 error=error,rms=rms,actuator=actuator,motion=motion,hold=hold,effort=effort,
                 speed=speed,margin=margin)
        worst = ratio.min((0,2,3))
        print(pair,stage,'valid',int(valid[1:].sum()),'strict',int(((worst[1:]>=1)&
              (motion[1:]<=1)&valid[1:]).sum()),'baseline margin',round(margin[0],4),flush=True)


def pool(pair, stages):
    rows = []
    for stage in stages:
        with np.load(OUT/pair/(stage+'_stats.npz')) as s:
            fields = dict(s)
        for i, label in enumerate(fields['labels']):
            if not i:
                continue
            r = fields['ratio'][:,i]
            motion = fields['motion'][i]
            worst = r.min()
            valid = fields['valid'][i]
            score = fields['score'][:,i].mean()
            quality = score - 4*max(0,motion-1) + .5*np.log(min(1.,worst))
            rows.append(dict(label=str(label),z=fields['knots'][i-1],pd=fields['pd'][i],
                             quality=quality, scale=fields['scale'][i-1],valid=valid,strict=valid and motion<=1 and worst>=1,
                             score=score, motion=motion, worst=worst))
    return sorted(rows,key=lambda r:(r['strict'],r['valid'],r['quality']),reverse=True)


def candidates(pair, stage, pd, rng):
    fixed = pool(pair, ['fixed'])
    if stage == 'joint':
        # Matched waves with several gain choices, including gains close to baseline.
        factors = np.array([[.85,.65],[1.1,.75],[.95,1.15],[1.2,1.25],[.75,.85],[1.,.55],[1.35,1.]])
        waves = [x['z'] for x in fixed[:4]]
        z = np.repeat(waves,len(factors),axis=0)
        return z, np.tile(pd*factors,(len(waves),1)), [f'C{i}' for i in range(len(z))]
    return later_candidates(pair, stage, pd, rng)


def mutate(z,rng,noise):
    out = z.copy()
    out[0,1:-1] = np.clip(out[0,1:-1]+rng.normal(0.,noise,K-2),0.,1.)
    out[1] = np.clip(out[1]*rng.uniform(.96,1.07)+rng.normal(0.,noise*.55,K),.125,1.)
    return out


def focus_waves(fixed,rng):
    """Near-Chirp perturbations, fast/slow blocks and mutations of fixed PD finalists."""
    waves = []
    for i in range(32):
        if i < 12:
            wave = np.stack([np.linspace(0.,1.,K),np.ones(K)])
            wave[0] **= (.6,.8,1.,1.1)[i%4]
            wave = mutate(wave,rng,rng.uniform(.03,.17))
        elif i < 24:
            fast = np.zeros(K,dtype=bool)
            fast[:rng.integers(3,6)] = True
            fast[-rng.integers(3,6):] = True
            freq = np.where(fast,rng.uniform(.73,.96,K),rng.uniform(0.,.26,K))
            freq[0],freq[-1] = 0.,1.
            wave = np.stack([freq,np.where(fast,1.,rng.uniform(.2,.76,K))])
        else:
            wave = mutate(fixed[(i-24)%4]['z'],rng,rng.uniform(.03,.14))
        waves.append(wave)
    return np.stack(waves)


def later_candidates(pair,stage,pd,rng):
    if stage == 'focus':
        z = focus_waves(pool(pair,['fixed']),rng)
        return z,np.tile(pd,(len(z),1)),[f'BF{i}' for i in range(len(z))]
    return finalists(pair,stage,pd,rng)


def finalists(pair,stage,pd,rng):
    fixed = pool(pair,['fixed','focus'])
    joint = pool(pair,['joint'])
    if stage == 'refine':
        z, gains = [], []
        # Retain the shape of strong joint candidates, but rescale amplitude toward
        # the observed motion budget. Re-evaluate, never assume linear scaling.
        for i in range(32):
            if i < 20:
                seed = joint[i%5]
                ratio = seed['pd']/pd
                wave = seed['z'].copy()
                if i>=10:
                    ratio = np.clip(ratio+rng.normal(0.,.04,2),[.6,.5],[1.35,1.25])
                    wave = mutate(wave,rng,rng.uniform(.008,.046))
                target = [.965,.90,.985,.94][i//5]
                wave[1] *= min(1.,target/seed['motion'])*seed['scale']/.998
            else:
                seed = fixed[(i-20)%4]
                ratio = ([.85,.65],[.75,.55],[.96,.62])[(i-20)//4]
                wave = seed['z'].copy()
                wave[1] *= (.88,.77,.86)[(i-20)//4]*seed['scale']/.998
            gains.append(ratio*pd)
            z.append(wave)
        return np.stack(z),np.stack(gains),[f'CR{i}' for i in range(len(z))]
    if stage == 'validate':
        rows = fixed[:3] + pool(pair,['joint','refine'])[:4]
        return np.stack([r['z'] for r in rows]),np.stack([r['pd'] for r in rows]),[r['label'] for r in rows]
    raise ValueError(stage)


def save_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(pair, case, s, i, k, lag):
    ratio = s['ratio'][k,i]
    row = dict(pair=pair, case=case, label=s['labels'][i], delay_ms=lag, step=s['factors'][k],
               kp=s['pd'][i,0],kd=s['pd'][i,1],cost=s['cost'][k,i],score=s['score'][k,i],
               peak_rad=s['error'][i],rms_rad=s['rms'][i],speed_rad_s=s['actuator'][i,0],
               torque_Nm=s['actuator'][i,1],held_rad=s['hold'][i],margin_rad=s['margin'][i],
               peak_ratio=s['motion'][i],minimum_info_ratio=s['ratio'][:,i].min(),
               screened=bool(s['valid'][i]),strict=bool(s['valid'][i] and
               s['motion'][i]<=1 and s['ratio'][:,i].min()>=1))
    for c, key in enumerate(fim.FIELDS):
        row[key] = ratio[:,c].mean()
        for side,name in enumerate('LR'):
            row[key+'_'+name] = ratio[side,c]
            row[key+'_'+name+'_deg2'] = s['info'][k,i,side,c]
    return row


def report(pairs):
    from s800_clearance import LegClearance, with_midpoints
    from s800_fixture import load_fixture_spec
    val, audit, summary, tested, metadata = [], [], [], [], {}
    for pair in pairs:
        folder = OUT/pair
        configs, points, scores = fim.baseline_anchor(pair)
        data = configs['baseline']
        rec = data['experiment']
        lag = 2*round(float(points['baseline'][-1]))
        target = picks(pair)
        with np.load(folder/'validate_stats.npz') as f:
            s = dict(f)
        with np.load(folder/'validate.npz') as f:
            hist, commands = f['physical'],f['commands']
            check(abs(float(f['error'])-scores['baseline']) < .0001, 'Replay mismatch')
        np.testing.assert_array_equal(s['factors'],fim.SCALES)
        labels = s['labels'].tolist()
        ids = [0]+[labels.index(r['label']) for r in target]
        for i,l in enumerate(labels):
            for k in range(len(fim.SCALES)):
                val.append(metric(pair,l[0],s,i,k,lag))
        detail = dict(generation=int(data['winner_generation']),lag_ms=lag,
                      max_hz=settings(data)[4],selected=[labels[i] for i in ids],geometry={})
        if pair.startswith(('hip','knee')):
            shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset'],data['joint_order'],
                                 base_height=load_fixture_spec()['base_height_m'])
            for case,i in zip('ABC',ids):
                detail['geometry'][case] = shape.check(with_midpoints(hist[i]))
        for case,i in zip('ABC',ids):
            row = metric(pair,case,s,i,2,lag)
            row['command_amplitude_rad'] = np.abs(commands[i]-commands[i,0]).max()
            row['geometry'] = detail['geometry'].get(case,{}).get('passed','')
            summary.append(row)
            print(pair,case,labels[i],s['pd'][i].round(3),s['ratio'][2,i].mean(0).round(3),
                  'min %.3f motion %.3f cost %.3f'%(row['minimum_info_ratio'],row['peak_ratio'],row['cost']),
                  row['strict'],row['geometry'],flush=True)
        for stage in ('fixed','joint','focus','refine'):
            with np.load(folder/(stage+'_stats.npz')) as f:
                other = dict(f)
            for j,label in enumerate(other['labels']):
                if j:
                    tested.append(metric(pair,str(label)[0],other,j,0,lag))
        for shift in (-1,0,1):
            if lag+2*shift<0:
                continue
            name = control_stage(shift)
            with np.load(folder/(name+'_stats.npz')) as f:
                r = dict(f)
            with np.load(folder/(name+'.npz')) as f:
                check(int(f['lag_ms'])==lag+2*shift,'Changed delay')
                np.testing.assert_array_equal(f['commands'][:3],commands[ids])
                if shift==0:
                    np.testing.assert_array_equal(f['commands'][3:],commands[ids[:0:-1]])
                    np.testing.assert_array_equal(f['pd'][3:],s['pd'][ids[1:]])
            np.testing.assert_array_equal(r['pd'][:3],s['pd'][ids])
            for j,label in enumerate(r['labels']):
                audit.append(metric(pair,label,r,j,0,lag+2*shift))
            if shift==0:
                detail['repeat_max_error_rad'] = float(np.max(abs(s['error'][ids]-r['error'][:3])))
                detail['repeat_max_info_relative'] = float(np.max(abs(r['info'][0,:3]/s['info'][2,ids]-1)))
        metadata[pair] = detail
        export = np.column_stack([np.arange(11000)*idtd.DT,*commands[ids]])
        np.savetxt(folder/'references_sim_only.csv',export,delimiter=',',fmt=['%.3f']+['%.9g']*6,
                   header='time_s,A_L_rad,A_R_rad,B_L_rad,B_R_rad,C_L_rad,C_R_rad',comments='')
    for name, rows in [('summary',summary),('validation',val),('controls',audit),('search',tested)]:
        save_rows(OUT/(name+'.csv'),rows)
    (OUT/'comparison.json').write_text(json.dumps(metadata,indent=2)+'\n')


def sampled_geometry(pairs,stage='validate'):
    """Sample tracks at 50 Hz. No dynamics, stand impacts or interpretation as a clearance certificate."""
    import pinocchio as pin
    import hppfcl as fcl
    from s800_fixture import load_fixture_spec
    path = fim.ROOT/'assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf'
    model = pin.buildModelFromUrdf(str(path))
    data = model.createData()
    spec = load_fixture_spec()
    stand = []
    for p in spec['parts']:
        check(p['shape']=='box' and not any(p['rpy']), 'Unsupported stand geometry')
        stand.append((p['name'], fcl.Box(*p['size']),fcl.Transform3f(np.eye(3),np.array(p['center']))))
    req = fcl.CollisionRequest()
    rows = []
    for kind in (pin.GeometryType.COLLISION,pin.GeometryType.VISUAL):
        geom = pin.buildGeomFromUrdf(model,str(path),kind,package_dirs=[str(path.parent)])
        gd = pin.GeometryData(geom)
        parts = list(geom.geometryObjects)
        arms = [i for i,o in enumerate(parts) if o.name.startswith(('LINK_SHOULDER_ROLL','LINK_SHOULDER_YAW',
                                                                  'LINK_ELBOW','LINK_WRIST'))]
        legs = [i for i,o in enumerate(parts) if o.name.startswith(('LINK_HIP','LINK_KNEE','LINK_ANKLE'))]
        body = [i for i,o in enumerate(parts) if o.name.startswith(('LINK_BASE','LINK_WAIST','LINK_HEAD'))]
        check(arms and legs and body,'Missing robot geometry')
        for pair in pairs:
            lower = pair.startswith(('hip','knee'))
            moving = legs if lower else arms
            with np.load(OUT/pair/(stage+'.npz')) as z:
                check(list(z['names'])==list(model.names)[1:],'Joint order')
                ids = [0]+[list(z['labels']).index(r['label']) for r in picks(pair,stage)]
                tracks = z['physical'][ids,::10].astype(float)
            for case,track in zip('ABC',tracks):
                hits, links = 0,set()
                for q in track:
                    pin.updateGeometryPlacements(model,data,geom,gd,q)
                    def pose(i):
                        g = gd.oMg[i]
                        return fcl.Transform3f(g.rotation,g.translation)
                    obstacles = list(stand)
                    if not lower:
                        obstacles.extend((parts[j].name,parts[j].geometry,pose(j)) for j in body+legs)
                    hit = False
                    for i in moving:
                        loc = pose(i)
                        for name,obj,tf in obstacles:
                            if fcl.collide(parts[i].geometry,loc,obj,tf,req,fcl.CollisionResult()):
                                hit = True
                                links.add(parts[i].name+'/'+name)
                    hits += hit
                rows.append(dict(pair=pair,case=case,kind=str(kind),count=len(track),hit_frames=hits,
                                 bodies=' '.join(sorted(links))))
                if hits:
                    print('INTERSECTION',rows[-1],flush=True)
    save_rows(OUT/('geometry.csv' if stage=='validate' else 'guard_geometry.csv'),rows)


def guarded_report():
    from s800_clearance import LegClearance, with_midpoints
    from s800_fixture import load_fixture_spec
    pairs = ('hip_roll','knee_pitch')
    rows = []
    for pair in pairs:
        folder = OUT/pair
        with np.load(folder/'guardcheck_stats.npz') as f:
            s = dict(f)
        with np.load(folder/'guardcheck.npz') as z:
            ix = [0]+[list(z['labels']).index(r['label']) for r in picks(pair,'guardcheck')]
            pos,cmd = z['physical'][ix],z['commands'][ix]
            lag = int(z['lag_ms'])
            shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf',
                                 z['names'], base_height=load_fixture_spec()['base_height_m'])
        for j,(case,i) in enumerate(zip('ABC',ix)):
            row = metric(pair,case,s,i,2,lag)
            geo = shape.check(with_midpoints(pos[j]))
            row.update(geometry=geo['passed'],gap_m=geo['min_gap_lower_bound_m'],
                       limit_rad=geo['min_joint_limit_gap_rad'])
            print(pair,case,row['label'],s['ratio'][2,i].mean(0).round(3),row['strict'],
                  row['geometry'],row['gap_m'],row['limit_rad'],flush=True)
            rows.append(row)
        np.savetxt(folder/'guard_sim_only.csv',np.column_stack([np.arange(11000)*idtd.DT,*cmd]),
                   delimiter=',',fmt=['%.3f']+['%.9g']*6,
                   header='time_s,A_L_rad,A_R_rad,B_L_rad,B_R_rad,C_L_rad,C_R_rad',comments='')
    save_rows(OUT/'guard_summary.csv',rows)
    sampled_geometry(pairs,'guardcheck')


def hanging_report():
    """Compare like-for-like 22 s plans, keeping the old recorded anchor separate."""
    from s800_clearance import LegClearance, with_midpoints
    folder = OUT/'suspended'
    folder.mkdir(exist_ok=True)
    summary, details, delay, search, geometry = [], [], [], [], {}
    for pair in HANG:
        configs, points, _ = fim.baseline_anchor(pair)
        data = configs['baseline']
        lag = round(float(points['baseline'][-1]))*2
        shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf'/data['experiment']['asset'],
                             data['joint_order'],base_height=1.2)
        for stage in ('hang','hang-refine'):
            with np.load(OUT/pair/(stage+'_stats.npz')) as z:
                s = dict(z)
            for i, label in enumerate(s['labels']):
                if i:
                    search.append(metric(pair,label[0],s,i,0,lag))
        with np.load(OUT/pair/'hang-check_stats.npz') as z:
            s = dict(z)
        np.testing.assert_array_equal(s['factors'],fim.SCALES)
        labels = list(s['labels'])
        ids = [0]+[labels.index(r['label']) for r in picks(pair,'hang-check')]
        with np.load(OUT/pair/'hang-check.npz') as z:
            commands, pos, selected = z['commands'][ids],z['physical'][ids],z['selected']
            ix = z['ix']
            # Check the fitted joints for limit contact for every perturbation, not just nominal.
            perturbed = z['predicted'][ids]+selected[None,:,None,6:8]
        lo, hi = np.array([shape.limits[data['joint_order'][j]] for j in ix]).T
        level = s['pd'][ids]
        geometry[pair] = dict(generation=int(data['winner_generation']),center=HANG[pair],
                              lag_ms=lag,base_height_m=1.2)
        for i, label in enumerate(labels):
            for k in range(len(s['factors'])):
                details.append(metric(pair,label[0],s,i,k,lag))
        for m, (case,i) in enumerate(zip('ABC',ids)):
            geo = shape.check(with_midpoints(pos[m]))
            row = metric(pair,case,s,i,2,lag)
            q = perturbed[m]
            gap = float(np.minimum(q.min((0,1))-lo,hi-q.max((0,1))).min())
            actual = pos[m][:,ix]
            row.update(geometry=geo['passed'],cross_gap_m=geo['min_gap_lower_bound_m'],
                       ground_gap_m=geo['min_ground_gap_m'],perturb_margin_rad=gap,
                       left_min_rad=actual[:,0].min(),left_max_rad=actual[:,0].max())
            geometry[pair][case] = geo
            print(pair,case,row['label'],level[m],s['ratio'][2,i].mean(0).round(3),
                  'min ratio',round(row['minimum_info_ratio'],4),'geo',geo['passed'],flush=True)
            summary.append(row)
        export = np.column_stack([np.arange(11000)*idtd.DT,*commands])
        np.savetxt(folder/(pair+'_sim_only.csv'),export,delimiter=',',fmt=['%.3f']+['%.9g']*6,
                   header='time_s,A_L_rad,A_R_rad,B_L_rad,B_R_rad,C_L_rad,C_R_rad',comments='')
        for ms in range(0,21,2):
            stage = f'hang-{ms:02d}ms'
            with np.load(OUT/pair/(stage+'_stats.npz')) as z:
                r = dict(z)
            with np.load(OUT/pair/(stage+'.npz')) as z:
                check(int(z['lag_ms'])==ms,'Wrong lag')
                np.testing.assert_array_equal(z['commands'][:3],commands)
                np.testing.assert_array_equal(z['pd'][:3],level)
                if ms == lag:
                    np.testing.assert_array_equal(z['commands'][3:],commands[[2,1]])
                    np.testing.assert_array_equal(z['pd'][3:],level[[1,2]])
                    geometry[pair]['repeat_max_info_relative'] = float(
                        np.max(np.abs(r['info'][0,:3]/s['info'][2,ids]-1)))
                positions = z['physical']
            for j,label in enumerate(r['labels']):
                row = metric(pair,str(label),r,j,0,ms)
                # Extra envelope check at every fifth sample (100 Hz) for lag sensitivity.
                geo = shape.check(positions[j,::5])
                row.update(geometry=geo['passed'],cross_gap_m=geo['min_gap_lower_bound_m'])
                delay.append(row)
    (folder/'geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
    for name,rows in [('summary',summary),('validation',details),('controls',delay),('search',search)]:
        save_rows(folder/(name+'.csv'),rows)


# Hold the already selected waveforms and gains fixed across center changes.
# Reuse the 1.00 and .45 positions as independent replicas of the principal experiment.
CENTERS = {'hip_roll': (.40,.45,.50), 'knee_pitch': (.75,.95,1.,1.05,1.25)}


def pose_bank(pair):
    base = hanging_controls(pair,12,12)
    old = np.array(HANG[pair],dtype='f')
    banks, labels = [], []
    for center in CENTERS[pair]:
        target = np.array([center,-center if pair=='hip_roll' else center],dtype='f')
        banks.append(base['commands'][:3]+(target-old))
        labels.extend(f'{case}_{center:.2f}' for case in 'ABC')
    return dict(commands=np.concatenate(banks),labels=np.array(labels),
                pd=np.tile(base['pd'][:3],(len(banks),1)))


def pose_runs(args):
    import torch
    from s800_clearance import LegClearance, with_midpoints
    banks, designs, batches = [], [], []
    for pair in HANG:
        configs, points, scores = fim.baseline_anchor(pair)
        keys, values, cols = fim.design(configs,points)
        keep = [i for i,k in enumerate(keys) if k=='baseline' or len(k.split('/'))==4]
        check(round(points['baseline'][-1].item())==6,'Expected 12 ms reference')
        b = pose_bank(pair)
        banks.append(b)
        designs.append((torch.from_numpy(b['commands']),b['pd']))
        batches.append((pair,configs['baseline'],[keys[i] for i in keep],scores,cols,values[keep]))
    y,(physical,peaks) = fim.simulate(batches,args.device,designs=designs,hanging=True)
    start = row = 0
    folder = OUT/'suspended'
    folder.mkdir(exist_ok=True)
    results = []
    for (pair,data,keys,_,cols,params),b in zip(batches,banks):
        ix = data['fit']['fitted_joints']
        n = len(b['pd'])
        stop = start+n*len(keys)
        enc = (y[start:stop].view(n,len(keys),11000,2)-params[None,:,None,66:88][:,:,:,ix]).numpy()
        history = physical[row:row+n].numpy()
        actuator = peaks[row:row+n].numpy()[:,:,ix].max(2)
        selected = params[:,cols].numpy()
        np.savez(folder/(pair+'_centers.npz'),**b,physical=history,predicted=enc,peaks=actuator,
                 selected=selected,keys=keys)
        info = np.array([[idtd.stats(j)[0] for j in idtd.jacobian(enc,keys,selected,h)] for h in fim.SCALES])
        residual = enc[:,0]-b['commands']
        error = abs(residual).max((1,2))
        shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf'/data['experiment']['asset'],
                             data['joint_order'],base_height=1.2)
        lo,hi = np.array([shape.limits[data['joint_order'][j]] for j in ix]).T
        for i,label in enumerate(b['labels']):
            a = i-i%3
            ratio = info[:,i]/info[:,a]
            motion = max(error[i]/error[a],(actuator[i]/actuator[a]).max())
            geo = shape.check(history[i,::5])
            q = enc[i]+selected[:,None,6:8]
            margin = np.minimum(q.min((0,1))-lo,hi-q.max((0,1))).min()
            results.append(dict(pair=pair,center_rad=CENTERS[pair][i//3],case=label[0],
                                rms_rad=np.sqrt((residual[i]**2).mean()),peak_rad=error[i],
                                motion_ratio=motion,info_min=ratio.min(),min_excluding_4x=ratio[:-1].min(),
                                **dict(zip(fim.FIELDS,ratio[2].mean(0))),
                                bias_4x=ratio[-1,:,3].mean(),gap_m=geo['min_gap_lower_bound_m'],
                                perturb_margin_rad=margin,geometry=geo['passed']))
        start,row = stop,row+n
    save_rows(folder/'centers.csv',results)
    print('SAVED center comparisons',len(results),flush=True)


# yaw-only vs all three hip holding axes. Only the two selected joints use the optimized PD.
HOLD_TESTS = [('hip_roll',.50,1.,1.),('knee_pitch',1.,1.,.5),
              ('knee_pitch',1.05,1.,1.),('knee_pitch',1.05,1.,.5),
              ('knee_pitch',1.05,.5,.5),('knee_pitch',1.05,.25,.25),
              ('knee_pitch',1.05,1.,.25),('knee_pitch',1.05,.875,.375),
              ('knee_pitch',1.05,.75,.375),('knee_pitch',1.05,.75,.5),
              ('knee_pitch',1.05,.625,.375),('knee_pitch',1.05,.625,.5)]


def held_factors(pair, pitch_roll, yaw):
    factors = np.ones(22,dtype='f')
    if pair == 'knee_pitch':
        factors[[0,1,6,7]] = pitch_roll
        factors[[2,8]] = yaw
    return factors


def hold_replay(args):
    import torch
    folder = OUT/'suspended'
    folder.mkdir(exist_ok=True)
    batches, designs, scales, jobs = [], [], [], []
    for group,(pair,center,pr,yaw) in enumerate(HOLD_TESTS):
        if group not in args.hold_groups:
            continue
        configs, points, scores = fim.baseline_anchor(pair)
        keys, values, cols = fim.design(configs,points)
        b = hanging_controls(pair,12,12)
        target = np.array([center,-center if pair=='hip_roll' else center],dtype='f')
        ref = b['commands'][:3]+(target-np.array(HANG[pair],dtype='f'))
        pd = b['pd'][:3]
        for ms in range(0,21,2):
            factors = fim.SCALES if ms == 12 else (1.,)
            keep = [i for i,k in enumerate(keys) if k=='baseline' or
                    (len(k.split('/'))==4 and float(k.split('/')[2]) in factors)]
            perturbed = values[keep].clone()
            perturbed[:,-1] = ms//2
            batches.append((pair,configs['baseline'],[keys[i] for i in keep],scores,cols,perturbed))
            designs.append((torch.from_numpy(ref),pd))
            scales.append(held_factors(pair,pr,yaw))
            jobs.append((group,ms,factors))
    result,(pos,peaks) = fim.simulate(batches,args.device,designs=designs,hanging=True,hold_scales=scales)
    start = 0
    for job,(group,ms,factors) in enumerate(jobs):
        pair,data,keys,_,cols,params = batches[job]
        stop = start+len(keys)*3
        ix = data['fit']['fitted_joints']
        enc = result[start:stop].reshape(3,len(keys),11000,2)-params[None,:,None,66:88][:,:,:,ix]
        np.savez(folder/f'test{group}_{ms}.npz',predicted=enc.numpy(),selected=params[:,cols].numpy(),
                 physical=pos[job*3:job*3+3].numpy(),peaks=peaks[job*3:job*3+3].numpy(),
                 keys=keys,refs=designs[job][0].numpy(),pd=designs[job][1],factors=factors,
                 scale=scales[job],center=HOLD_TESTS[group][1],delay_ms=ms)
        start = stop
    check(start==len(result),'Length mismatch')
    print('SAVED holding comparisons',len(jobs)*3,flush=True)


def hold_report():
    """Use a matched Chirp for each combination of pose, holding gains and delay."""
    import xml.etree.ElementTree as ET
    from s800_clearance import LegClearance, with_midpoints
    folder = OUT/'suspended'
    rows = []
    for group,(pair,center,pr,yaw) in enumerate(HOLD_TESTS):
        configs, points, _ = fim.baseline_anchor(pair)
        d = configs['baseline']
        m, rec = d['capture_manifest'], d['experiment']
        ix = d['fit']['fitted_joints']
        held = np.setdiff1d(np.arange(22),ix)
        asset = fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset']
        shape = LegClearance(asset,d['joint_order'],base_height=1.2)
        tree = ET.parse(asset)
        lo,hi = np.array([[float(tree.find(f".//joint[@name='{name}']/limit").get(k))
                           for k in ('lower','upper')] for name in d['joint_order']]).T
        for ms in [12]+[i for i in range(0,21,2) if i!=12]:
            with np.load(folder/f'test{group}_{ms}.npz') as z:
                y, selected, keys, factors = (z[k] for k in ('predicted','selected','keys','factors'))
                refs, pos, peaks, pd = (z[k] for k in ('refs','physical','peaks','pd'))
                check(float(z['center'])==center and int(z['delay_ms'])==ms,'Wrong control')
                np.testing.assert_array_equal(z['scale'],held_factors(pair,pr,yaw))
                np.testing.assert_array_equal(factors,fim.SCALES if ms==12 else (1.,))
            if ms==12:
                template, gains = refs,pd
                np.savetxt(folder/f'test{group}_sim_only.csv',np.column_stack([np.arange(11000)*idtd.DT,*refs]),
                           delimiter=',',fmt=['%.3f']+['%.9g']*6,
                           header='time_s,A_L_rad,A_R_rad,B_L_rad,B_R_rad,C_L_rad,C_R_rad',comments='')
            np.testing.assert_array_equal(refs,template)
            np.testing.assert_array_equal(pd,gains)
            table = [[idtd.stats(j) for j in idtd.jacobian(y,keys,selected,h)] for h in factors]
            info,coverage = (np.array([[r[k] for r in block] for block in table]) for k in (0,2))
            ratio = info/info[:,:1]
            check(np.isfinite(ratio).all(),'Invalid information')
            cost = -np.log(coverage+1e-6).sum(-1).mean(-1)
            mid = list(factors).index(1.)
            enc = pos-points['baseline'][66:88].numpy()
            np.testing.assert_allclose(enc[:,:,ix],y[:,0],atol=1e-6)
            hold = abs(enc[:,:,held]-d['des_dof_pos'].numpy()[:,held]).max((1,2))
            delta = y[:,0]-refs
            err = abs(delta).max((1,2))
            rms = np.sqrt((delta**2).mean((1,2)))
            actuator = peaks[:,:,ix].max(2)
            motion = np.maximum((actuator/actuator[0]).max(1),err/err[0])
            effort = (peaks[:,1]/rec['effort_limit'].numpy()).max(1)
            speed = (peaks[:,0]/rec['velocity_limit'].numpy()).max(1)
            margin = np.minimum(pos.min(1)-lo,hi-pos.max(1)).min(1)
            q = y+selected[None,:,None,6:8]
            perturb = np.minimum(q.min((1,2))-lo[ix],hi[ix]-q.max((1,2))).min(1)
            dense = ms==12 or group in (0,9)  # all delays of both selected configurations
            for i,case in enumerate('ABC'):
                geo = shape.check(with_midpoints(pos[i]) if dense else pos[i,::5])
                vmax = peaks[i,0].max()
                ok = (geo['passed'] and hold[i]<m['tracking_error_limit'] and
                      err[i]<m['sweep_tracking_error_limit'] and effort[i]<1 and speed[i]<1 and
                      vmax<m['measured_velocity_limit'] and min(perturb[i],margin[i])>=.01)
                if i==0:
                    baseline_ok = bool(ok)
                low = ratio[:,i].min()
                row = dict(group=group,pair=pair,center_rad=center,hold_pr=pr,hold_yaw=yaw,
                           delay_ms=ms,case=case,kp=pd[i,0],kd=pd[i,1],steps=len(factors),cost=cost[mid,i],
                           rms_rad=rms[i],peak_rad=err[i],speed_rad_s=actuator[i,0],torque_Nm=actuator[i,1],
                           peak_ratio=motion[i],held_rad=hold[i],yaw_speed=peaks[i,0,[2,8]].max(),
                           vmax=vmax,fastest=d['joint_order'][peaks[i,0].argmax()],effort=effort[i],
                           speed_fraction=speed[i],margin_rad=margin[i],perturb_margin_rad=perturb[i],
                           cross_gap_m=geo['min_gap_lower_bound_m'],ground_gap_m=geo['min_ground_gap_m'],
                           dense_geometry=dense,screened=bool(ok),baseline_ok=baseline_ok,
                           strict=bool(ok and baseline_ok and motion[i]<=1 and low>=1),minimum_info_ratio=low)
                for j,key in enumerate(fim.FIELDS):
                    row[key] = ratio[mid,i,:,j].mean()
                    for side,name in enumerate('LR'):
                        row[key+'_'+name] = ratio[mid,i,side,j]
                        row[key+'_'+name+'_deg2'] = info[mid,i,side,j]
                rows.append(row)
        print('CHECKED group',group,flush=True)
    save_rows(folder/'holding.csv',rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=STAGES+HANG_STAGES+('control','guard','guardcheck','report','geometry','guard-report'))
    parser.add_argument('--hold-groups',nargs='+',type=int,choices=range(len(HOLD_TESTS)),
                        default=range(len(HOLD_TESTS)))
    parser.add_argument('--pairs',nargs='+',choices=PAIRS,default=PAIRS)
    if parser.parse_known_args()[0].stage in HANG_STAGES:
        parser.set_defaults(pairs=tuple(HANG))
    if parser.parse_known_args()[0].stage=='hang-hold-report':
        parser.parse_args()
        hold_report()
        return
    if parser.parse_known_args()[0].stage=='hang-report':
        parser.parse_args()
        hanging_report()
        return
    if parser.parse_known_args()[0].stage=='guard-report':
        parser.parse_args()
        guarded_report()
        return
    if parser.parse_known_args()[0].stage=='geometry':
        sampled_geometry(parser.parse_args().pairs)
        return
    if parser.parse_known_args()[0].stage=='report':
        report(parser.parse_args().pairs)
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    launcher = AppLauncher(args)
    try:
        if args.stage == 'hang-hold':
            hold_replay(args)
        elif args.stage == 'hang-centers':
            pose_runs(args)
        else:
            run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
