"""Offline, fixed or jointly optimized PD, mirrored Hip Yaw reference search. No fitting or hardware I/O."""
import argparse
import json
from pathlib import Path

import numpy as np

import t800pro_fim as fim
from t800pro_fim import check

PAIR = 'hip_yaw'
OUT = fim.REPORT / 'idtd_hip_yaw'
DT, N, REST = .002, 10000, 500
K = 11
FIXED_OUT = OUT
FIXED_PD = (25., 1.)
LOW = np.array([15., .5])
HIGH = np.array([50., 2.])


def budget(x):
    x = np.asarray(x, dtype=np.float64)
    speed = np.diff(x, axis=-1)/DT
    acc = np.diff(speed, axis=-1)/DT
    return np.stack([*(abs(z).max(-1) for z in (x, speed, acc)),
                     *(np.sqrt((z*z).mean(-1)) for z in (x, speed))], axis=-1)


def waves(knots, base):
    from scipy.interpolate import PchipInterpolator
    t = np.arange(N)*DT
    curve = PchipInterpolator(np.linspace(0, 20, K), knots, axis=-1)
    freq, amplitude = curve(t).transpose(1, 0, 2)
    check(freq.min() >= .1-1e-10 and freq.max() <= 2+1e-10, 'Carrier out of bounds')
    phase = 2*np.pi*(curve.antiderivative()(t)[:, 0])
    gate = .5-.5*np.cos(np.pi*np.minimum(t, t[-1]-t).clip(0, 2)/2)
    x = np.pad(amplitude*gate*np.sin(phase), ((0, 0), (REST, REST)))
    limit = budget(base)
    scale = np.minimum(1., (limit/budget(x)).min(-1))*.999
    x = (x*scale[:, None]).astype(np.float32)
    check(np.isfinite(x).all() and (budget(x) <= limit+1e-6).all(), 'Budget exceeded')
    return x, scale


def population(size, seed, parents=None):
    """Explore speed contrasts and changing amplitude at fixed duration."""
    rng = np.random.default_rng(seed)
    z = np.empty((size, 2, K))
    for i, row in enumerate(z):
        if parents is not None and i % 8:
            a, b = parents[rng.integers(len(parents), size=2)]
            w = rng.uniform(0., .45)
            row[:] = (1-w)*a+w*b
            row += rng.normal(size=row.shape)*rng.choice([.04,.12,.24])*np.array([[1.9],[.22]])
        else:
            f = rng.choice([.1,.22,.38,.6,1.55,1.78,1.9,2.], K)
            if i % 4 == 0:
                f = rng.uniform(.1,2.,K)
            if i % 4 == 1:
                f = np.repeat(f[:6],2)[:K]
            if i % 4 == 2:
                f = np.where(np.arange(K)%2, rng.uniform(1.75,2.,K), rng.uniform(.1,.4,K))
            row[0] = f
            row[1] = rng.uniform(.07,.28,K) if i%3==0 else np.where(f>1.,.28,rng.uniform(.07,.28,K))
        row[0] = row[0].clip(.1,2.)
        row[1] = row[1].clip(.035,.28)
        row[0,0], row[0,-1] = .1, 2.
    return z


def sample(args):
    import torch
    configs, points, scores = fim.baseline_anchor(PAIR)
    data = configs['baseline']
    ix = data['fit']['fitted_joints']
    rec = data['experiment']
    check(data['winner_generation']==102 and rec['kp'][ix].tolist()==[25.,25.]
          and rec['kd'][ix].tolist()==[1.,1.] and round(points['baseline'][-1].item())==2,
          'Unexpected baseline')
    reference = data['des_dof_pos'][:,ix].numpy()
    base = reference[:,0]
    check(np.allclose(reference[:,1],-base) and np.isclose(abs(base).max(),.28,atol=1e-5), 'Mirror mismatch')
    z = np.load(OUT/(args.round+'.npy'))
    x, scales = waves(z,base)
    cmd = torch.from_numpy(np.concatenate([reference[None],np.stack((x,-x),axis=-1)]))
    gains = None
    if args.joint:
        gains = np.load(OUT/(args.round+'_pd.npy'))
        check(np.array_equal(gains[:2], [FIXED_PD, FIXED_PD]) and
              (LOW <= gains).all() and (gains <= HIGH).all(), 'Unexpected PD')
        with np.load(FIXED_OUT/'validation.npz') as old:
            np.testing.assert_array_equal(cmd[:2].numpy(), old['commands'][[0, 6]])
    keys, params, cols = fim.design(configs,points)
    factors = fim.SCALES if args.round == "validation" else (1.,)
    take = [k for k,key in enumerate(keys) if key=='baseline' or
            (len(key.split('/'))==4 and float(key.split('/')[2]) in factors)]
    keys, params = [keys[k] for k in take], params[take]
    batch = (PAIR,data,keys,scores,cols,params)
    print('Candidate count, cases each',len(cmd),len(keys),flush=True)
    y,(physical,peaks) = fim.simulate([batch],args.device,cmd,gains)
    y = y.view(len(cmd),len(keys),len(base),2)-params[None,:,None,66:88][:,:,:,ix]
    error = np.degrees((y[0,0].double()-data['dof_pos'][:,ix]).square().mean().sqrt().item())
    print('Baseline RMSE',error,'expected',scores['baseline'],flush=True)
    check(abs(error-scores['baseline'])<.0001, 'Failed to reproduce baseline')
    np.savez(OUT/(args.round+'.npz'), commands=cmd.numpy(), cases=keys, ix=ix, scales=scales, knots=z,
             pd=gains if args.joint else np.tile(FIXED_PD,(len(cmd),1)),
             selected=params[:,cols].numpy(), predicted=y.numpy(), physical=physical.numpy(),
             peaks=peaks.numpy(), names=data['joint_order'], error=error, factors=factors)
    print('Saved',args.round,flush=True)


def jacobian(y, keys, params, h):
    """Step 5.1 central or feasible one-sided finite differences. Shape: batch, side, time, parameter."""
    params = dict(zip(keys, params.astype(float)))
    for trace in y:
        q = dict(zip(keys, np.degrees(trace.astype(float))))
        j, _ = fim.sensitivity(q, params, 'baseline', h)
        yield np.stack([fim.side_jacobian(j, side) for side in (0, 1)])


def stats(j):
    seg = j.reshape(2,4,-1,4)
    f = seg.swapaxes(-1,-2) @ seg / seg.shape[-2]
    schur = 1/np.linalg.inv(f+1e-12*np.eye(4)).diagonal(axis1=-1,axis2=-2)
    coverage = (schur/np.maximum(1e-12,f.diagonal(axis1=-1,axis2=-2))).max(1)
    full = f.mean(1)
    info = 1/np.linalg.inv(full).diagonal(axis1=-1,axis2=-2)
    cos = full[:,1,2]/np.sqrt(full[:,1,1]*full[:,2,2])
    return info, cos, coverage


def evaluate(path):
    with np.load(path) as data:
        y, cmd, ix = data['predicted'], data['commands'], data['ix']
        table = []
        for h in data['factors']:
            table.append([stats(j) for j in jacobian(y,data['cases'],data['selected'],h)])
        info, cos, coverage = [np.array([[r[k] for r in block] for block in table]) for k in range(3)]
        peaks = data['peaks'][:,:,ix].max(-1)
        e = abs(y[:,0]-cmd).max((1,2))
        mid = list(data['factors']).index(1.)
        ratio = info/info[:,:1]
        cost = -np.log(coverage+1e-6).sum(-1).mean(-1)
        # A hybrid criterion: IDTD coverage plus full-trajectory information
        # for both target parameters, with penalties for losses elsewhere.
        score = (cost[:,:1]-cost)*.25 + np.log(ratio[:,:,:,1:3]).mean((2,3))
        score += np.minimum(0,np.log(ratio[:,:,:,[0,3]])).sum((2,3))*.5
        score += .5*np.log(ratio[:,:,:,1:3]).min((2,3))
        check(np.isfinite(score).all() and np.isfinite(peaks).all(), 'Invalid sensitivities')
        avg = score.mean(0)
        prefix = Path(path).with_suffix('')
        np.savez(str(prefix)+'_stats.npz',info=info,cos=cos,coverage=coverage,cost=cost,
                 ratio=ratio,score=score,peaks=peaks,error=e,budgets=budget(cmd[:,:,0]),factors=data['factors'])
        order = np.argsort(-avg)
        for i in dict.fromkeys([0,cost[mid].argmin(),ratio[mid,:,:,1:3].min((1,2)).argmax(),*order[:8]]):
            print(i,'score %.3f cost %.3f'%(avg[i],cost[mid,i]),'ratios',
                  np.round(ratio[mid,i].mean(0)*100,1),'cos',cos[mid,i].round(3),
                  'peaks',peaks[i].round(3),'err',round(float(e[i]),4))
        print('best per metric',ratio[mid].mean(1).max(0))
        parentids = [k for k in order if k>0][:10]
        np.save(str(prefix)+'_parents.npy',data['knots'][np.array(parentids)-1])


def refine():
    """Third generation: local refinement and contrasting fast/slow blocks."""
    rng = np.random.default_rng(333)
    elite = np.concatenate([np.load(OUT/'search1_parents.npy')[:1],np.load(OUT/'search2_parents.npy')[:6]])
    z = population(160, 333, elite[[0,0,1,1,2,3,4,5,6]])
    for i,row in enumerate(z):
        if i % 2 == 0:
            row[:] = elite[rng.choice([0,1,2,3])]
            row[0,1:-1] = np.clip(row[0,1:-1] + rng.normal(0,.075,K-2), .1,2.)
            row[1] = np.clip(row[1] + rng.normal(0,.012,K), .035,.28)
        elif i % 3:
            fast = np.zeros(K,dtype=bool)
            fast[:rng.choice([3,4,5])] = True
            fast[-rng.choice([3,4,5]):] = True
            row[0] = np.where(fast,rng.uniform(1.5,1.86,K),rng.uniform(.1,.52,K))
            row[0,0], row[0,-1] = .1,2.
            row[1] = np.where(fast,.28,rng.uniform(.06,.20,K))
    np.save(OUT/'search3.npy',z)


def shortlist():
    """Validate hybrid and pure coverage winners, not only a single attractive search score."""
    entries = []
    for r in ['search1','search2','search3']:
        s = np.load(OUT/(r+'_stats.npz'))
        z = np.load(OUT/(r+'.npy'))
        for i in range(1,len(z)+1):
            ratio = s['ratio'][0,i]
            entries.append((r,i,z[i-1],s['score'][0,i],s['cost'][0,i],
                            ratio[:,1:3].min(),ratio[:,[0,3]].min()))
    selected = {}
    for measure,k in [(lambda a:a[3],10),(lambda a:-a[4],3),(lambda a:a[5],4),
                      (lambda a:a[5] if a[6]>=1 else 0.,3)]:
        for r,i,z,*_ in sorted(entries,key=measure,reverse=True)[:k]:
            selected[f'{r}_{i}'] = z
    np.save(OUT/'validation.npy', np.stack(list(selected.values())))
    (OUT/'validation.json').write_text(json.dumps(list(selected)))


def verify_coverage(jacs, checkout):
    """Feed Step 5.1 normalized Jacobians to the official segmented coverage evaluator."""
    import sys
    import torch
    sys.path.insert(0,str(checkout))
    from consysid.active.env_partitioner import EnvPartitioner, EnvPartitionConfig
    from consysid.active.fim_evaluator import FIMConfig, FIMEvaluator
    count, sides, frames, dim = jacs.shape
    cpu = torch.device('cpu')
    part = EnvPartitioner(EnvPartitionConfig(num_groups=sides),dim,cpu,delta_vec=np.ones(dim),
                          num_candidates=count)
    evaluator = FIMEvaluator(part,FIMConfig(expected_horizon=frames,num_segments=4,
                                           schur_eps=1e-12,decoupling_power=1.),cpu)
    evaluator.reset()
    # The official API takes (main-aux)/delta. Use a zero main state
    # and -J as aux so the evaluator receives our exact two-sided secants.
    states = np.zeros((frames,count,sides,dim+1,1),np.float32)
    states[:,:,:,1:,0] = -jacs.transpose(2,0,1,3)
    for frame in torch.from_numpy(states.reshape(frames,-1,1)):
        evaluator.accumulate_step(frame)
    actual = evaluator.compute_fim_objective()['decoupling_per_param_c'].numpy()
    expected = np.stack([stats(j)[2] for j in jacs])
    np.testing.assert_allclose(actual,expected,rtol=.001,atol=.00002)
    return float(abs(actual-expected).max())


def compare(checkout, joint=False):
    """Cross-check scoring, general numerical stability and nominal motion envelopes."""
    from s800_clearance import LegClearance, with_midpoints
    with np.load(OUT/'validation.npz') as b, np.load(OUT/'validation_stats.npz') as res:
        labels = ['chirp']+json.loads((OUT/'validation.json').read_text())
        mid = list(res['factors']).index(1.)
        ratio = res['ratio']
        cost = res['cost']
        mean = ratio[mid].mean(1)
        check(len(labels) == len(mean) and np.array_equal(res['factors'],fim.SCALES),
              'Expected an independent five-step validation batch')
        jacs = np.stack(list(jacobian(b['predicted'],b['cases'],b['selected'],1.)))
        distance = verify_coverage(jacs,checkout)
        print('IDTD max absolute deviation',distance)
        for k in range(len(labels)):
            print(k,labels[k],round(cost[mid,k],3),np.round(mean[k]*100,2),
                  'worst',np.round(ratio[:,k].min((0,1))*100,2))
        if joint:
            winner = choose_joint(res)
            selected = (0, 1, winner)
            with np.load(FIXED_OUT/'validation_stats.npz') as old:
                np.testing.assert_allclose(res['info'][:, :2],
                                           old['info'][:, [0,6]], rtol=.003)
            np.testing.assert_array_equal(b['commands'][winner], b['commands'][winner+1])
            np.testing.assert_array_equal(b['commands'][1], b['commands'][winner+2])
            np.testing.assert_array_equal(b['pd'][winner], b['pd'][winner+2])
            check(np.allclose(b['pd'][winner+1], FIXED_PD), 'Unexpected gain swap')
            print('Joint winner', labels[winner], b['pd'][winner])
        else:
            feasible = (ratio.min((0,2,3)) >= 1.)
            feasible[0] = False
            check(feasible.any(),'No candidate preserves all information. Inspect tradeoffs.')
            winner = np.argmax(np.where(feasible,res['score'].mean(0),-np.inf))
            pure = cost[mid].argmin()
            print('balanced, coverage only',winner,pure)
            selected = (0, pure, winner)
        shape = LegClearance(fim.ROOT/'assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf',b['names'])
        detail = {}
        data = fim.baseline_anchor(PAIR)[0]['baseline']
        ix = b['ix']
        held = np.setdiff1d(np.arange(22),ix)
        refs = data['des_dof_pos'].numpy()
        prior = fim.baseline_anchor(PAIR)[1]['baseline'][66:88].numpy()
        for i in selected:
            physical = b['physical'][i]
            geo = shape.check(with_midpoints(physical))
            pa = b['peaks'][i]
            enc = physical-prior
            np.testing.assert_allclose(enc[:,ix],b['predicted'][i,0],atol=1e-7)
            detail[labels[i]] = dict(index=int(i),geometry=geo,
                max_held_error=float(abs(enc[:,held]-refs[:,held]).max()),
                max_error=float(res['error'][i]),peak_speed=float(res['peaks'][i,0]),
                peak_torque=float(res['peaks'][i,1]),
                max_effort_fraction=float((pa[1]/data['experiment']['effort_limit'].numpy()).max()),
                max_speed_fraction=float((pa[0]/data['experiment']['velocity_limit'].numpy()).max()),
                command_budget=res['budgets'][i].tolist(),
                ratio_by_side=ratio[mid,i].tolist(),mean_ratio=mean[i].tolist(),
                min_ratio=ratio[:,i].min((0,1)).tolist(),cost=float(cost[mid,i]),
                correlation=res['cos'][mid,i].tolist())
            if joint:
                err = enc[:,ix]-b['commands'][i]
                detail[labels[i]].update(pd=b['pd'][i].tolist(),
                    rms_tracking_error=float(np.sqrt(np.mean(err**2))),
                    rms_encoder_motion=float(np.sqrt(np.mean(enc[:, ix]**2))),
                    relative_to_fixed=(ratio[mid,i]/ratio[mid,1]).mean(0).tolist(),
                    worst_vs_fixed=(ratio[:,i]/ratio[:,1]).min((0,1)).tolist())
            print(i,detail[labels[i]])
        report = dict(official_difference=distance,balanced=labels[winner],
                      cases=detail,baseline_deg=float(b['error']))
        if joint:
            report['control_indices'] = {'new_wave_original_pd':winner+1,'fixed_wave_new_pd':winner+2}
            report['survived'] = sum(1 for r in joint_pool(3) if r['motion']<=1 and r['worst']>=1)
        else:
            report['pure'] = labels[pure]
        for item in detail.values():
            check(item['geometry']['passed'] and item['max_effort_fraction'] < 1
                  and item['max_speed_fraction'] < 1, 'Nominal motion outside geometry or drive limits')
        (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
        export = np.column_stack((np.arange(2*REST+N)*DT, *b['commands'][list(selected)]))
        header = 'time_s,chirp_L_rad,chirp_R_rad,coverage_L_rad,coverage_R_rad,balanced_L_rad,balanced_R_rad'
        if joint:
            header = header.replace('coverage','fixed_IDTD').replace('balanced','joint_IDTD')
        np.savetxt(OUT/'references_sim_only.csv',export,delimiter=',',fmt=['%.3f']+['%.9g']*6,
                   header=header,
                   comments='')


def prepare(stage):
    if stage == 'search1':
        np.save(OUT/'search1.npy', population(112, 331))
    elif stage == 'search2':
        elite = np.load(OUT/'search1_parents.npy')
        np.save(OUT/'search2.npy', population(160, 332, elite[[0,0,0,0,1,1,2,3]]))
    elif stage == 'search3':
        refine()
    else:
        shortlist()


def motion_ratio(stats):
    """Worst nominal speed, torque or encoder tracking error relative to Chirp."""
    peaks, error = stats['peaks'], stats['error']
    return np.maximum((peaks/peaks[0]).max(1),error/error[0])


def joint_pool(rounds):
    records = []
    for r in range(1, rounds+1):
        stage = f'search{r}'
        z = np.load(OUT/(stage+'.npy'))
        pd = np.load(OUT/(stage+'_pd.npy'))
        with np.load(OUT/(stage+'_stats.npz')) as s:
            motion = motion_ratio(s)
            ratio = s['ratio'][0]
            for i, score in enumerate(s['score'][0]):
                if i < 2:
                    continue  # Chirp and fixed-PD IDTD are controls
                records.append(dict(label=f'{stage}_{i-1}', z=z[i-1], pd=pd[i],
                                    score=float(score), motion=motion[i],
                                    worst=ratio[i].min(), target=ratio[i,:,1:3].min()))
    return records


def next_joint(stage):
    if stage == 'validation':
        return select_joint()
    second = stage == 'search2'
    pool = joint_pool(1 if second else 2)
    # Explore around viable solutions and high-information designs close to the envelope.
    viable = [p for p in pool if p['motion'] <= 1 and p['worst'] >= 1]
    ranked = sorted(viable, key=lambda p:p['score'], reverse=True)
    near = sorted(pool, key=lambda p:p['score'] - 5*max(0.,p['motion']-1), reverse=True)
    check(ranked, 'No feasible seed')
    rng = np.random.default_rng(432 if second else 433)
    z, pd = [], []
    for i in range(144):
        seed = rng.choice(near[:12] if i%4==0 else ranked[:6])
        row = seed['z'].copy()
        if second or i%6 == 0:
            if i%3:
                # Include promising low-gain waveforms, scaling their amplitude to limit tracking error.
                row = near[rng.integers(12)]['z'].copy()
            kp = rng.uniform(15,25)
            kd = rng.uniform(.5,.95)
            row[1] *= np.interp(kp,[15,20,25],[.72,.87,1.])*rng.uniform(.92,1.04)
            noise = .06
        else:
            kp, kd = seed['pd'] + rng.normal(size=2)*[1.,.065]
            noise = rng.uniform(.015,.065)
            row[1] *= rng.uniform(.96,1.035)
        row[0,1:-1] = np.clip(row[0,1:-1]+rng.normal(0,noise,K-2),.1,2.)
        row[1] = np.clip(row[1]+rng.normal(0,noise*.13,K),.035,.28)
        z.append(row)
        pd.append(np.clip([round(kp,1),round(kd,2)],LOW,HIGH))
    return np.array(z), np.array(pd)


def select_joint():
    """Recheck finalists with both gain swaps to isolate waveform and PD effects."""
    pool = [p for p in joint_pool(3) if p['motion'] <= 1 and p['worst'] >= 1]
    check(pool, 'No joint candidate fits the baseline envelope')
    winners = sorted(pool, key=lambda r:r['score'], reverse=True)[:10]
    fixed = np.load(FIXED_OUT/'validation.npy')[5]
    cells = [('fixed_idtd',fixed,FIXED_PD)]
    for p in winners:
        cells.extend([(p['label'],p['z'],p['pd']),
                      (p['label']+'_fixed_pd',p['z'],FIXED_PD),
                      (p['label']+'_fixed_wave',fixed,p['pd'])])
    (OUT/'validation.json').write_text(json.dumps([x[0] for x in cells]))
    return np.stack([x[1] for x in cells[1:]]),np.stack([x[2] for x in cells[1:]])


def choose_joint(res):
    ratio = res['ratio']
    indices = np.arange(2,ratio.shape[1],3)
    ok = (ratio.min((0,2,3)) >= 1.) & (motion_ratio(res) <= 1.)
    feasible = indices[ok[indices]]
    check(len(feasible), 'No joint candidate passed all five steps')
    return int(feasible[res['score'].mean(0)[feasible].argmax()])


def prepare_joint(stage):
    """Keep row zero (Chirp) and row one (previous recommendation) unchanged."""
    with np.load(FIXED_OUT/'validation.npz') as fixed:
        labels = json.loads((FIXED_OUT/'validation.json').read_text())
        check(labels[5] == 'search3_35', 'Missing previous winner')
        anchor = fixed['knots'][5]
        if stage == 'search1':
            # Paired grid over the prior solution and three different waveforms.
            grid = np.array([(p,d) for p in (15,20,24,30,40,50)
                             for d in (.5,.7,.9,1.1,1.5,2.)])
            knots = np.repeat(fixed['knots'][[5,0,3,10]], len(grid), axis=0)
            pd = np.tile(grid,(4,1))
        else:
            knots, pd = next_joint(stage)
    np.save(OUT/(stage+'.npy'), np.concatenate((anchor[None],knots)))
    np.save(OUT/(stage+'_pd.npy'), np.vstack((FIXED_PD,FIXED_PD,pd)).astype(np.float32))


def main():
    global OUT
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', choices=['search1', 'search2', 'search3', 'validation'])
    parser.add_argument('--evaluate', action='store_true', help='Reuse cached Isaac trajectories')
    parser.add_argument('--idtd', type=Path, default=fim.ROOT.parent/'IDTD')
    parser.add_argument('--joint', action='store_true', help='Joint Hip Yaw gain and reference design')
    if '--joint' in sys.argv:
        OUT = FIXED_OUT/'joint'
    OUT.mkdir(exist_ok=True, parents=True)
    if '--evaluate' in sys.argv:
        args = parser.parse_args()
        evaluate(OUT/(args.round+'.npz'))
        if args.round == 'validation':
            compare(args.idtd,args.joint)
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    (prepare_joint if args.joint else prepare)(args.round)
    args.kit_args = pace_kit_args(args.kit_args)
    launcher = AppLauncher(args)
    try:
        sample(args)
        evaluate(OUT/(args.round+'.npz'))
        if args.round == 'validation':
            compare(args.idtd,args.joint)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
