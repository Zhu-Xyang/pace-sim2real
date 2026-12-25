"""Matched pre/post Chirp replay and local FIM. No training or parameter search."""
import argparse
import csv

import numpy as np

import t800pro_fim as fim

ROOT = fim.REPORT/'maintenance_20261223'
GROUPS = {'shoulders': ('shoulder_roll','shoulder_yaw'), 'hips': ('hip_pitch','hip_roll')}
MODES = {'pre':'baseline','post':'post'}


def paired_replay(pairs, device):
    results = {}
    for pair in pairs:
        results['pre/'+pair] = fim.baseline_anchor(pair)
        results['post/'+pair] = fim.maintenance_anchor(pair)

    def substitutions(name, points, cols):
        period, pair = name.split('/')
        other = results[('pre' if period == 'post' else 'post')+'/'+pair]
        p = next(iter(points.values()))
        q = next(iter(other[1].values()))
        extras = {'other': q}
        for key, indices in [('other_same_lag',cols), ('other_lag_only',[88]),
                             ('other_bias',cols[6:]), ('zero_bias',cols[6:]),
                             ('other_armature',cols[:2]), ('other_viscous',cols[2:4]),
                             ('other_friction',cols[4:6]), ('other_drag',cols[2:6])]:
            v = p.clone()
            v[indices] = 0 if key == 'zero_bias' else q[indices]
            extras[key] = v
        return extras

    fim.replay(results.keys(), device, substitutions, results.__getitem__)


def compare(root, pairs):
    def read(period, table):
        with (root/period/(table+'.csv')).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))

    def save(name, rows):
        with (root/(name+'.csv')).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    replay, change, robustness = [], [], []
    for pair in pairs:
        sides = {}
        for period, key in MODES.items():
            anchor, = [r for r in read(period,'anchors') if r['joint']==pair]
            columns = [r for r in read(period,'columns') if r['joint']==pair]
            load = fim.baseline_anchor if period == 'pre' else fim.maintenance_anchor
            config = load(pair)[0][key]
            ix = config['fit']['fitted_joints']
            measured = np.stack([config[k][:,ix].numpy() for k in ('dof_pos','dof_vel','dof_torque')])
            same = (np.diff(measured,axis=1)==0).all(axis=0)
            moving = np.abs(measured[1,:-1])>.3
            moving[:500] = False
            moving[10500:] = False
            repeats = same & moving
            # Re-score fixed predictions only. Exclude both samples plus 20 ms on either side.
            keep = [np.convolve(np.r_[r,0], np.ones(22), 'full')[10:11010]==0 for r in repeats.T]
            with np.load(root/period/(pair+'.npz')) as data:
                case = dict(zip(data['cases'],np.degrees(data['predicted'].astype(float))))
                params = dict(zip(data['cases'],data['selected']))
                truth = np.degrees(data['observed'].astype(float))
                with np.load(root/('pre' if period=='post' else 'post')/(pair+'.npz')) as opposite:
                    fim.check(np.array_equal(params['other'],opposite['selected'][0]), 'Cross replay mismatch')
                for name in [key]+[s for s in case if s.startswith('other') or s=='zero_bias']:
                    err = case[name]-truth
                    for i,side in enumerate('LR'):
                        robustness.append(dict(joint=pair,record=period,side=side,params='own' if name==key else name,
                                               repeats=int(repeats[:,i].sum()),excluded=int((~keep[i]).sum()),
                                               full_deg=fim.rms(err[:,i]),masked_deg=fim.rms(err[keep[i],i])))
                    replay.append(dict(joint=pair,record=period,params='own' if name==key else name,
                                       lag_ms=round(params[name][-1])*2,
                                       L_deg=fim.rms(err[:,0]), R_deg=fim.rms(err[:,1]), pair_deg=fim.rms(err),
                                       dL_deg=fim.rms((case[name]-case[key])[:,0]),
                                       dR_deg=fim.rms((case[name]-case[key])[:,1])))
            for col in fim.COLS:
                rows = [r for r in columns if r['parameter']==col]
                unit, = [r for r in rows if float(r['step_factor'])==1]
                responses = [float(r['conditional_deg']) for r in rows]
                sides[period,col] = dict(value=float(anchor[col]), independent_deg=float(unit['conditional_deg']),
                                         min_deg=min(responses),max_deg=max(responses),
                                         info=float(unit['conditional_info']),direction=unit['direction'],
                                         closest=unit['closest'],cosine=float(unit['cosine']))
        for col in fim.COLS:
            a,b = sides['pre',col],sides['post',col]
            delta = b['value']-a['value']
            out = dict(joint=pair,side=col[-1],parameter=col[:-2],pre=a['value'],post=b['value'],
                       delta=delta,delta_pct=100*delta/a['value'] if a['value'] and not col.startswith('bias') else '')
            for k in list(a)[1:]:
                out['pre_'+k],out['post_'+k]=a[k],b[k]
            change.append(out)
    save('cross_replay',replay)
    save('parameters_fim',change)
    save('repeat_check',robustness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=list(GROUPS), default='shoulders')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay',action='store_true')
    mode.add_argument('--analyze',action='store_true')
    import sys
    if '--analyze' in sys.argv:
        args = parser.parse_args()
        root = ROOT/args.group
        fim.PAIRS = GROUPS[args.group]
        for period, name in MODES.items():
            fim.OUT, fim.MODES = root/period, {name:''}
            fim.analyze()
        compare(root, fim.PAIRS)
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    fim.OUT = ROOT/args.group
    launcher = AppLauncher(args)
    try:
        paired_replay(GROUPS[args.group], args.device)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close(skip_cleanup=False)


if __name__ == '__main__':
    main()
