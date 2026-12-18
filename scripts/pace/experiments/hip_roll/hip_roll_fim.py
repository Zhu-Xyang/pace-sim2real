"""Post-process HIP_ROLL fixed replays. No training, fitting or action search.

Usage: run hip_roll_fim_replay.py once per gain, then this file with --idtd
pointing at the official IDTD checkout (tested b47eed1).
"""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT

OUT = ROOT / 'docs/reports/s800_real/hip_roll_fim_20261215'
PREV = OUT.with_name('hip_roll_cross_pd_20261215')
GROUPS = ('high_kp', 'low_kp', 'high_kd')
BLOCKS = ('armature', 'viscous', 'friction', 'bias', 'delay')
NAMES = [f'{b}_{s}' for b in BLOCKS[:4] for s in ('L', 'R')]
DEG = 180 / np.pi


def save_csv(name, rows):
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def conditional(j):
    """Orthogonal residual norm squared, equal to Schur information.

    Projection avoids ridge bias with nearly collinear sensitivity columns.
    Also return the fraction of information remaining and angular similarities.
    """
    x = j.reshape(-1, j.shape[-1])
    f = x.T @ x
    scale = np.sqrt(np.diag(f))
    if not np.all(scale > 0):
        raise ValueError('Zero sensitivity, check simulation and perturbations')
    z = x / scale
    cosine = z.T @ z
    info = []
    for i, col in enumerate(z.T):
        other = np.delete(z, i, axis=1)
        err = col - other @ np.linalg.lstsq(other, col, rcond=None)[0]
        info.append((err @ err) * f[i, i])
    return f, cosine, np.array(info), np.array(info) / scale**2


def attribution(mse):
    """Change in position MSE from restoring each group, averaged over 5! orders."""
    gains = np.zeros(5)
    for i in range(5):
        for mask in range(32):
            if not mask & (1 << i):
                gains[i] += (mse[mask] - mse[mask | (1 << i)]) / (5 * math.comb(4, mask.bit_count()))
    np.testing.assert_allclose(gains.sum(), mse[0] - mse[31], atol=1e-12)
    return gains


def idtd_score(trajectories, steps):
    """Use official one-sided 8-D sensitivity, four equal time segments, alpha=1."""
    import torch
    from consysid.active.env_partitioner import EnvPartitioner, EnvPartitionConfig
    from consysid.active.fim_evaluator import FIMConfig, FIMEvaluator
    device = torch.device('cpu')
    part = EnvPartitioner(EnvPartitionConfig(num_groups=1), len(steps), device,
                          delta_vec=steps, num_candidates=len(GROUPS))
    evaluator = FIMEvaluator(part, FIMConfig(expected_horizon=trajectories.shape[0],
                            num_segments=4, schur_eps=1e-12, decoupling_power=1.), device)
    evaluator.reset()
    for frame in torch.from_numpy(trajectories).float():
        evaluator.accumulate_step(frame)
    result = evaluator.compute_fim_objective()
    return result['decoupling_per_param_c'][:, 0].numpy(), result['cost'][:, 0].numpy()


def analyze(target, tables):
    from scipy.signal import savgol_filter
    import torch
    with np.load(OUT / f'{target}.npz') as batch:
        cases = list(batch['cases'])
        q = dict(zip(cases, batch['predicted'].astype(np.float64)))
        observed = batch['observed'].astype(np.float64)
        params = dict(zip(cases, batch['params']))
        steps, t = batch['steps'], batch['time']
        assert len(q) == len(cases) and np.isfinite(batch['predicted']).all()
        assert len(t) == 4400 and np.allclose(np.diff(t), .005)
        with np.load(PREV / f'{target}.npz') as prev:
            assert np.array_equal(prev['observed'], observed)
            assert np.array_equal(batch['command'], prev['command'])
            for key in ('kp', 'kd'):
                assert np.array_equal(batch[key], prev[key])
            for i, g in enumerate(GROUPS):
                assert np.array_equal(params[g], prev['params'][i, [1,7,23,29,45,51,67,73,88]])
                tables['checks'].append(dict(target=target, source=g,
                    step1_rmse_deg=DEG*np.mean((prev['predicted'][i]-observed)**2)**.5,
                    rmse_deg=DEG*np.mean((q[g]-observed)**2)**.5,
                    trajectory_difference_deg=DEG*np.mean((q[g]-prev['predicted'][i])**2)**.5))
    config, = OUT.parent.glob(f'hip_roll_{target}_free_bias_delay_fit_*/snapshot_config.pt')
    data = torch.load(config, map_location='cpu', weights_only=True)
    assert np.array_equal(data['dof_pos'][:, [1, 7]].numpy(), observed)
    vel = data['dof_vel'][:, [1, 7]].double().numpy()
    for length in (21, 41, 61):
        a = savgol_filter(vel, length, 3, deriv=1, delta=.005, axis=0)
        tables['excitation'].append(dict(target=target, window_samples=length,
            real_speed_rms_rad_s=np.mean(vel**2)**.5, estimated_accel_rms_rad_s2=np.mean(a**2)**.5))
    # Time-major, candidate-major, [nominal, one forward perturbation per parameter].
    states = np.stack([q[key] for g in GROUPS for key in
                       [g]+[f'{g}/1/{k}/1' for k in range(8)]], axis=1)
    coverage, cost = idtd_score(states, steps)
    windows = {'full': np.ones(len(t), bool), 'outside9_13': (t < 9) | (t >= 13),
               'middle9_13': (t >= 9) & (t < 13), 'first9': t < 9}
    for s in range(4):
        windows[f'seg{s+1}'] = (t >= 5.5*s) & (t < 5.5*(s+1))
    mats = {}
    for gi, g in enumerate(GROUPS):
        base = dict(target=target, anchor=g)
        tables['idtd'].append(dict(**base, cost=cost[gi], **dict(zip(NAMES,coverage[gi]))))
        dl = q[g+'/delay/-1'] - q[g]
        dr = q[g+'/delay/1'] - q[g]
        tables['delay'].append(dict(**base, delay_ms=round(float(params[g][-1]))*5,
            minus_step_shift_deg=DEG*np.mean(dl**2)**.5, plus_step_shift_deg=DEG*np.mean(dr**2)**.5,
            minus_step_rmse_deg=DEG*np.mean((q[g]+dl-observed)**2)**.5,
            plus_step_rmse_deg=DEG*np.mean((q[g]+dr-observed)**2)**.5))
        for scale in (0.5, 1, 2):
            up, down = [np.stack([q[f'{g}/{scale}/{k}/{sign}'] for k in range(8)], axis=-1)
                        for sign in (1, -1)]
            j = (up-down)/(2*scale*steps)
            # Delay has no continuous derivative. Include a one-tick secant only for comparison.
            proxy = np.concatenate([j, ((dr-dl)/2)[..., None]], axis=-1)
            for win, mask in windows.items():
                if scale != 1 and win.startswith('seg'):
                    continue
                f, cos, info, ratio = conditional(j[mask])
                _, cos9, info9, _ = conditional(proxy[mask])
                key = f'{g}_{scale}_{win}'
                mats[key+'_F'] = f
                mats[key+'_cos'] = cos
                mats[key+'_delay_cos'] = cos9
                curvature = np.linalg.norm((up+down-2*q[g][...,None])[mask],axis=(0,1)) / np.maximum(
                    np.linalg.norm((up-down)[mask],axis=(0,1)), 1e-14)
                for k, name in enumerate(NAMES):
                    paired = np.argmax(abs(cos[k]-np.eye(8)[k]))
                    tables['information'].append(dict(**base, window=win, step_factor=scale,
                        parameter=name, raw_fii=f[k,k], schur=info[k], independent_fraction=ratio[k],
                        rms_per_step_deg=np.sqrt(f[k,k]/(2*mask.sum()))*steps[k]*DEG,
                        conditional_rms_per_step_deg=np.sqrt(info[k]/(2*mask.sum()))*steps[k]*DEG,
                        strongest_pair=NAMES[paired], pair_cosine=cos[k,paired],
                        delay_secant_cosine=cos9[k,-1], schur_with_delay_proxy=info9[k],
                        nonlinearity=curvature[k]))
        if g == target:
            continue
        pred = np.stack([q[f'{g}/swap/{k}'] for k in range(32)])
        # Mask 30 restores every group except armature. Only change the two
        # armatures relative to the target model, without resetting at boundaries.
        for name, segment in windows.items():
            own = q[target][segment] - observed[segment]
            changed = pred[30, segment] - observed[segment]
            tables['armature_test'].append(dict(**base, window=name,
                target_rmse_deg=DEG*np.mean(own**2)**.5,
                changed_rmse_deg=DEG*np.mean(changed**2)**.5,
                prediction_shift_deg=DEG*np.mean((changed-own)**2)**.5,
                delta_mse_deg2=DEG**2*np.mean(changed**2-own**2)))
        for mask_id, endpoint in [(0,g),(31,target)]:
            np.testing.assert_array_equal(params[f'{g}/swap/{mask_id}'],params[endpoint])
            tables['repeat'].append(dict(**base, mask=mask_id,
                rms_difference_deg=DEG*np.mean((pred[mask_id]-q[endpoint])**2)**.5))
        for win in ('full','outside9_13'):
            mse = ((pred[:,windows[win]]-observed[windows[win]])**2).mean(axis=(1,2))*DEG**2
            gains = attribution(mse)
            for k, block in enumerate(BLOCKS):
                tables['swaps'].append(dict(**base, window=win, block=block,
                    source_deg=mse[0]**.5, target_deg=mse[31]**.5,
                    restore_only_deg=mse[1<<k]**.5, change_only_deg=mse[31^(1<<k)]**.5,
                    shapley_mse_deg2=gains[k], share=gains[k]/(mse[0]-mse[31])))
            for k, loss in enumerate(mse):
                tables['combinations'].append(dict(**base, window=win, mask=k, rmse_deg=loss**.5))
    np.savez_compressed(OUT/f'{target}_matrices.npz', axes=NAMES, **mats)


def repeat_check():
    """Report numerical spread only, not independent physical measurements."""
    rows = []
    with np.load(OUT/'high_kp_repeats.npz') as d:
        keys, y, t = d['cases'], d['observed'], d['time']
        pred, p = d['predicted'].astype(float), d['params']
        for name, mask in [('source',0), *zip(BLOCKS,[1,2,4,8,16]), ('target',31)]:
            ids = np.flatnonzero(keys == f'low_kp/swap/{mask}')
            assert len(ids) == 6 and np.all(p[ids] == p[ids[0]])
            for win, keep in [('full',t>=0), ('outside9_13',(t<9)|(t>=13)), ('first9',t<9)]:
                e = pred[ids][:,keep] - y[keep]
                rms = DEG*np.mean(e**2, axis=(1,2))**.5
                rows.append(dict(window=win, restored=name, min_deg=rms.min(),
                                 median_deg=np.median(rms), max_deg=rms.max()))
    save_csv('repeat_check', rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--idtd', type=Path, default=ROOT.parent/'IDTD')
    args = parser.parse_args()
    sys.path.insert(0, str(args.idtd.resolve()))
    tables = {k: [] for k in ('information','delay','checks','idtd','repeat','swaps','combinations',
                              'armature_test','excitation')}
    for target in GROUPS:
        analyze(target, tables)
    for name, rows in tables.items():
        save_csv(name, rows)
    if (OUT/'high_kp_repeats.npz').exists():
        repeat_check()


if __name__ == '__main__':
    main()
