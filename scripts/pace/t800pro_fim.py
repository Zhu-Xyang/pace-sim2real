"""T800 Pro 500 Hz offline identification audit. No fitting or hardware IO.

Use --replay PAIR --headless (Isaac Lab) once per recording, then --analyze
(CPU) for the original generation-150 bias comparison. For Step 5.1 use
--baseline --replay all --headless, then --baseline --analyze. The latter
uses the best observed generation in each of the eleven baseline runs.
--wide uses the completed Ankle Pitch Wide run separately. Per-side FIMs
use only the corresponding encoder. Joint matrices audit cross-side effects.
"""
import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'docs/reports/t800pro_real'
RUNS = ROOT / 'logs/pace/t800pro_real_20261220'
OUT = REPORT / 'fim_step5'
PAIRS = ('knee_pitch_wide', 'shoulder_yaw', 'elbow_pitch')
MODES = {'fixed_0': '_bias0_150', 'limit_0.1': '', 'limit_0.2': '_bias02_150'}
BASELINE = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee_pitch', 'ankle_pitch', 'ankle_roll',
            'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch', 'elbow_yaw')
FIELDS = ('armature', 'viscous', 'friction', 'bias')
COLS = [f'{k}_{s}' for k in FIELDS for s in 'LR']
UNITS = np.repeat([.002, .05, .05, .01], 2)
SCALES = (.25, .5, 1., 2., 4.)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def baseline_anchor(pair):
    """Select the full historical winner, never pair a last-generation trajectory with it."""
    import torch
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True)

    (folder, info), = [(folder, row) for folder in (REPORT, REPORT/'20261221')
                    for row in json.loads((folder/'audited.json').read_text()) if row['key'] == pair]
    best = info['best']
    generation = int(best['generation'])
    source = folder / info['folder'] / f'best_iteration_{generation}_params.pt'
    p = load(source)
    data = load(ROOT/info['run']/'config.pt')
    fit, rec, names = data['fit'], data['experiment'], data['joint_order']
    ix = fit['fitted_joints']
    check(len(names) == 22 and len(ix) == 2 and [names[i] for i in ix] == info['names']
          and all(pair.upper() in names[i] for i in ix), 'Wrong fitted joints')
    check(not fit['partial_diagnostic'] and fit['hand_configuration'] == 'no_hands'
          and fit['delay_mode'] == 'torque' and fit['fix_delay'] is fit['fix_bias'] is None
          and rec['runtime_simulation'] is False and len(data['time']) == 11000
          and all(fit['timing'][k] == .002 for k in ('physics_dt','sample_dt','pd_dt')),
          'Unexpected baseline protocol')
    check(p.shape == (89,) and torch.isfinite(p).all()
          and torch.all(p >= data['bounds'][:, 0]) and torch.all(p <= data['bounds'][:, 1]),
          'Invalid parameters')
    v = p[[22*k+i for k in range(4) for i in ix] + [88]]
    check(np.array_equal(v.numpy(), [best[k] for k in COLS+['delay_steps']]), 'Wrong winner')
    raw = ROOT/'data/t800pro_real'/Path(fit['data_file']).parent.name/(pair+'.pt')
    check(hashlib.sha256(raw.read_bytes()).hexdigest() == info['input_sha256'], 'Changed recording')
    recorded = load(raw)
    check(all(torch.equal(recorded[k], data[k]) for k in ('time','dof_pos','des_dof_pos'))
          and all(torch.equal(recorded['experiment'][k], rec[k]) for k in ('kp','kd')),
          'Recording differs from fit')
    data['winner_generation'] = generation
    return {'baseline': data}, {'baseline': p}, {'baseline': best['rmse_deg']}


def wide_anchor(pair):
    """Check the widened search against the identical original recording."""
    import torch
    def load(name):
        return torch.load(folder / name, map_location='cpu', weights_only=True)

    folder, = [f.parent for f in (ROOT / 'logs/pace/t800pro_real_20261221' / (pair + '_wide'))
               .glob('*/mean_199.pt') if (f.parent / 'last_best_params.pt').is_file()]
    data, best = load('config.pt'), load('best_checkpoint.pt')
    base = baseline_anchor(pair)[0]['baseline']
    for key in ('time', 'dof_pos', 'des_dof_pos'):
        check(torch.equal(data[key], base[key]), 'Changed data: ' + key)
    for key in ('kp', 'kd'):
        check(torch.equal(data['experiment'][key], base['experiment'][key]), 'Changed PD')
    for key in ('timing', 'fix_bias', 'fix_delay', 'seed', 'delay_mode', 'fitted_joints', 'hand_configuration'):
        check(data['fit'][key] == base['fit'][key], 'Changed fit: ' + key)
    ix = data['fit']['fitted_joints']
    bounds = base['bounds'].clone()
    bounds[[22+i for i in ix], 1] = 2.
    bounds[[44+i for i in ix], 1] = 3.2
    check(torch.equal(bounds, data['bounds']), 'Unexpected wide bounds')
    p = best['params']
    check(torch.equal(p, load('best_params.pt')) and torch.equal(best['trajectory'], load('best_trajectory.pt')),
          'Mismatched winning pair')
    delta = best['trajectory'].double() - p[66:88] - data['dof_pos']
    check(np.isclose(delta[:, ix].square().sum(1).mean().item(), best['score'], rtol=1e-4),
          'Wide score mismatch')
    data['winner_generation'] = best['generation']
    return {'wide': data}, {'wide': p}, {'wide': np.degrees(np.sqrt(best['score']/2))}


def maintenance_anchor(pair):
    """Completed post-repair Chirp A fits paired with the same pre-repair inputs."""
    import torch
    jobs = {'shoulder_roll':'01', 'shoulder_yaw':'02', 'hip_pitch':'03', 'hip_roll':'04'}
    job = f"chirp/{jobs[pair]}_{pair}"
    raw = ROOT / 'data/t800pro_real/20261223'
    log = (raw / (job+'.log')).read_text(errors='replace')
    check('CMA-ES optimization finished' in log and
          [int(line.split()[-1]) for line in log.splitlines()
           if line.startswith('CMA-ES optimizer iteration:')] == list(range(1,201)), 'Incomplete fit')
    folder, = [p.parent for p in (ROOT/'logs/pace/t800pro_real_20261223'/job).glob('*/mean_199.pt')
               if p.stat().st_mtime >= (raw/(job+'.start')).stat().st_mtime]
    def load(name):
        return torch.load(folder/name, map_location='cpu', weights_only=True)
    data, best = load('config.pt'), load('best_checkpoint.pt')
    src = raw / (job+'.pt')
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    check(f'{digest}  {job}.pt' in (raw/'inputs.sha256').read_text().splitlines(), 'Input hash')
    recorded = load(src)
    base, old, _ = baseline_anchor(pair)
    ref = base['baseline']
    for key in ('time','dof_pos','des_dof_pos'):
        check(torch.equal(data[key], recorded[key]), 'Wrong fit input '+key)
    for key in ('time','des_dof_pos','bounds'):
        check(torch.equal(data[key], ref[key]), 'Incomparable '+key)
    for key in ('kp','kd'):
        gain = data['experiment'][key]
        check(all(torch.equal(gain, r['experiment'][key]) for r in (ref, recorded)), 'Changed PD')
    check(data['joint_order'] == ref['joint_order'] and data['experiment']['runtime_simulation'] is False
          and data['experiment']['urdf_sha256'] == ref['experiment']['urdf_sha256'], 'Model mismatch')
    for key in ('timing','seed','delay_mode','fix_delay','fix_bias','hand_configuration',
                'fitted_joints','partial_diagnostic','usd_path'):
        check(data['fit'][key] == ref['fit'][key], 'Changed fit: '+key)
    ix = data['fit']['fitted_joints']
    p = best['params']
    check(torch.equal(p, load('best_params.pt')) and torch.equal(best['trajectory'], load('best_trajectory.pt'))
          and torch.all(p>=data['bounds'][:,0]) and torch.all(p<=data['bounds'][:,1]), 'Invalid checkpoint')
    frozen = [i for i in range(88) if i%22 not in ix]
    check(torch.equal(p[frozen],old['baseline'][frozen]), 'Changed unfitted priors')
    delta = best['trajectory'].double()-p[66:88]-data['dof_pos']
    check(np.isclose(delta[:,ix].square().sum(1).mean().item(),best['score'],rtol=1e-4,atol=1e-11)
          and np.isclose(min(float(s.split()[2]) for s in log.splitlines() if s.startswith('Min score:')),
                         best['score'],rtol=1e-5,atol=1e-12), 'Wrong historical score')
    data['winner_generation'] = best['generation']
    return {'post': data}, {'post': p}, {'post': np.degrees(np.sqrt(best['score']/2))}


def anchors(pair):
    if 'post' in MODES:
        return maintenance_anchor(pair)
    if 'wide' in MODES:
        return wide_anchor(pair)
    if 'baseline' in MODES:
        return baseline_anchor(pair)
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    configs, points, scores = {}, {}, {}
    tags = ('1_Armature', '2_Viscous_Friction', '3_Static_Dynamic_Friction', '4_Bias')
    for mode, suffix in MODES.items():
        folder, = (RUNS / (pair+suffix)).glob('*/config.pt')
        data = torch.load(folder, map_location='cpu', weights_only=True)
        fit, rec = data['fit'], data['experiment']
        ix, names = fit['fitted_joints'], data['joint_order']
        check(len(names) == 22 and len(ix) == 2 and rec['runtime_simulation'] is False
              and not fit['partial_diagnostic'] and fit['hand_configuration'] == 'no_hands'
              and fit['delay_mode'] == 'torque' and fit['fix_delay'] is None
              and fit['fix_bias'] == (0 if mode == 'fixed_0' else None)
              and rec['sample_dt'] == rec['physics_dt'] == fit['timing']['pd_dt'] == .002,
              'Unexpected model/recording')
        check(all(pair.removesuffix('_wide').upper() in names[i] for i in ix), 'Pair mismatch')
        if configs:
            base = configs['fixed_0']
            check(names == base['joint_order'] and ix == base['fit']['fitted_joints']
                  and all(torch.equal(data[k], base[k]) for k in ('dof_pos','des_dof_pos','time'))
                  and all(torch.equal(rec[k], base['experiment'][k]) for k in ('kp','kd'))
                  and rec['urdf_sha256'] == base['experiment']['urdf_sha256'], 'Anchor mismatch')
        tb = EventAccumulator(str(folder.parent), size_guidance={'scalars': 0, 'histograms': 1})
        tb.Reload()

        def at150(key):
            event = tb.Scalars(key)[149]
            check(event.step == 149, key)
            return event.value

        p = torch.tensor([at150(f'{k}/best_{name}') for k in tags for name in names]
                         + [at150('0_Delay/best')], dtype=torch.float32)
        scores[mode] = np.degrees(np.sqrt(at150('0_Episode/score') / 2))
        configs[mode], points[mode] = data, p
    return configs, points, scores


def design(configs, points):
    import torch
    data = next(iter(configs.values()))
    ix, n = data['fit']['fitted_joints'], len(data['joint_order'])
    cols = [j*n+i for j in range(4) for i in ix]
    cases = {}
    frozen = [i for i in range(4*n) if i not in cols]
    for mode, p in points.items():
        check(torch.allclose(p[frozen], next(iter(points.values()))[frozen], rtol=0, atol=3e-8), 'Unfitted priors differ')
        bounds = configs[mode]['bounds']
        cases[mode] = p
        for k, col in enumerate(cols):
            for h in SCALES:
                for sign in (-1, 1):
                    q = p.clone()
                    q[col] += sign*h*UNITS[k]
                    # Keep feasible directions, including inward differences at a boundary.
                    if bounds[col, 0] <= q[col] <= bounds[col, 1]:
                        cases[f'{mode}/{k}/{h}/{sign}'] = q
        for sign in (-1, 1):
            q = p.clone()
            q[-1] = p[-1].round() + sign
            if not bounds[-1, 0] <= q[-1] <= bounds[-1, 1]:
                continue
            cases[f'{mode}/lag/{sign}'] = q
        # Finite cross-check: substitute both Bias values only. Not an optimization.
        for other, alt in points.items():
            if other != mode:
                q = p.clone()
                q[cols[6:]] = alt[cols[6:]]
                cases[f'{mode}/swap/{other}'] = q
    for mode, p in points.items():
        cases[mode+'/repeat'] = p
    return list(cases), torch.stack(list(cases.values())), cols


def apply_reference_gains(drive, order, selected, owner, gains):
    """Apply a shared (Kp, Kd) per trajectory to both selected axes, including all perturbations."""
    import torch
    pd = torch.as_tensor(gains, dtype=drive.stiffness.dtype, device=order.device)
    check(pd.ndim == 2 and pd.shape[1] == 2 and torch.isfinite(pd).all() and (pd > 0).all(),
          'Invalid reference gains')
    columns = torch.isin(order, selected)
    check(columns.sum().item() == 2 and len(owner) == len(drive.stiffness), 'Gain layout mismatch')
    for idx, gain in enumerate((drive.stiffness, drive.damping)):
        before = gain.clone()
        gain[:, columns] = pd[owner, idx, None]
        check(torch.equal(gain[:, columns], pd[owner, idx, None].expand(-1, 2))
              and torch.equal(gain[:, ~columns], before[:, ~columns])
              and torch.equal(gain[0], before[0]), 'Gain override changed baseline or held axes')


def simulate(batches, device, references=None, gains=None, designs=None, hanging=False, hold_scales=None):
    """Fixed-parameter replay. Optional candidate references replace only the two excited axes."""
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401
    from pace_sim2real import CMAESOptimizer
    from experiment_utils import (configure_t800pro_hands, configure_recording_clock,
                                  configure_delay, actuator_metadata, validate_recording)

    if designs is not None:
        check(references is None and gains is None and len(designs) == len(batches),
              'Expected one (references, PD) design bank per recording')
        for b, (ref, pd) in zip(batches, designs):
            check(len(ref) == len(pd) > 0 and ref.shape[1:] == (len(b[1]['time']), 2)
                  and len(b[2]) == len(b[-1]), 'Invalid design batch')
    if hold_scales is not None:
        check(hanging and len(hold_scales)==len(batches), 'Holding gains require a matched hanging study')
    if gains is not None:
        check(references is not None and len(gains) == len(references), 'Missing reference for PD')
    if references is not None:
        check(len(batches) == 1, 'Alternate waveforms require a single anchor')
        params = batches[0][-1].repeat(len(references), 1)
    elif designs is not None:
        params = torch.cat([b[-1].repeat(len(bank[0]), 1) for b, bank in zip(batches, designs)])
    else:
        params = torch.cat([b[-1] for b in batches])
    data = batches[0][1]
    names, rec = data['joint_order'], data['experiment']
    n = len(names)
    task = 'Isaac-Pace-T800Pro-v0'
    cfg = parse_env_cfg(task, device=device, num_envs=len(params))
    if hanging:
        check(designs is not None, 'Hanging replay requires matched command banks')
        state = cfg.scene.robot.init_state
        state.pos = (*state.pos[:2], 1.20)
    cfg.seed = data['fit']['seed']
    configure_t800pro_hands(cfg, data)
    configure_recording_clock(cfg, rec)
    check(list(cfg.sim2real.joint_order) == names and cfg.decimation == 1, 'Wrong task')
    for attr, k in [('stiffness', 'kp'), ('damping', 'kd')]:
        setattr(cfg.scene.robot.actuators['joints'], attr, dict(zip(names, rec[k].tolist())))
    configure_delay(cfg, 'torque')
    if 'self_collisions' in rec:
        cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = rec['self_collisions']
    env = gym.make(task, cfg=cfg)
    try:
        robot = env.unwrapped.scene['robot']
        device = env.unwrapped.device
        ids = torch.tensor([robot.joint_names.index(k) for k in names], device=device, dtype=torch.int32)
        # Each environment belongs to exactly one recording. Map the recorded
        # PD gains into actuator order and check every row, including held axes.
        meta = actuator_metadata(env, cfg, ids, 'torque')
        drive = robot.actuators['joints']
        drive_ids = torch.arange(n, device=device)[drive.joint_indices]
        order = ids.long().argsort()[drive_ids]
        check(torch.equal(ids[order].long(), drive_ids) and len(order) == n, 'Invalid joint mapping')
        start = 0
        for index, (pair, sample, keys, _, _, _) in enumerate(batches):
            count = len(designs[index][0]) if designs is not None else 1
            stop = start + count*len(keys) if references is None else len(params)
            current = dict(meta)
            check(sample['joint_order'] == names and sample['fit']['seed'] == cfg.seed, 'Batch mismatch')
            for attr, k in [('stiffness', 'kp'), ('damping', 'kd')]:
                gain = getattr(drive, attr)[start:stop]
                target = sample['experiment'][k].to(device)
                gain.copy_(target[order].expand_as(gain))
                check(torch.equal(gain[:, order.argsort()], target.expand_as(gain)), 'Incorrect gains')
                current[k] = gain[0, order.argsort()].cpu()
            validate_recording(sample, names, sample['fit']['fitted_joints'], current,
                               allow_real_delay_override=True)
            if designs is not None:
                rows = torch.arange(count, device=device).repeat_interleave(len(keys))
                pd = torch.as_tensor(designs[index][1], dtype=drive.stiffness.dtype, device=device)
                check(pd.shape == (count, 2) and torch.isfinite(pd).all() and (pd > 0).all(), 'Invalid gains')
                mask = torch.isin(order, torch.tensor(sample['fit']['fitted_joints'], device=device))
                for k, prop in enumerate((drive.stiffness, drive.damping)):
                    gain = prop[start:stop]
                    check(torch.all(gain[0, mask] == pd[0, k]), 'Original gains required first')
                    gain[:, mask] = pd[rows, k, None]
                    if hold_scales is not None:
                        factor = torch.as_tensor(hold_scales[index],device=device,dtype=gain.dtype)
                        check(factor.shape==(n,) and (factor > 0).all() and (factor <= 1).all()
                              and (factor[order][mask]==1).all(), 'Invalid held gain factors')
                        gain.mul_(factor[order][None,:])
            print('BATCH', pair, start, stop, flush=True)
            start = stop
        fixed = SimpleNamespace(sim_params=params.to(device), device=device, delay_idx=4*n,
                                armature_idx=slice(0,n), damping_idx=slice(n,2*n),
                                friction_idx=slice(2*n,3*n), bias_idx=slice(3*n,4*n))
        commands = torch.stack([b[1]['des_dof_pos'] for b in batches]).to(device)
        initial = torch.stack([b[1]['dof_pos'][0] for b in batches]).to(device)
        owner = torch.tensor([i for i, b in enumerate(batches) for _ in b[2]], device=device)
        selected = torch.tensor([b[1]['fit']['fitted_joints'] for b in batches], device=device)
        output_ids = ids.long()[selected[owner]]
        diagnostics = None
        if references is not None:
            check(references.shape == (len(references), commands.shape[1], 2), 'Wrong candidate shape')
            commands = commands.expand(len(references), -1, -1).clone()
            commands[:, :, selected[0]] = references.to(device)
            owner = torch.arange(len(references), device=device).repeat_interleave(len(batches[0][2]))
            nominal = torch.arange(0, len(params), len(batches[0][2]), device=device)
            initial = initial.expand(len(references), -1)
            output_ids = output_ids.repeat(len(references), 1)
            history = torch.empty(len(references), commands.shape[1], n, device=device)
            peaks = torch.zeros(len(references), 2, n, device=device)
        if designs is not None:
            # Each recording has its own PD, selected axes, initial pose and stencil size.
            record = torch.tensor([i for i, (ref, _) in enumerate(designs) for _ in ref], device=device)
            sizes = torch.tensor([len(batches[i][2]) for i, (ref, _) in enumerate(designs)
                                  for _ in ref], device=device)
            owner = torch.arange(len(record), device=device).repeat_interleave(sizes)
            nominal = sizes.cumsum(0)-sizes
            commands = commands[record]
            initial = initial[record]
            replacement = torch.cat([ref for ref, _ in designs]).to(device)
            axes = selected[record]
            commands.scatter_(2, axes[:, None, :].expand_as(replacement), replacement)
            output_ids = ids.long()[axes[owner]]
            history = torch.empty(len(record), commands.shape[1], n, device=device)
            peaks = torch.zeros(len(record), 2, n, device=device)
        if hanging:
            initial = commands[:,0].clone()
        env.reset()
        CMAESOptimizer.update_simulator(fixed, robot, ids, initial[owner])
        if gains is not None:
            apply_reference_gains(drive, order, selected[0], owner, gains)
        with torch.inference_mode():
            physical = torch.empty(len(params),commands.shape[1],2,device=device)
            actions = torch.zeros(env.action_space.shape,device=device)
            resets = torch.zeros(len(params),dtype=torch.bool,device=device)
            if hanging:
                # Settle each candidate with its own gains, delay and bias before
                # scoring the 22 s plan. This does not simulate real entry.
                actions[:, ids] = commands[:,0][owner]
                for _ in range(1000):
                    _, _, terminated, truncated, _ = env.step(actions)
                    resets |= terminated | truncated
            for i in range(commands.shape[1]):
                physical[:, i] = robot.data.joint_pos.gather(1, output_ids)
                if references is not None or designs is not None:
                    history[:, i] = robot.data.joint_pos[nominal][:, ids]
                    peaks[:, 0] = torch.maximum(peaks[:, 0], robot.data.joint_vel[nominal][:, ids].abs())
                actions[:, ids] = commands[:, i][owner]
                _, _, terminated, truncated, _ = env.step(actions)
                if references is not None or designs is not None:
                    peaks[:, 1] = torch.maximum(peaks[:, 1], robot.data.applied_torque[nominal][:, ids].abs())
                resets |= terminated | truncated
                if i % 1000 == 0:
                    print('REPLAY', len(params), i, flush=True)
            check(not resets.any() and physical.isfinite().all(), 'Unexpected reset or nonfinite output')
            output = physical.cpu()
            if references is not None or designs is not None:
                diagnostics = (history.cpu(), peaks.cpu())
    finally:
        env.close()
    return output, diagnostics


def replay(pairs, device, extra_cases=None, loader=anchors):
    import torch
    batches = []
    for pair in pairs:
        configs, points, scores = loader(pair)
        keys, values, cols = design(configs, points)
        if extra_cases is not None:
            extra = extra_cases(pair, points, cols)
            check(not set(keys).intersection(extra), 'Duplicate replay case')
            keys.extend(extra)
            values = torch.cat([values, torch.stack(list(extra.values()))])
        batches.append((pair, next(iter(configs.values())), keys, scores, cols, values))
    output, _ = simulate(batches, device)
    n = len(batches[0][1]['joint_order'])
    OUT.mkdir(parents=True, exist_ok=True)
    start = 0
    for pair, data, keys, scores, cols, values in batches:
        rec, ix = data['experiment'], data['fit']['fitted_joints']
        q = output[start:start+len(keys)] - values[:, None, 3*n:4*n][:, :, ix]
        observed = data['dof_pos'][:, ix]
        start += len(keys)
        for mode, expected in scores.items():
            actual = np.degrees((q[keys.index(mode)].double()-observed).square().mean().sqrt().item())
            print('ANCHOR', pair, mode, actual, expected, flush=True)
            check(abs(actual-expected) < .0001, 'Baseline mismatch: '+pair)
        target = OUT/(pair+'.npz')
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, cases=keys, predicted=q.numpy(), observed=observed.numpy(),
                            selected=values[:, cols+[-1]].numpy(), fitted_rmse=list(scores.values()),
                            generation=data.get('winner_generation', 150), units=UNITS, scales=SCALES,
                            time=data['time'].numpy(), kp=rec['kp'][ix].numpy(),
                            kd=rec['kd'][ix].numpy(), joint_names=[data['joint_order'][i] for i in ix])
        print('SAVED', pair, flush=True)


def sensitivity(q, params, mode, h):
    """Encoder-space response per one reference increment, in degrees.

    At a search boundary, use the feasible inward secant. At zero use
    virtual free-bias perturbations only for the common 8-column diagnostic.
    """
    cols, directions = [], []
    for k in range(8):
        lo, hi = [f'{mode}/{k}/{h}/{s}' for s in (-1, 1)]
        if lo not in q:
            lo = mode
        if hi not in q:
            hi = mode
        dx = params[hi][k] - params[lo][k]
        check(dx > 0, f'Missing perturbation for {k}')
        cols.append(((q[hi]-q[lo])*UNITS[k]/dx).ravel())
        directions.append('forward' if lo == mode else 'backward' if hi == mode else 'central')
    return np.column_stack(cols), directions


def information(j):
    """Mean unit-noise FIM, sensitivity cosine, profiled information, condition and rank."""
    f = j.T @ j / len(j)
    norm = np.sqrt(np.maximum(0, np.diag(f)))
    nz = np.where(norm > 0, norm, 1.)
    cosine = f / np.outer(nz, nz)
    # Work in QR space; project on the span of all other columns, not just the nearest.
    r = np.linalg.qr(j / nz, mode='r')
    conditional = []
    for k, col in enumerate(r.T):
        rest = np.delete(r, k, axis=1)
        residual = col - rest @ np.linalg.lstsq(rest, col, rcond=None)[0]
        conditional.append(norm[k]**2 * (residual @ residual) / len(j))
    return f, cosine, np.array(conditional), np.linalg.cond(f), np.linalg.matrix_rank(r)


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def band_contributions(header, x, labels, conditional, tables):
    """Partition the full-record profiled column energy, keeping the projection fixed."""
    windows = (0, 1, 6, 11, 16, 21, 22)
    for k, label in enumerate(labels):
        others = np.delete(x, k, axis=1)
        residual = x[:, k] - others @ np.linalg.lstsq(others, x[:, k], rcond=None)[0]
        energy = residual**2
        total = energy.sum()
        check(np.isclose(total / len(x), conditional[k], rtol=1e-6, atol=1e-16),
              'Conditional information projection mismatch')
        for start, end in zip(windows, windows[1:]):
            part = energy[start*500:end*500].sum()
            tables['bands'].append(dict(**header, parameter=label, start_s=start, end_s=end,
                                        conditional_info=part/len(x), share_pct=100*part/total if total else 0.))


def side_jacobian(j, side):
    """Order is time x (L,R) for rows and parameter x (L,R) for columns."""
    check(j.ndim == 2 and j.shape[0] % 2 == 0 and j.shape[1] in (6, 8)
          and side in (0, 1), 'Invalid bilateral Jacobian')
    return j[side::2, side::2]


def record_matrix(tables, header, j, reference, method, side=None):
    """Each side uses T observations; joint diagnostics use 2T as before."""
    joint = side is None
    prefix = 'joint_' if joint else ''
    indices = list(range(j.shape[1])) if joint else list(range(side, j.shape[1], 2))
    labels = [COLS[i] for i in indices]
    x = j if joint else side_jacobian(j, side)
    ref = reference if joint else side_jacobian(reference, side)
    dim = x.shape[1]
    hdr = dict(**header, dim=dim)
    if not joint:
        hdr['side'] = 'LR'[side]
    f, cos, ci, kappa, rank = information(x)
    diag = np.diag(f)
    tables[prefix+'summary'].append(dict(**hdr, rank=rank, condition=kappa,
        condition_unit_columns=np.linalg.cond(cos), weakest=labels[np.argmin(ci)],
        min_response_deg=np.sqrt(min(ci))))
    for k, col in enumerate(indices):
        row = cos[k].copy()
        row[k] = 0
        best = np.argmax(abs(row))
        v, base = x[:, k], ref[:, k]
        denom = np.linalg.norm(base)*np.linalg.norm(v)
        tables[prefix+'columns'].append(dict(**hdr, parameter=labels[k], step=UNITS[col]*hdr['step_factor'],
            direction=method[col], reference_step=UNITS[col], response_deg=np.sqrt(diag[k]),
            conditional_info=ci[k], conditional_deg=np.sqrt(ci[k]),
            retained_pct=100*ci[k]/diag[k] if diag[k] else 0.,
            closest=labels[best], cosine=row[best], step_cosine=(v@base)/denom if denom else 0.,
            step_error=rms(v-base)/rms(base) if rms(base) else np.nan))
    if hdr['step_factor'] == 1.:
        if not joint and header['mode'] in ('baseline', 'wide', 'post'):
            band_contributions(hdr, x, labels, ci, tables)
        corr = np.linalg.pinv(f, hermitian=True)
        scale = np.sqrt(np.maximum(np.diag(corr), 0))
        corr /= np.outer(np.where(scale>0, scale, 1), np.where(scale>0, scale, 1))
        for i, a in enumerate(labels):
            for k, b in enumerate(labels):
                tables[prefix+'matrices'].append(dict(**hdr, row=a, column=b, fim=f[i,k],
                    cosine=cos[i,k], inverse_corr=corr[i,k] if rank == dim else ''))
    return ci, cos


def compare_sides(tables, hdr, j, reference, method):
    # The delay is shared by the pair. Keep it outside both continuous FIMs.
    joint_ci, cos = record_matrix(tables, hdr, j, reference, method)
    for side in (0, 1):
        ci, _ = record_matrix(tables, hdr, j, reference, method, side)
        for k in range(len(ci)):
            col = 2*k + side
            opposite = 1-side
            cross = np.abs(cos[col, opposite::2])
            own = rms(j[side::2, col])
            other = rms(j[opposite::2, col])
            # Convert 2T normalization to T only when comparing magnitudes.
            tables['cross_side'].append(dict(**hdr, dim=j.shape[1], side='LR'[side],
                parameter=COLS[col], opposite=COLS[2*np.argmax(cross)+opposite],
                max_abs_cosine=max(cross), opposite_rms_deg=other,
                opposite_to_own_pct=100*other/own if own else np.nan,
                single_deg=np.sqrt(ci[k]), joint_deg=np.sqrt(joint_ci[col]),
                joint_equiv_deg=np.sqrt(2*joint_ci[col]),
                diff_pct=100*(np.sqrt(ci[k]/(2*joint_ci[col]))-1) if joint_ci[col] else np.nan))


def analyze_pair(pair, tables):
    with np.load(OUT/(pair+'.npz')) as data:
        check(np.allclose(data['units'], UNITS) and np.allclose(data['scales'], SCALES), 'Step mismatch')
        check(len(data['time']) == 11000 and np.allclose(np.diff(data['time']), .002, atol=2e-6),
              'Time mismatch')
        q = dict(zip(data['cases'], np.degrees(data['predicted'].astype(float))))
        params = dict(zip(data['cases'], data['selected'].astype(float)))
        truth = np.degrees(data['observed'].astype(float))
        expected = data['fitted_rmse']
        joint_names = data['joint_names']
        generation = int(data['generation']) if 'generation' in data else 150
        check(len(expected) == len(MODES) and all(mode in q for mode in MODES), 'Wrong replay protocol')
        if len(MODES) == 1:
            mode = next(iter(MODES))
            configs, points, scores = anchors(pair)
            ref = configs[mode]
            ix = ref['fit']['fitted_joints']
            cols = [22*k+i for k in range(4) for i in ix] + [88]
            check(generation == ref['winner_generation']
                  and np.array_equal(params[mode], points[mode][cols].numpy())
                  and np.array_equal(data['observed'], ref['dof_pos'][:, ix].numpy())
                  and expected[0] == scores[mode], 'Outdated baseline replay')
    for idx, mode in enumerate(MODES):
        header = dict(joint=pair, mode=mode)
        check([str(n)[-2:] for n in joint_names] == ['_L','_R'], 'Expected left, right encoder order')
        anchor = q[mode]
        base = rms(anchor-truth)
        replicate = rms(q[mode+'/repeat']-anchor)
        check(abs(base-expected[idx]) < 1.e-4, 'Wrong fit score')
        tables['anchors'].append(dict(**header, **dict(zip(COLS, params[mode][:8])),
             **({'generation':generation} if mode in ('baseline','wide','post') else {}),
             lag_ms=round(params[mode][-1])*2, fit_deg=expected[idx], replay_deg=base,
             repeat_diff_deg=replicate, cases=len(q)))
        for other in MODES:
            if other != mode:
                swap = q[f'{mode}/swap/{other}']
                tables['swaps'].append(dict(**header, bias_from=other, baseline_deg=base,
                          swapped_deg=rms(swap-truth), response_change_deg=rms(swap-anchor)))
        reference, _ = sensitivity(q, params, mode, 1.)
        for h in SCALES:
            j, method = sensitivity(q, params, mode, h)
            for dim in ([6,8] if mode == 'fixed_0' else [8]):
                x = j[:, :dim]
                hdr = dict(**header, step_factor=h)
                compare_sides(tables, hdr, x, reference[:, :dim], method)
                if h != 1.:
                    continue
                for sign in (-1, 1):
                    if f'{mode}/lag/{sign}' not in q:
                        continue
                    lag = q[f'{mode}/lag/{sign}']
                    delta = (lag-anchor).ravel()
                    projected = x @ np.linalg.lstsq(x, delta, rcond=None)[0]
                    tables['delay'].append(dict(**hdr, dim=dim, baseline_deg=base, lag_ms=round(params[mode][-1])*2,
                           shift_ms=2*sign, neighbor_deg=rms(lag-truth), response_deg=rms(delta),
                           unique_pct=100*rms(delta-projected)**2/rms(delta)**2 if rms(delta) else 0.))
        print('Checked', pair, mode, 'RMSE', base, 'repeat', replicate)

    inspect_limits(pair, q, params, truth, joint_names, tables)


def inspect_limits(pair, q, params, truth, joint_names, tables):
    """Compare model stops to positions implied by each encoder-bias hypothesis."""
    urdf = ROOT/'assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf'
    tree = ET.parse(urdf)
    limits = [tree.find(f".//joint[@name='{name}']/limit") for name in joint_names]
    def clearance(y):
        return np.minimum(y-np.array([float(x.get('lower')) for x in limits]),
                          np.array([float(x.get('upper')) for x in limits])-y)
    for mode in MODES:
        bias = params[mode][6:8]
        sim = clearance(np.radians(q[mode])+bias)
        real = clearance(np.radians(truth)+bias)
        for k, side in enumerate('LR'):
            tables['limits'].append(dict(joint=pair, mode=mode, side=side,
                sim_near_frames=int(sum(sim[:,k] <= 1.e-4)), min_margin_rad=sim[:,k].min(),
                implied_outside_frames=int(sum(real[:,k]<0)), implied_min_margin_rad=real[:,k].min()))
    if pair not in ('knee_pitch_wide', 'knee_pitch'):
        return
    time = np.arange(len(truth))*.002
    # Post-hoc diagnostic only. All five perturbation sizes avoid the stop in these windows.
    mask = ((time >= 1) & (time < 4)) | ((time >= 13) & (time < 21))
    for case,y in q.items():
        if '/lag/' not in case and '/swap/' not in case:
            check(clearance(np.radians(y[mask])+params[case][6:8]).min()>1.e-4,
                  'A perturbation reached a stop in the comparison window')
    for mode in MODES:
        for h in SCALES:
            j, _ = sensitivity(q, params, mode, h)
            for side in (0, 1):
                x = side_jacobian(j, side)
                full_ci = information(x)[2]
                a = x[mask]
                f, _, ci, kappa, _ = information(a)
                for k, key in enumerate(COLS[side::2]):
                    tables['knee_windows'].append(dict(mode=mode, side='LR'[side], step_factor=h, parameter=key,
                        response_deg=np.sqrt(f[k,k]), conditional_deg=np.sqrt(ci[k]),
                        retained_pct=100*ci[k]/f[k,k] if f[k,k] else 0.,
                        fraction_full_info=ci[k]*len(a)/(len(x)*full_ci[k]) if full_ci[k] else np.nan,
                        rmse_deg=rms(q[mode][mask,side]-truth[mask,side]), mode_condition=kappa))


def analyze():
    tables = {k:[] for k in ('anchors','columns','summary','matrices','delay','swaps','limits','knee_windows',
                              'bands','joint_columns','joint_summary','joint_matrices','cross_side')}
    for pair in PAIRS:
        analyze_pair(pair, tables)
    for name, rows in tables.items():
        if not rows:
            continue
        with (OUT/(name+'.csv')).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    global OUT, PAIRS, MODES
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--wide', action='store_true', help='Ankle Pitch Wide comparison')
    profile.add_argument('--baseline', action='store_true', help='Step 5.1, historical best of each joint pair')
    if '--wide' in sys.argv:
        OUT = REPORT / 'fim_step51_wide'
        PAIRS = ('ankle_pitch',)
        MODES = {'wide': ''}
    elif '--baseline' in sys.argv:
        OUT = REPORT / 'fim_step51'
        PAIRS = BASELINE
        MODES = {'baseline': ''}
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument('--replay', choices=(*PAIRS, 'all'))
    sub.add_argument('--analyze', action='store_true')
    if '--analyze' in sys.argv:
        parser.parse_args()
        analyze()
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    launcher = AppLauncher(args)
    try:
        replay(PAIRS if args.replay == 'all' else [args.replay], args.device)
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
