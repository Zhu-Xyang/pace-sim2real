"""Continuous Hip Yaw rehearsal, offline only. No fitting and no robot interface.

Run --headless for the stand, --headless --free for a fixed-base control
without the stand, --headless --center to isolate hold and sweep on the stand,
then --analyze for a CPU-only audit of the saved traces.
--delay-scan --headless repeats the center start with different torque delays.
Use --delay-scan --analyze to summarize those traces separately.
--delay-fim --headless checks the original IDTD information metric at each delay.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np

import t800pro_fim as fim
from s800_fixture import load_fixture_spec

JOINT = fim.REPORT / 'idtd_hip_yaw/joint'
OUT = JOINT / 'preview'
RAW = fim.ROOT / 'logs/t800pro_real/hip_yaw_74n8h4am/chirp_1797849841338861155_188292/raw.csv'
YAW = [2, 8]
N = 14500
DT = .002


def inputs():
    import yaml
    d, p, _ = fim.baseline_anchor('hip_yaw')
    d, p = d['baseline'], p['baseline']
    names = d['joint_order']
    fim.check(len(names) == 22 and d['fit']['fitted_joints'] == YAW, 'Joint order')
    status = yaml.safe_load(RAW.with_name('status.yaml').read_text())
    fim.check(status['result'] == 'complete' and status['rows'] == N, 'Incomplete recording')
    with RAW.open() as stream:
        header = stream.readline().strip().split(',')
        fields = [k+'/'+name for k in ('q', 'qd', 'q_des', 'kp', 'kd') for name in names]
        rows = np.loadtxt(stream, delimiter=',', usecols=[0, 2]+[header.index(k) for k in fields])
    np.testing.assert_array_equal(rows[:, 0], np.arange(N))
    np.testing.assert_array_equal(rows[:, 1], np.repeat([0, 1, 2], [2500, 1000, 11000]))
    fim.check(np.isfinite(rows).all(), 'Nonfinite raw data')
    q, v, cmd, kp, kd = rows[:, 2:].astype('f').reshape(N, 5, 22).transpose(1, 0, 2)
    np.testing.assert_allclose(cmd[3500:], d['des_dof_pos'], atol=1e-6)
    np.testing.assert_allclose(q[3500:], d['dof_pos'], atol=1e-6)
    for g, k in [(kp, 'kp'), (kd, 'kd')]:
        np.testing.assert_allclose(g, np.broadcast_to(d['experiment'][k], g.shape), atol=1e-6)
    cases = json.loads((JOINT/'comparison.json').read_text())['cases']
    indices = [c['index'] for c in cases.values()]
    fim.check(indices == [0, 1, 2], 'Expected A/B/C')
    commands = np.repeat(cmd[None], 3, axis=0)
    gains = np.repeat(np.stack([kp[0], kd[0]])[None], 3, axis=0)
    with np.load(JOINT/'validation.npz') as z:
        commands[:, 3500:, YAW] = z['commands'][indices]
        gains[:, :, YAW] = z['pd'][indices, :, None]
    np.testing.assert_allclose(commands[0], cmd, atol=1e-6)
    np.testing.assert_allclose(gains[:2], np.tile([kp[0], kd[0]], (2, 1, 1)))
    return d, p, q, v, commands, gains


DELAY_OUT = JOINT / 'delay'
DELAYS = tuple(range(0, 21, 2))
VARIANTS = ('A', 'B', 'C', 'Ckd1')


def delay_cases(commands, gains):
    """One control changes only Kd relative to C. Lags are global, in physics ticks."""
    labels = [(case, ms) for ms in DELAYS for case in VARIANTS]
    owner = [min(VARIANTS.index(case), 2) for case, ms in labels]
    pd = gains[owner]
    for i, (case, _) in enumerate(labels):
        if case == 'Ckd1':
            pd[i, 1, YAW] = 1.
    return labels, commands[owner], pd


def simulate(device, free, center, scan=False):
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401
    from pace_sim2real import CMAESOptimizer
    from experiment_utils import configure_t800pro_hands, configure_recording_clock, configure_delay
    from s800_fixture import add_fixture_to_scene, add_contact_sensor

    d, p, q, v, commands, gains = inputs()
    names, rec = d['joint_order'], d['experiment']
    task = 'Isaac-Pace-T800Pro-v0'
    batch = 3 if free else 1
    if scan:
        center = True
        labels, commands, gains = delay_cases(commands, gains)
        batch = len(labels)
        DELAY_OUT.mkdir(exist_ok=True)
    offset = 2500 if center else 0
    steps = N-offset
    mode = "center" if center else "free" if free else "stand"
    cfg = parse_env_cfg(task, device=device, num_envs=batch)
    cfg.seed = d['fit']['seed']
    configure_t800pro_hands(cfg, d)
    configure_recording_clock(cfg, rec)
    configure_delay(cfg, 'torque')
    fim.check(cfg.decimation == 1 and abs(cfg.sim.dt-DT) < 1e-9, 'Clock mismatch')
    for attr, k in [('stiffness', 'kp'), ('damping', 'kd')]:
        setattr(cfg.scene.robot.actuators['joints'], attr, dict(zip(names, rec[k].tolist())))
    if 'self_collisions' in rec:
        cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = rec['self_collisions']
    spec = load_fixture_spec()
    state = cfg.scene.robot.init_state
    state.pos = (*state.pos[:2], spec['base_height_m'])
    if not free:
        if scan:
            add_fixture_to_scene(cfg.scene, spec, state.pos, state.rot, root='{ENV_REGEX_NS}')
        else:
            add_fixture_to_scene(cfg.scene, spec, state.pos, state.rot)
    add_contact_sensor(cfg.scene)
    cfg.scene.robot.spawn.activate_contact_sensors = True
    OUT.mkdir(exist_ok=True)
    env = gym.make(task, cfg=cfg)
    try:
        scene = env.unwrapped.scene
        robot, sensor = scene['robot'], scene.sensors['fixture_contact']
        device = env.unwrapped.device
        ids = torch.tensor([robot.joint_names.index(k) for k in names], device=device, dtype=torch.int32)
        drive = robot.actuators['joints']
        drive_ids = torch.arange(22, device=device)[drive.joint_indices]
        order = ids.long().argsort()[drive_ids]
        fim.check(torch.equal(ids[order].long(), drive_ids) and len(order) == 22, 'Actuator order')
        fixed = SimpleNamespace(sim_params=p.repeat(batch, 1).to(device), device=device, delay_idx=88,
                                armature_idx=slice(0, 22), damping_idx=slice(22, 44),
                                friction_idx=slice(44, 66), bias_idx=slice(66, 88))
        with torch.inference_mode():
            if scan:
                import isaaclab.sim as sim_utils
                for part in spec['parts']:
                    paths = sim_utils.find_matching_prim_paths('/World/envs/env_.*/'+part['name'])
                    fim.check(len(paths) == batch, 'Missing stand copies')
                lags = torch.tensor([ms//2 for _, ms in labels], device=device, dtype=torch.int32)
                fixed.sim_params[:, 88] = lags
            for start in range(0, len(commands), batch):
                env.reset()
                CMAESOptimizer.update_simulator(fixed, robot, ids, torch.tensor(q[offset:offset+1], device=device).repeat(batch, 1))
                robot.write_joint_velocity_to_sim(torch.tensor(v[offset:offset+1], device=device).repeat(batch, 1), joint_ids=ids)
                if scan:
                    fim.check(torch.equal(drive.torques_delay_buffer.time_lags, lags), 'Torque lags')
                    print('Validated stands and torque lags', batch, lags.tolist(), flush=True)
                for j, gain in enumerate((drive.stiffness, drive.damping)):
                    target = torch.tensor(gains[start:start+batch, j], device=device)
                    gain.copy_(target[:, order])
                    fim.check(torch.equal(gain[:, order.argsort()], target), 'Gain mismatch')
                refs = torch.tensor(commands[start:start+batch, offset:], device=device)
                action = torch.zeros(env.action_space.shape, device=device)
                hist = torch.empty((batch, steps+1, 2, 22), device=device)
                tau = torch.empty_like(refs)
                forces = torch.empty((batch, steps, len(sensor.body_names)), device=device)
                reset = torch.zeros(batch, device=device, dtype=torch.bool)
                for i in range(steps+1):
                    hist[:, i, 0] = robot.data.joint_pos[:, ids]
                    hist[:, i, 1] = robot.data.joint_vel[:, ids]
                    if i == steps:
                        break
                    action[:, ids] = refs[:, i]
                    _, _, term, trunc, _ = env.step(action)
                    reset |= term | trunc
                    tau[:, i] = robot.data.applied_torque[:, ids]
                    forces[:, i] = sensor.data.net_forces_w.norm(dim=-1)
                    if i % 2500 == 0:
                        print('Preview', start, i, flush=True)
                fim.check(not reset.any() and all(torch.isfinite(t).all() for t in (hist, tau, forces)),
                          'Reset or nonfinite result')
                for row in range(batch):
                    k = start+row
                    if scan:
                        case, ms = labels[k]
                        path = DELAY_OUT / f'{case}_{ms:02d}ms.npz'
                    else:
                        path = OUT / f"{mode}_{'ABC'[k]}.npz"
                    np.savez_compressed(path, state=hist[row].cpu().numpy(), torque=tau[row].cpu().numpy(),
                                        forces=forces[row].cpu().numpy(), bodies=sensor.body_names,
                                        params=fixed.sim_params[row].cpu().numpy(), pd=gains[k], command=commands[k])
                    print(path, flush=True)
    finally:
        env.close()


PHASES = [('entry', 0, 2500), ('hold', 2500, 3500), ('rest1', 3500, 4000),
          ('active', 4000, 14000), ('rest2', 14000, N), ('plan22', 3500, N)]


def phase_metrics(label, offset, enc, velocity, tau, force, cmd, pd, manifest, limits):
    """Associate each issued command with feedback on the next tick, as in the runner."""
    held = np.setdiff1d(np.arange(22), YAW)
    effort = np.array(manifest['effort_limit'])
    result = []
    for phase, begin, end in PHASES:
        if begin < offset:
            continue
        end = min(end, offset+len(enc)-1)
        sl = slice(begin-offset, end-offset)
        post = slice(sl.start+1, sl.stop+1)
        ref = cmd[begin:end]
        residual = np.abs(enc[post]-ref)
        yaw = residual[:, YAW]
        predicted = np.abs(pd[0]*(ref-enc[sl])-pd[1]*velocity[sl])
        cap = np.full_like(residual, manifest['tracking_error_limit'])
        active = (np.arange(begin, end) >= 4000) & (np.arange(begin, end) < 14000)
        cap[np.ix_(active, YAW)] = manifest['sweep_tracking_error_limit']
        speed = np.abs(velocity[post])
        margin = np.minimum(enc[post]-limits[:, 0], limits[:, 1]-enc[post])
        flags = {'tracking': residual > cap, 'velocity': speed > manifest['measured_velocity_limit'],
                 'position_urdf': margin < 0, 'effort': np.abs(tau[sl]) > effort, 'pd': predicted > effort}
        hits = np.flatnonzero(force[sl] > 1.) if force is not None else []
        row = dict(run=label, phase=phase, samples=len(ref), yaw_peak_rad=yaw.max(),
                   yaw_rms_rad=np.sqrt(np.mean(yaw**2)), held_peak_rad=residual[:, held].max(),
                   yaw_speed_rad_s=speed[:, YAW].max(), all_speed_rad_s=speed.max(),
                   yaw_torque_Nm=np.abs(tau[sl][:, YAW]).max(), pd_fraction=(predicted/effort).max(),
                   joint_margin_rad=margin.min(), contact_frames=len(hits) if force is not None else '',
                   last_contact_s=(begin+hits[-1]+1)*DT if len(hits) else '',
                   first_violation_s=min((((begin+i[0]+int(k != 'pd'))*DT)
                                           for k, bad in flags.items() if len(i := np.where(bad)[0])), default=''))
        row.update({k+'_frames': np.count_nonzero(bad.any(axis=1)) for k, bad in flags.items()})
        result.append(row)
    return result


def stand_geometry(asset, names, spec, paths, *, measure_all=False):
    """Independent pelvis-frame FCL check of a box stand vs URDF leg geometry."""
    import hppfcl as fcl
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(asset))
    fim.check(list(model.names)[1:] == names, 'Geometry joint order')
    data = model.createData()
    boxes = []
    for part in spec['parts']:
        fim.check(part['shape'] == 'box' and not any(part['rpy']) and part['collision'], 'Stand shape')
        boxes.append((part['name'], fcl.Box(*part['size']), fcl.Transform3f(np.eye(3), np.array(part['center']))))
    rows = []
    for kind in (pin.GeometryType.COLLISION, pin.GeometryType.VISUAL):
        geom = pin.buildGeomFromUrdf(model, str(asset), kind, package_dirs=[str(asset.parent)])
        placements = pin.GeometryData(geom)
        legs = [(i, obj) for i, obj in enumerate(geom.geometryObjects)
                if obj.name.startswith(('LINK_HIP_', 'LINK_KNEE_', 'LINK_ANKLE_'))]
        fim.check(len(legs) > 0, 'Missing leg geometries')
        request = fcl.CollisionRequest()
        dist_req = fcl.DistanceRequest()
        for label, start, path in paths:
            hits, pairs = [], set()
            minimum = (np.inf, '', -1)
            for tick, pose in enumerate(path.astype(float), start):
                pin.updateGeometryPlacements(model, data, geom, placements, pose)
                hit = False
                for i, obj in legs:
                    placement = placements.oMg[i]
                    tf = fcl.Transform3f(placement.rotation, placement.translation)
                    for part, box, bt in boxes:
                        if fcl.collide(obj.geometry, tf, box, bt, request, fcl.CollisionResult()):
                            pairs.add(obj.name+'/'+part)
                            hit = True
                        elif tick % 10 == 0 and (measure_all or start >= 2500):
                            gap = fcl.distance(obj.geometry, tf, box, bt, dist_req, fcl.DistanceResult())
                            if gap < minimum[0]:
                                minimum = (gap, obj.name+'/'+part, tick)
                if hit:
                    hits.append(tick)
            rows.append(dict(path=label, kind=str(kind), samples=len(path), intersections=len(hits),
                             first_s=hits[0]*DT if hits else '', last_s=hits[-1]*DT if hits else '',
                             pairs=' '.join(sorted(pairs)), min_mm_50hz=1000*minimum[0] if np.isfinite(minimum[0]) and not hits else '',
                             nearest=minimum[1], nearest_s=minimum[2]*DT if minimum[2] >= 0 else ''))
    return rows


def write_table(name, rows, folder=OUT):
    import csv
    with (folder/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    import hashlib
    from s800_clearance import LegClearance, with_midpoints
    d, p, q, v, commands, gains = inputs()
    spec = load_fixture_spec()
    names = d['joint_order']
    rec = d['experiment']
    asset = fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset']
    fim.check(hashlib.sha256(asset.read_bytes()).hexdigest() == rec['urdf_sha256'], 'URDF mismatch')
    check = LegClearance(asset, names, base_height=spec['base_height_m'])
    limits = np.array([check.limits[n] for n in names])
    bias = p[66:88].numpy()
    m = d['capture_manifest']
    with RAW.open() as stream:
        header = stream.readline().strip().split(',')
        feedback = np.loadtxt(stream, delimiter=',', usecols=[header.index('tau_feedback/'+k) for k in names])
    metrics = phase_metrics('recorded_A', 0, q, v, feedback[1:], None, commands[0], gains[0], m, limits)
    paths = [('recorded_entry_zero', 0, q[:2500]), ('recorded_entry_fit', 0, q[:2500]+bias),
             ('command_entry', 0, commands[0, :2500]), ('recorded_hold_plan_fit', 2500, q[2500:]+bias)]
    clearance, traces = {}, {}
    for mode in ('stand', 'free', 'center'):
        offset = 2500 if mode == 'center' else 0
        for k, case in enumerate('ABC'):
            label = mode+'_'+case
            with np.load(OUT/(label+'.npz')) as z:
                for key, target in (('params', p.numpy()), ('command', commands[k]), ('pd', gains[k])):
                    np.testing.assert_array_equal(z[key], target)
                state, tau = z['state'], z['torque']
                fim.check(state.shape == (N-offset+1, 2, 22), 'Trace length')
                pos, vel = state.transpose(1, 0, 2)
                enc = pos-bias
                np.testing.assert_allclose(enc[0], q[offset], atol=1e-6)
                np.testing.assert_allclose(vel[0], v[offset], atol=1e-6)
                bodies = z['bodies']
                fim.check('LINK_HIP_YAW_L' in bodies and 'LINK_ANKLE_ROLL_R' in bodies, 'Contact sensor')
                forces = z['forces'][:, bodies != 'LINK_BASE'].max(axis=1)
            metrics.extend(phase_metrics(label, offset, enc, vel, tau, forces, commands[k], gains[k], m, limits))
            traces[label] = enc[3500-offset:, YAW]
            if mode == 'center':
                paths.append((label, offset, pos))
                clearance[label] = check.check(with_midpoints(pos))
            if mode == 'stand':
                clearance[label+'_entry'] = check.check(with_midpoints(pos[:2501]))
                clearance[label+'_hold_plan'] = check.check(with_midpoints(pos[2500:]))
                paths.append((label+'_hold_plan', 2500, pos[2500:]))
    write_table('phases.csv', metrics)
    for case in 'ABC':
        diff = traces['stand_'+case]-traces['center_'+case]
        print(case, 'stand vs center yaw peak / RMS rad', np.abs(diff).max(), np.mean(diff**2)**.5)
    (OUT/'clearance.json').write_text(json.dumps(clearance, indent=2)+'\n')
    write_table('geometry.csv', stand_geometry(asset, names, spec, paths))


def analyze_delay():
    """Compare matched torque delays against each variant's own 4 ms replay."""
    import hashlib
    import xml.etree.ElementTree as ET

    d, p, q, v, commands, gains = inputs()
    labels, commands, gains = delay_cases(commands, gains)
    rec, m, names = d['experiment'], d['capture_manifest'], d['joint_order']
    asset = fim.ROOT/'assets_robot/t800pro/urdf'/rec['asset']
    fim.check(hashlib.sha256(asset.read_bytes()).hexdigest() == rec['urdf_sha256'], 'URDF mismatch')
    tree = ET.parse(asset)
    limits = np.array([[float(tree.find(f".//joint[@name='{n}']/limit").get(k))
                        for k in ('lower', 'upper')] for n in names])
    fim.check(round(float(p[-1])) == 2 and DT == .002, 'Expected a 4 ms anchor')
    summary, phases, nominal = [], [], {}
    for case in VARIANTS:
        with np.load(DELAY_OUT/f'{case}_04ms.npz') as z:
            nominal[case] = z['state'][1001:, 0, YAW]
        if case != 'Ckd1':
            with np.load(OUT/f'center_{case}.npz') as z:
                delta = np.abs(nominal[case]-z['state'][1001:, 0, YAW]).max()
                print(case, 'max difference from single-stand 4 ms yaw [rad]', delta)
                fim.check(delta < 1e-3, '4 ms replay differs from center preview')
    for i, (case, ms) in enumerate(labels):
        with np.load(DELAY_OUT/f'{case}_{ms:02d}ms.npz') as z:
            params = z['params']
            np.testing.assert_array_equal(params[:-1], p[:-1].numpy())
            np.testing.assert_array_equal(z['pd'], gains[i])
            np.testing.assert_array_equal(z['command'], commands[i])
            fim.check(params[-1]*2 == ms, 'Wrong lag')
            pos, vel = z['state'].transpose(1, 0, 2)
            enc = pos-params[66:88]
            tau = z['torque']
            bodies = z['bodies']
            fim.check('LINK_HIP_YAW_L' in bodies and 'LINK_ANKLE_ROLL_R' in bodies, 'Contact sensor')
            force = z['forces'][:, bodies != 'LINK_BASE'].max(axis=1)
        fim.check(pos.shape == (12001, 22) and all(np.isfinite(arr).all()
                  for arr in (pos, vel, tau, force)), 'Invalid delay trace')
        np.testing.assert_allclose(enc[0], q[2500], atol=1e-6)
        np.testing.assert_allclose(vel[0], v[2500], atol=1e-6)
        rows = phase_metrics(case, 2500, enc, vel, tau, force, commands[i], gains[i], m, limits)
        for row in rows:
            row['delay_ms'] = ms
        phases.extend(rows)
        plan = next(r for r in rows if r['phase'] == 'plan22')
        whole = [r for r in rows if r['phase'] in ('hold', 'plan22')]
        violation = min((r['first_violation_s'] for r in whole if r['first_violation_s'] != ''), default='')
        counts = {k: sum(int(r[k]) for r in whole) for k in plan if k.endswith('_frames')}
        vmax = np.abs(vel[1:]).max(axis=0)
        yaw_delta = pos[1001:, YAW] - nominal[case]
        row = dict(case=case, delay_ms=ms, kp=gains[i, 0, 2], kd=gains[i, 1, 2],
                   **{k: plan[k] for k in ('yaw_peak_rad', 'yaw_rms_rad', 'yaw_speed_rad_s',
                                          'yaw_torque_Nm', 'held_peak_rad')},
                   change_from_4ms_rms_rad=np.sqrt(np.mean(yaw_delta**2)),
                   end_peak_rad=np.abs(enc[-125:, YAW]-commands[i][-125:, YAW]).max(),
                   peak_speed_24s=vmax.max(), fastest_joint=names[vmax.argmax()],
                   peak_pd_fraction_24s=max(r['pd_fraction'] for r in whole),
                   first_violation_s=violation, **counts, passed=not any(counts.values()))
        summary.append(row)
    write_table('phases.csv', phases, DELAY_OUT)
    write_table('summary.csv', summary, DELAY_OUT)
    print('Matched runs:', len(summary), 'without limit events or contacts:', sum(r['passed'] for r in summary))


def delay_fim(device):
    """Reuse the original IDTD 22 s initial condition and single-side 4x4 FIM."""
    import torch
    import t800pro_idtd as idtd
    configs, points, scores = fim.baseline_anchor('hip_yaw')
    data = configs['baseline']
    keys, values, cols = fim.design(configs, points)
    selected = [i for i, name in enumerate(keys) if name == 'baseline' or
                (len(name.split('/')) == 4 and name.split('/')[2] == '1.0')]
    keys = [keys[i] for i in selected]
    params = values[selected].repeat(len(DELAYS), 1)
    params[:, -1] = torch.tensor(DELAYS).repeat_interleave(len(keys))/2
    _, _, _, _, commands, gains = inputs()
    labels, commands, gains = delay_cases(commands, gains)
    refs = torch.from_numpy(commands[:len(VARIANTS), 3500:, YAW])
    pd = gains[:len(VARIANTS), :, YAW[0]]
    batch = ('hip_yaw', data, keys*len(DELAYS), scores, cols, params)
    print('FIM environments', len(params)*len(refs), flush=True)
    physical, _ = fim.simulate([batch], device, refs, pd)
    encoder = physical.reshape(len(refs), len(params), 11000, 2)-params[None, :, None, 66:88][:, :, :, YAW]
    y = encoder.reshape(len(refs), len(DELAYS), len(keys), 11000, 2).numpy()
    info = np.empty((len(refs), len(DELAYS), 2, 4))
    for k, wave in enumerate(y):
        for j, jac in enumerate(idtd.jacobian(wave, keys, values[selected][:, cols].numpy(), 1.)):
            info[k, j] = idtd.stats(jac)[0]
    fim.check(np.isfinite(info).all() and (info > 0).all(), 'Invalid information')
    with np.load(JOINT/'validation_stats.npz') as old:
        orig = old['info'][list(old['factors']).index(1.), :3]
        error = np.abs(info[:3, DELAYS.index(4)]/orig-1).max()
        print('4 ms FIM max relative difference', error, flush=True)
        fim.check(error < .003, 'Original information did not reproduce')
    rows = []
    for case, ms in labels:
        i, j = VARIANTS.index(case), DELAYS.index(ms)
        for side, name in enumerate('LR'):
            row = dict(case=case, delay_ms=ms, side=name)
            for col, field in enumerate(fim.FIELDS):
                val = info[i, j, side, col]
                row[field] = val
                row[field+'_vs_A'] = val/info[0, j, side, col]
                row[field+'_vs_self4'] = val/info[i, DELAYS.index(4), side, col]
            rows.append(row)
    DELAY_OUT.mkdir(exist_ok=True)
    write_table('fim.csv', rows, DELAY_OUT)
    print('Saved FIM rows', len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--free', action='store_true')
    group.add_argument('--center', action='store_true')
    group.add_argument('--delay-fim', action='store_true')
    group.add_argument('--delay-scan', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    if parser.parse_known_args()[0].analyze:
        args = parser.parse_args()
        if args.delay_fim:
            parser.error('--delay-fim requires simulation, omit --analyze')
        if args.delay_scan:
            analyze_delay()
        else:
            analyze()
        return
    from isaaclab.app import AppLauncher
    from kit_startup import pace_kit_args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.kit_args = pace_kit_args(args.kit_args)
    launcher = AppLauncher(args)
    try:
        if args.delay_fim:
            delay_fim(args.device)
        else:
            simulate(args.device, args.free, args.center, args.delay_scan)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
