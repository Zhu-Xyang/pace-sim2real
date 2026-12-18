"""Sequential S800 comparison. Defaults to CPU preflight only, --run starts fits."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

PACE = Path(__file__).resolve().parents[1]
ROOT = PACE.parents[1]
SPI = ROOT / 'logs/pace/spi'
OUT = SPI / 'step5_200'

# One training recording (first), followed by zero or more independent replays.
ARMS = ('1794225874866166321_1560_arm_scale_25', '1794368469091108846_1710_arm_scale_50',
        '1794987544464622149_4676_arm')
RECORDS = {
    'hip_roll': ('1795764620485501818_3070_hip_roll_high_kd',
                 '1795764238602810761_2467_hip_roll_high_kp', '1795765000649766666_3531_hip_roll_low_kp'),
    'hip_yaw': ('1794984924927167441_1781_hip_yaw_scale_80', '1794456429321509132_2482_3hz_hip_yaw_ok'),
    'knee_pitch': ('1795697508951896675_1757_knee_scale_50', '1794816447675357410_3522_knee_scale_80_hang'),
    'shoulder_pitch': ARMS,
    'elbow_pitch': ARMS,
    'hip_pitch': ('1794457777912700983_3220_hip_pitch_40',),
    'ankle_pitch': ('1794814568675488431_2100_ankle_pitch_scale_90_hang',),
}
# Same driver, bounds and optimizer. Only the objective and delay placement change.
CASES = {'A_full_torque': ('torque', 1), 'B_spi_torque': ('torque', 0),
         'C_full_command': ('command', 1), 'D_spi_command': ('command', 0)}


def options(joint, case):
    mode, weight = CASES[case]
    train, *held = ['data/s800_real/chirp_' + uid for uid in RECORDS[joint]]
    validation = ['--validate', *held] if held else []
    return ['--joint', joint, '--data', train, *validation, '--delay-mode', mode,
            '--free-delay', '--delay-ms', '10', '--iterations', '200', '--population', '32',
            '--seed', '331', '--clips', '64', '--horizon-ms', '50', '2000', '--full-weight', str(weight)]


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def complete(folder, args):
    status = folder / 'status.txt'
    if not status.exists() or ' DONE ' not in status.read_text():
        return False
    cfg = json.loads((folder / 'config.json').read_text())
    for key, value in vars(args).items():
        if key not in ('output', 'check') and cfg.get(key) != value:
            raise ValueError(f'{folder}: unexpected {key}, refusing to reuse')
    history = read_csv(folder / 'history.csv')
    rows = read_csv(folder / 'validation.csv')
    if ([int(r['generation']) for r in history] != list(range(args.iterations + 1))
            or [r['split'] for r in rows] != ['train'] + ['held_out'] * len(args.validate)
            or [r['record'] for r in rows] != cfg['inputs']
            or not (folder / 'best.pt').stat().st_size
            or len(read_csv(folder / 'parameters.csv')) != 2):
        raise ValueError(f'{folder}: inconsistent results')
    return True


def destination(joint, case, args):
    mode, weight = CASES[case]
    if joint == 'hip_roll' and weight == 0:
        old = SPI / 'hip_roll_free_200' / mode / 'high_kd'
        if complete(old, args):
            return old, True
    # Incomplete runs stay untouched. A retry starts that job from generation zero.
    folder = OUT / joint / case
    attempt = 0
    while folder.exists():
        if complete(folder, args):
            return folder, True
        attempt += 1
        folder = OUT / joint / f'{case}_retry{attempt}'
    return folder, False


def summarize(done):
    tmp = OUT / 'summary.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['joint','case','delay_ms','split','record','rmse_deg','geometry_pass','results'])
        for job, folder in done.items():
            delay = read_csv(folder / 'parameters.csv')[0]['delay_ms']
            for row in read_csv(folder / 'validation.csv'):
                writer.writerow([*job, delay, row['split'], Path(row['record']).parent.name,
                                 row['rmse_deg'], row.get('geometry_pass',''), folder])
    tmp.replace(OUT / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true')
    group.add_argument('--run', action='store_true')
    run = parser.parse_args().run
    os.chdir(ROOT)
    if run:
        OUT.mkdir(parents=True, exist_ok=True)
        lock = (OUT / 'queue.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Step 5 already running')
        (OUT / 'run.pid').write_text(f'{os.getpid()}\n')
    sys.path.insert(0, str(PACE))
    import fit_spi
    pending, done = [], {}
    for joint in RECORDS:
        for case in CASES:
            flags = options(joint, case)
            args = fit_spi.parse_args(flags + ['--check'])
            plan = fit_spi.prepare(args)
            if len(plan.cols) != 9 or len(plan.train) != 1:
                raise ValueError(f'Unexpected plan for {joint}/{case}')
            folder, ready = destination(joint, case, args)
            if ready:
                done[joint, case] = folder
                print(f'=== REUSE {joint}/{case} {folder} ===')
            else:
                pending.append((joint, case, flags, args, folder))
                print(f'=== PLAN {joint}/{case} {folder} ===')
    print(f'=== CHECK OK {len(done)} complete, {len(pending)} pending ===')
    if not run:
        return
    summarize(done)
    for i, (joint, case, flags, args, folder) in enumerate(pending, 1):
        tag = f'{i}/{len(pending)} {joint}/{case}'
        print(f'=== START {tag} ===', flush=True)
        cmd = [sys.executable, '-u', str(PACE / 'fit_spi.py'), *flags, '--output', str(folder)]
        result = subprocess.run(cmd, pass_fds=(lock.fileno(),))
        if result.returncode or not complete(folder, args):
            raise SystemExit(f'=== FAILED {tag} (exit {result.returncode}) ===')
        done[joint, case] = folder
        summarize(done)
        print(f'=== DONE {tag} ===', flush=True)
    print('=== ALL DONE ===')


if __name__ == '__main__':
    main()
