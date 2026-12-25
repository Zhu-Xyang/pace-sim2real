"""Training host only: export the finished T800 Pro designs to an EngineAI SDK checkout.

Default compares exports without writing to the SDK. No simulation, training or robot I/O.
"""
import argparse
from datetime import datetime
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('plans', 'plans_idtd', 'plans_idtd_seated', 'plans_ankle_hold', 'plans_coupled')


def generate(stage, tools):
    sys.path.insert(0, str(tools))
    import sync_from_pace as base
    import sync_idtd as idtd
    import sync_ankle_hold as ankle
    import sync_coupled as coupled

    model = base.digest(ROOT/'assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf')
    from experiment_utils import LEG_JOINT_TYPES, ARM_JOINT_TYPES
    for pair in (*LEG_JOINT_TYPES, *ARM_JOINT_TYPES):
        base.validate_sample(base.preview_path(ROOT/'data/t800pro_sim', pair), pair, model)
    subprocess.run([sys.executable, '-B', tools/'sync_from_pace.py', '--pace-root', ROOT,
                    '--output', stage/'plans'], check=True)
    subprocess.run([sys.executable, '-B', tools/'verify.py', stage/'plans', '--require-all',
                    '--sdk-root', tools.parents[2]], check=True)
    # The three generators share sync_idtd.BASE. Bind it to this batch, never yesterday's plans.
    idtd.BASE = stage/'plans'
    idtd.build(ROOT, stage)
    ankle.build(ROOT, stage/'plans_ankle_hold')
    coupled.build(ROOT, stage/'plans_coupled')


def inventory(folder):
    import hashlib
    return {p.relative_to(folder):hashlib.sha256(p.read_bytes()).digest()
            for p in folder.rglob('*') if p.is_file()}


def publish(tools, stage, archive, names):
    archive.mkdir(parents=True)
    for name in names:
        if (tools/name).is_symlink():
            raise ValueError(f'Unexpected symlink {tools/name}')
    moved, added = [], []
    try:
        for name in names:
            if (tools/name).exists():
                (tools/name).rename(archive/name)
                moved.append(name)
            (stage/name).rename(tools/name)
            added.append(name)
    except BaseException:
        for name in reversed(added):
            (tools/name).rename(stage/name)
        for name in reversed(moved):
            (archive/name).rename(tools/name)
        raise
    print('Old SDK plans saved in', archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-root', type=Path, default=ROOT.parent/'engineai_robotics_native_sdk')
    parser.add_argument('--publish', action='store_true', help='Replace changed exports and keep a dated backup')
    args = parser.parse_args()
    sdk = args.sdk_root.resolve()
    tools = sdk/'tools/sys_id/t800pro_500hz'
    if not (tools/'sync_from_pace.py').is_file():
        parser.error(f'SDK not found at {tools}')
    logs = sdk/'logs/sys_id/t800pro_500hz'
    if args.publish:
        sys.path.insert(0, str(tools))
        import sync_from_pace as base
        base.branch_check(ROOT)
        logs.mkdir(parents=True, exist_ok=True)
        lock = (logs/'batch.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with tempfile.TemporaryDirectory(dir=logs if args.publish else None) as tmp:
        stage = Path(tmp)
        old = {name:inventory(tools/name) for name in FAMILIES}
        generate(stage, tools)
        changed = [name for name in FAMILIES if old[name] != inventory(stage/name)]
        if not changed:
            print('All 28 SDK designs match the PACE exports.')
            return
        print('Changed:', ', '.join(changed))
        if not args.publish:
            raise SystemExit('Comparison only. SDK unchanged.')
        base.branch_check(ROOT)
        if any(inventory(tools/name) != old[name] for name in FAMILIES):
            raise SystemExit('SDK changed during export. Stopped before publishing.')
        publish(tools, stage, logs/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'previous', changed)


if __name__ == '__main__':
    main()
