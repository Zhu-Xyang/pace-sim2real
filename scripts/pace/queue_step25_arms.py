"""Wait without loading Isaac/CUDA. Start arms only after a verified hip run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def ready(path):
    status = (path / "status.txt").read_text().strip()
    return (status.endswith(" DONE 1000/1000, 27 cross-replays")
            and (path / "final_cross.pt").is_file() and (path / "final_cross.pt").stat().st_size > 0)


def wait_for_hip(unit, hip):
    while True:
        result = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
        state = result.stdout.strip()
        if state in ("active", "activating", "deactivating", "reloading"):
            time.sleep(30)
            continue
        # Transient successful units can already be garbage collected.
        if state in ("inactive", "unknown") and ready(hip):
            return
        raise RuntimeError(f"Hip Roll did not complete normally ({state} {result.stderr.strip()}). Arms cancelled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("unit")
    parser.add_argument("hip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or not (args.hip / "status.txt").is_file():
        parser.error("Expected an existing hip run and an unused arms output directory")
    print(f"Waiting for {args.unit} and {args.hip}/final_cross.pt", flush=True)
    wait_for_hip(args.unit, args.hip)
    script = Path(__file__).resolve().with_name("hip_roll_step25.py")
    os.execv(sys.executable, [sys.executable, "-u", str(script), "--headless", "--device", "cuda:0",
                             "--profile", "arms", "--iterations", "1000", "--population", "256",
                             "--output", str(args.output)])
