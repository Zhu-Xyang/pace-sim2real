"""Load complete 200 Hz S800 recordings without depending on Isaac Sim."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from experiment_utils import LEG_JOINT_TYPES, select_leg_sweep
from wrist_diagnostic import WRISTS


ROOT = Path(__file__).resolve().parents[3]
DT = .005


def _resolve(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path if (ROOT / path).exists() else ROOT / "data" / path
    if path.is_dir():
        # Exclude interrupted prefixes, alternate delay exports and truncated sweeps.
        filenames = [f"pace_{kind}_command.pt" for kind in LEG_JOINT_TYPES] + ["pace_arms_command_wrist26.pt"]
        matches = [path / name for name in filenames if (path / name).is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one complete S800 command export in {path}, found {len(matches)}")
        path = matches[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def _check_record(d, path):
    exp, manifest, quality = d["experiment"], d["capture_manifest"], d["quality"]
    names, excited = d["joint_names"], set(d["excited"])
    if quality.get("partial_diagnostic") or quality.get("diagnostic_only"):
        raise ValueError("Interrupted or diagnostic-only recording")
    samples = manifest["sample_count"]
    # The SDK rounds the sweep and each of the two rest periods independently.
    planned = round(manifest["duration"]/DT) + 2*round(manifest["rest"]/DT)
    if (not isinstance(samples, int) or samples < 2 or samples != planned
            or exp["duration"] != manifest["duration"] or exp["rest"] != manifest["rest"]
            or quality["samples"] != samples or quality.get("planned_samples", samples) != samples
            or quality.get("recorded_samples", samples) != samples or quality.get("excluded_recorded_samples", 0)):
        raise ValueError("Recording length differs from the planned sweep")
    if ("gt" in d or manifest["robot"] != "robot_s" or manifest["runtime_simulation"] is not False
            or exp["runtime_simulation"] is not False or exp["delay_mode"] != "command"
            or exp["group"] != manifest["group"] or exp.get("partial_recording")
            or quality.get("complete") is False or quality.get("missing_tail_samples", 0) != 0
            or d.get("capture_status", {}).get("result", "complete") != "complete"):
        raise ValueError("Expected a complete real S800 command recording")
    if (not manifest["sample_semantics"].startswith("joint state sampled before publishing")
            or not manifest["command_semantics"].startswith("q_des; qd_des=0; tau_ff=0")
            or quality.get("pre_step_state", True) is not True
            or (manifest["sample_dt"], exp["physics_dt"], exp["decimation"]) != (DT, DT, 1)):
        raise ValueError("Expected pre-step positions, zero target velocity and 200 Hz commands")

    base = manifest["joint_names"]
    if len(base) != 22 or len(set(base)) != 22 or sorted(base) != base:
        raise ValueError("Invalid S800 joint order")
    if exp["group"] == "arms":
        # These exports preserve four wrist feedback channels. The original
        # 22-joint manifest and capture result live separately from the export.
        expected = {j for j in base if "SHOULDER_" in j or "ELBOW_" in j}
        status = path.with_name("status.yaml").read_bytes()
        if (quality["export_profile"] != "wrist_hold_26dof" or quality["pre_step_state"] is not True
                or names != sorted(base + list(WRISTS)) or len(expected) != 10
                or b"result: complete" not in status.splitlines()
                or hashlib.sha256(status).hexdigest() != quality["source_sha256"]["status.yaml"]):
            raise ValueError("Invalid 26-DoF wrist-hold capture or status")
    elif exp["group"] == "legs":
        kind = exp["leg_sweep"]
        expected = {base[i] for i in select_leg_sweep(base, kind)}
        if (quality["export_profile"] != "real_split_leg_22dof" or quality["partial_diagnostic"] is not False
                or d["capture_status"]["result"] != "complete" or quality["planned_samples"] != samples
                or names != base or kind not in LEG_JOINT_TYPES or manifest["joint_type"].lower() != kind):
            raise ValueError("Invalid 22-DoF split-leg capture")
    else:
        raise ValueError("Unsupported recording group")
    if excited != expected or len(d["excited"]) != len(expected) or excited != set(manifest["excited"]):
        raise ValueError("Excited joints disagree with the capture profile")

    for field in ("time", "time_actual", "monotonic_time"):
        if d[field].shape != (samples,) or not torch.isfinite(d[field]).all():
            raise ValueError(f"Invalid {field}")
    grid = torch.arange(samples, dtype=torch.float64) * DT
    actual, stamps = d["time_actual"].double(), d["monotonic_time"].double()
    if (not torch.allclose(d["time"].double(), grid, atol=2e-6, rtol=0)
            or not torch.allclose(stamps-stamps[0], actual, atol=2e-6, rtol=0)
            or not (actual.diff() > 0).all()):
        raise ValueError("Invalid time grid or nonmonotonic time stamps")
    for field in ("dof_pos", "dof_vel", "des_dof_pos", "dof_torque"):
        if field == "dof_torque" and field not in d:
            continue
        if d[field].shape != (samples, len(names)) or not torch.isfinite(d[field]).all():
            raise ValueError(f"Invalid {field}")
    for field in ("kp", "kd", "center_rad", "signed_amplitude_rad", "f1_per_joint"):
        x = exp[field]
        if x.shape != (len(names),) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {field}")
        if not torch.allclose(x[[names.index(n) for n in base]], x.new_tensor(manifest[field])):
            raise ValueError(f"{field} disagrees with capture manifest")
        if field in ("kp", "kd"):
            full = manifest["full_joint_names"]
            gains = x.new_tensor([manifest["full_"+field][full.index(n)] for n in names])
            if (x <= 0).any() or not torch.allclose(x, gains):
                raise ValueError(f"Invalid recorded PD gains for {field}")


def load_records(paths: list[str | Path]) -> list[dict]:
    """Resolve files or directories in caller order, keeping each acquisition once."""
    if not paths:
        raise ValueError("Provide at least one recording")
    records, files, sources, signals = [], set(), set(), set()
    for value in paths:
        path = _resolve(value)
        if path in files:
            raise ValueError(f"Duplicate recording path: {path}")
        d = torch.load(path, map_location="cpu", weights_only=True)
        try:
            _check_record(d, path)
            source = d["quality"]["source_sha256"]["raw.csv"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError, OverflowError) as exc:
            raise ValueError(f"Invalid S800 recording {path}: {exc}") from exc
        if records and d["joint_names"] != records[0]["joint_names"]:
            raise ValueError("Recordings require the same joint order and model")
        # Different PD experiments intentionally share identical target waveforms.
        signal = hashlib.sha256(d["dof_pos"].numpy().tobytes()).digest()
        if source in sources or signal in signals:
            raise ValueError(f"Duplicate acquisition or measured trajectory: {path}")
        files.add(path)
        sources.add(source)
        signals.add(signal)
        d["recording_path"] = str(path)
        records.append(d)
    return records


def select_joints(records: list[dict], joint: str | None = None) -> list[int]:
    """Resolve full names, bilateral joint types or arms in model order."""
    if not records:
        raise ValueError("Provide at least one recording")
    names = records[0]["joint_names"]
    if any(d["joint_names"] != names for d in records):
        raise ValueError("Cannot mix joint orders")
    sets = [set(d["excited"]) for d in records]
    if joint is None or joint.strip().lower() == "auto":
        if any(s != sets[0] for s in sets):
            raise ValueError("Excited sets differ, select a common subset explicitly")
        selected = sets[0]
    else:
        selected = set()
        for part in joint.split(","):
            key = part.strip().upper()
            matches = {n for n in names if key in (n, n[4:-2])
                       or (key == "ARMS" and ("SHOULDER_" in n or "ELBOW_" in n))}
            if not key or not matches:
                raise ValueError(f"Unknown joint selector: {part!r}")
            selected.update(matches)
    if not selected or not selected <= set(names).intersection(*sets):
        raise ValueError("Every selected joint must be excited in every recording")
    return [i for i, name in enumerate(names) if name in selected]


def default_prior(record: dict) -> Path:
    """Choose the XML prior matching the full recording profile, including frozen joints."""
    exp = record["experiment"]
    profile = "arms_wrist26" if exp["group"] == "arms" else exp["leg_sweep"]
    path = ROOT / "data" / "priors" / f"{profile}_unfitted_xml.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
