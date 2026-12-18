"""Read the two real S800 Hip Roll holdouts for segmented PACE validation.

mid_kp uses the same reference as Step 2.5. holder changes the chirp, the
hip-pitch and ankle-roll holds, and the elbow-yaw damping gains. Replay its
own full-body commands and gains, and report it separately.
"""
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT


HOLDOUTS = {
    "mid_kp": ("1794817818050394397_4592_hip_roll_scale_90_hang", 3., .37, .27),
    "holder": ("1794399077802794055_1887_hip_roll_on_holder", 4., .40, .30),
}


def extra_recordings(names, ix):
    """Return CPU records in mid_kp, holder order with Step 2.5 recording paths."""
    names, ix = list(names), [int(i) for i in ix]
    hips = ["J01_HIP_ROLL_L", "J07_HIP_ROLL_R"]
    if len(names) != 22 or ix != [names.index(j) for j in hips]:
        raise ValueError("Expected both S800 hip rolls in left/right order")
    records = {}
    for label, (uid, end_hz, center, amplitude) in HOLDOUTS.items():
        path = ROOT / f"data/s800_real/chirp_{uid}/pace_hip_roll_command.pt"
        d = torch.load(path, map_location="cpu", weights_only=True)
        rec, quality, manifest = d["experiment"], d["quality"], d["capture_manifest"]
        if (d["joint_names"] != names or d["excited"] != hips
                or d["capture_status"]["result"] != "complete"
                or quality["partial_diagnostic"] is not False or quality["missing_tail_samples"] != 0
                or quality["samples"] != 4400 or quality["planned_samples"] != 4400
                or rec["leg_sweep"] != "hip_roll" or rec["runtime_simulation"] is not False
                or manifest["runtime_simulation"] is not False or "gt" in d
                or rec["physics_dt"] != .005 or rec["decimation"] != 1
                or manifest["sample_dt"] != .005 or manifest["sample_count"] != 4400
                or not manifest["sample_semantics"].startswith("joint state sampled before publishing")):
            raise ValueError(f"Unexpected real recording: {path}")
        time = d["time"].double()
        if time.shape != (4400,) or not torch.allclose(
                time, torch.arange(4400, dtype=torch.float64) * .005, atol=2e-6, rtol=0):
            raise ValueError(f"Expected a 200 Hz sample grid: {path}")
        for field in ("dof_pos", "dof_vel", "des_dof_pos"):
            if d[field].shape != (4400, 22) or not torch.isfinite(d[field]).all():
                raise ValueError(f"Invalid {field}: {path}")
        for field, pair in (("kp", [200., 200.]), ("kd", [22.565, 22.565]),
                            ("center_rad", [center, -center]),
                            ("signed_amplitude_rad", [amplitude, -amplitude]),
                            ("f1_per_joint", [end_hz, end_hz])):
            v = rec[field]
            if (v.shape != (22,) or not torch.isfinite(v).all()
                    or not torch.allclose(v[ix], v.new_tensor(pair), rtol=0, atol=1e-6)):
                raise ValueError(f"Unexpected {field}: {path}")
        d["recording_path"] = str(path)
        records[label] = d
    return records
