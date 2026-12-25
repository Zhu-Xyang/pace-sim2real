"""Shared grouping and recording checks; importable without starting Isaac Sim."""

import hashlib
import math
from pathlib import Path

import torch


def expand_fit_bounds(bounds, selected, factor, *, viscous_max=None, friction_max=None, bias_max=None):
    """Expand selected continuous parameters; leave frozen joints and delay intact."""
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("bounds_scale must be finite and >= 1")
    n = (bounds.shape[0] - 1) // 4
    if bounds.shape != (4 * n + 1, 2) or not selected or any(i < 0 or i >= n for i in selected):
        raise ValueError("Invalid bounds shape or selected joints")
    result = bounds.clone()
    if any(v is not None for v in (viscous_max, friction_max, bias_max)):
        if factor != 1:
            raise ValueError("Use either bounds_scale or explicit upper bounds")
        for block, upper in ((1, viscous_max), (2, friction_max)):
            if upper is None:
                continue
            idx = [block * n + i for i in selected]
            if not math.isfinite(upper) or (bounds[idx, 1] > upper).any():
                raise ValueError("Upper bounds must be finite and cannot narrow the search")
            result[idx, 1] = upper
        if bias_max is not None:
            idx = [3 * n + i for i in selected]
            if not math.isfinite(bias_max) or bias_max <= 0 or (bounds[idx].abs() > bias_max).any():
                raise ValueError("bias_max must be positive, finite and contain the original bias interval")
            result[idx, 0] = -bias_max
            result[idx, 1] = bias_max
        return result
    for block in range(4):
        idx = torch.tensor([block * n + i for i in selected], device=bounds.device)
        if block < 3:
            # Positive parameters: allow smaller armature and larger inertia/friction.
            result[idx, 0] = bounds[idx, 0] / factor
            result[idx, 1] = bounds[idx, 1] * factor
        else:
            center = bounds[idx].mean(dim=1)
            radius = (bounds[idx, 1] - bounds[idx, 0]) * factor / 2
            result[idx, 0] = center - radius
            result[idx, 1] = center + radius
    return result


def build_joint_groups(joint_order):
    groups = {"legs": [], "torso": [], "arms": []}
    for i, name in enumerate(joint_order):
        upper = name.upper()
        if any(k in upper for k in ("HIP_", "KNEE", "ANKLE_")):
            group = "legs"
        elif any(k in upper for k in ("TORSO", "WAIST")):
            group = "torso"
        elif any(k in upper for k in ("SHOULDER_", "ELBOW_", "WRIST_")):
            group = "arms"
        else:
            raise ValueError(f"Unrecognized joint: {name}")
        groups[group].append(i)
    return groups


def select_groups(group, joint_order):
    groups = build_joint_groups(joint_order)
    names = [g.strip() for g in group.split(",") if g.strip()]
    if names == ["all"]:
        return None, list(range(len(joint_order)))
    if not names or set(names) - groups.keys():
        raise ValueError("group must be all, legs, torso, arms, or comma-separated groups")
    names = [g for g in groups if g in names]
    # 空组必须显式报错：`--group legs,torso` 若不拦，torso 会被静默丢掉，
    # 跑出来的损失看起来正常、实际少了上半身（J12_TORSO_YAW 锁定后 torso 就是空组）。
    empty = [g for g in names if not groups[g]]
    if empty:
        raise ValueError(f"这些组在当前关节表里没有关节: {empty}；"
                         f"可用组: {[g for g in groups if groups[g]]}")
    indices = sorted(i for g in names for i in groups[g])
    if not indices:
        raise ValueError("Selected group has no joints")
    return names, indices


def default_anti_phase(t800pro, leg_sweep):
    """Standard suspended preview only. Old recordings retain their own phase."""
    return t800pro and leg_sweep == "hip_pitch"


def recording_name(group, delay_mode, leg_sweep="all", *, arm_sweep="all", anti_phase=False):
    suffix = "" if leg_sweep == "all" else f"_{leg_sweep}"
    if arm_sweep != "all":
        if group != "arms" or leg_sweep != "all" or arm_sweep not in ARM_JOINT_TYPES:
            raise ValueError("arm_sweep requires a shoulder or elbow pair and --group arms")
        suffix = f"_{arm_sweep}"
    if anti_phase:
        if group != "legs" or leg_sweep not in ("hip_pitch", "knee_pitch"):
            raise ValueError("anti_phase requires --group legs --leg_sweep hip_pitch or knee_pitch")
        suffix += "_anti_phase"
    return "chirp_data.pt" if group == "all" else f"chirp_{group.replace(',', '_')}_{delay_mode}{suffix}.pt"


def validate_robot(recorded, robot_name):
    """The two robots have identical joint names. Legacy untagged files predate T800 Pro."""
    source = recorded.get("robot_name")
    if source != robot_name and (source is not None or robot_name == "t800pro_sim"):
        raise ValueError(f"Robot mismatch: recording={source}, environment={robot_name}")


def configure_t800pro_hands(cfg, data=None, *, wrist_diagnostic=False):
    """Resolve the payload before creating the articulation. Legacy models had hands."""
    if cfg.sim2real.robot_name != "t800pro_sim":
        return None
    spawn = cfg.scene.robot.spawn
    record = data["experiment"] if data is not None else {}
    manifest = data.get("capture_manifest", {}) if data is not None else {}
    if data is None:
        hands = "with_hands" if wrist_diagnostic else "no_hands"
    else:
        hands = record.get("hand_configuration", manifest.get("hand_configuration", "with_hands"))
    if hands not in ("with_hands", "no_hands") or manifest.get("hand_configuration", hands) != hands:
        raise ValueError("Unknown or inconsistent T800 Pro hand configuration")
    if wrist_diagnostic:
        if hands == "no_hands":
            raise ValueError("Bare wrist-roll inertia unavailable for 26-DoF replay. Use the 22-DoF model.")
        print("[T800 Pro] 26-DoF wrist diagnostic uses the original model WITH hands")
        return hands
    directory = Path(spawn.asset_path).parent
    filename = "serial_t800pro_pace_22dof" + ("_no_hands" if hands == "no_hands" else "") + ".urdf"
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError("Run python scripts/pace/prepare_t800pro.py first")
    if record.get("asset", filename) != filename:
        raise ValueError("Hand configuration differs from recorded asset")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for recorded_hash in (record.get("urdf_sha256"), manifest.get("preview_urdf_sha256")):
        if recorded_hash and recorded_hash != digest:
            raise ValueError("T800 Pro recording and payload URDF differ")
    spawn.asset_path = str(path)
    usd_dir = directory.parent / "usd_locked"
    spawn.usd_dir = str(usd_dir / "no_hands" if hands == "no_hands" else usd_dir)
    print(f"[T800 Pro] {hands}: {filename}")
    return hands


def check_target_limits(commands, bias, limits, joint_order):
    """Compare physical targets in configuration order to the loaded articulation."""
    physical = commands + bias
    invalid = ~torch.isfinite(physical) | (physical < limits[:, 0]) | (physical > limits[:, 1])
    if invalid.any():
        frame, i = invalid.nonzero()[0].tolist()
        raise ValueError(f"Target plus encoder bias outside limits for {joint_order[i]} at sample {frame}: "
                         f"{physical[frame, i].item()} vs {limits[i].tolist()}")


LEG_JOINT_TYPES = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")


ARM_JOINT_TYPES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw")


def select_arm_sweep(joint_order, mode):
    """Select exactly one mirrored pair without relying on the articulation order."""
    if mode not in ARM_JOINT_TYPES:
        raise ValueError(f"Unknown arm sweep: {mode}")
    expected = {f"{mode.upper()}_{side}" for side in ("L", "R")}
    selected = [i for i, name in enumerate(joint_order) if name[4:] in expected]
    if len(selected) != 2 or {joint_order[i][4:] for i in selected} != expected:
        raise ValueError("Arm sweep requires exactly one left/right joint pair")
    return selected


def select_leg_sweep(joint_order, mode):
    """Select a bilateral joint pair or a legacy six-joint leg group."""
    kinds = {"hips": ("HIP_PITCH", "HIP_ROLL", "HIP_YAW"),
             "knee_ankle": ("KNEE_PITCH", "ANKLE_PITCH", "ANKLE_ROLL"),
             "all": tuple(k.upper() for k in LEG_JOINT_TYPES)}
    kinds.update({k: (k.upper(),) for k in LEG_JOINT_TYPES})
    if mode not in kinds:
        raise ValueError(f"Unknown leg sweep: {mode}")
    selected = [i for i, name in enumerate(joint_order)
                if name.endswith(("_L", "_R")) and name[4:-2] in kinds[mode]]
    expected = {f"{kind}_{side}" for kind in kinds[mode] for side in ("L", "R")}
    if len(selected) != len(expected) or {joint_order[i][4:] for i in selected} != expected:
        raise ValueError("Leg sweep requires exactly one left/right joint per selected type")
    return selected


def fit_delay_override(data, requested):
    """Select the real T800 Pro baseline without changing the recorded model."""
    if requested is not None:
        return requested
    record = data.get("experiment", {})
    if (record.get("robot_name") == "t800pro_sim"
            and record.get("runtime_simulation") is False and "gt" not in data):
        return "torque"
    return None


def configure_delay(env_cfg, mode):
    from pace_sim2real.utils.pace_actuator import PaceDCMotor, PaceDCMotorCmdDelay
    for actuator in env_cfg.scene.robot.actuators.values():
        actuator.class_type = PaceDCMotorCmdDelay if mode == "command" else PaceDCMotor


def sdk_robot_name(manifest):
    # Historical untagged captures predate the T800 Pro runner.
    robot = manifest.get("robot", "robot_s")
    if robot not in ("robot_s", "t800pro") or ("robot" not in manifest and manifest["sample_dt"] != .005):
        raise ValueError("Missing or unsupported SDK robot")
    return {"robot_s": "s800_sim", "t800pro": "t800pro_sim"}[robot]


def configure_recording_clock(cfg, record):
    """Use the recording grid for ordinary replay, including legacy 200 Hz."""
    dt = record.get("physics_dt", cfg.sim.dt)
    if dt not in (.002, .005) or record.get("decimation", 1) != 1 or record.get("sample_dt", dt) != dt:
        raise ValueError("Expected a 500 Hz or legacy 200 Hz recording")
    cfg.sim.dt = dt
    cfg.decimation = 1
    cfg.sim2real.bounds_params = cfg.sim2real.bounds_params.clone()
    cfg.sim2real.bounds_params[-1, 1] = round(.050 / dt)
    for actuator in cfg.scene.robot.actuators.values():
        actuator.max_delay = round(.050 / dt)


def configure_s800_multirate(cfg, recording, mode):
    """Legacy S800 only: align 5 ms measurements with a 2 ms PD update."""
    record = recording.get("experiment", {})
    if (record.get("runtime_simulation") is not False or "gt" in recording
            or record.get("robot_name", "s800_sim") != "s800_sim"
            or mode != "torque" or record.get("physics_dt") != .005 or record.get("decimation") != 1):
        raise ValueError("--multirate is only for legacy 200 Hz S800 torque replay. Omit it for 500 Hz.")
    from pace_sim2real.utils.pace_actuator import PaceDCMotor500Hz

    cfg.sim.dt = .001
    cfg.decimation = 5
    cfg.sim.render_interval = cfg.decimation
    # Fixed-base, suspended real recordings only. No network ground/sky assets.
    cfg.scene.ground = cfg.scene.sky_light = None
    cfg.sim2real.bounds_params = cfg.sim2real.bounds_params.clone()
    cfg.sim2real.bounds_params[-1, 1] = 50  # preserve 0..50 ms physical search window
    for actuator in cfg.scene.robot.actuators.values():
        actuator.class_type = PaceDCMotor500Hz
        actuator.max_delay = 50


def single_rate_metadata(dt, mode):
    return dict(physics_dt=dt, pd_dt=dt, sample_dt=dt, decimation=1,
                delay_step_ms=dt * 1000, delay_mode=mode)


def convert_delay_units(params, source_ms, target_ms):
    """Preserve the source actuator's effective integer delay when changing clocks."""
    if source_ms is None or source_ms == target_ms:
        return params
    delay_ms = int(params[-1].round().item()) * source_ms
    if delay_ms % target_ms:
        raise ValueError(f"{delay_ms} ms is not representable with {target_ms:g} ms steps")
    converted = params.clone()
    converted[-1] = delay_ms / target_ms
    return converted


def multirate_metadata():
    return dict(physics_dt=.001, pd_dt=.002, sample_dt=.005, decimation=5,
                delay_step_ms=1, pd_phase_ms=0, target_hold="zero_order", delay_mode="torque")


def group_chirp(dt, duration, rest, ramp, f0, f1, center, amplitude, selected):
    """All arrays use config joint order. Rest -> tapered linear chirp -> rest."""
    if dt <= 0 or duration <= 0 or rest < 0 or ramp < 0 or 2 * ramp > duration:
        raise ValueError("Require dt,duration>0, rest>=0 and 0<=2*ramp<=duration")
    if f0 <= 0 or torch.any(f1 < f0) or torch.any(f1 >= 0.5 / dt):
        raise ValueError("Chirp frequencies must satisfy 0<f0<=f1<Nyquist")
    n_rest, n_sweep = round(rest / dt), round(duration / dt)
    if n_sweep < 2:
        raise ValueError("Chirp needs at least two samples")
    time = torch.arange(n_sweep + 2 * n_rest, device=center.device) * dt
    # Avoid accumulating float32 phase error at the high-frequency end.
    t = torch.arange(n_sweep, device=center.device, dtype=torch.float64) * dt
    phase = 2 * torch.pi * (f0 * t[:, None] + (f1.double() - f0) * t[:, None] ** 2 / (2 * n_sweep * dt))
    window = torch.ones_like(t)
    if ramp:
        edge = torch.minimum(t, t[-1] - t).clamp(0, ramp) / ramp
        window = 0.5 - 0.5 * torch.cos(torch.pi * edge)
    commands = center.repeat(len(time), 1)
    commands[n_rest:n_rest + n_sweep, selected] += (
        (window[:, None] * torch.sin(phase[:, selected])).to(center.dtype) * amplitude[selected]
    )
    return time, commands


def truth_vector(data, joint_order):
    gt = data.get("gt")
    if gt is None or list(gt["joint_order"]) != list(joint_order):
        raise ValueError("This diagnostic needs recorded gt in the same joint order")
    return torch.cat([torch.as_tensor(gt[k]).cpu().flatten() for k in
                      ("armature", "damping", "friction", "bias")] +
                     [torch.tensor([float(gt["delay"])])])


def freeze_unfitted_truth(bounds, data, joint_order, selected, warm_start=None):
    """Sim-to-sim diagnostic: active parameters never use their truth as initialization."""
    result = bounds.mean(dim=1).cpu() if warm_start is None else warm_start.cpu().clone()
    truth = truth_vector(data, joint_order)
    n = len(joint_order)
    frozen = [j + block * n for block in range(4) for j in range(n) if j not in selected]
    result[frozen] = truth[frozen]
    if torch.any(result[frozen] < bounds.cpu()[frozen, 0]) or torch.any(result[frozen] > bounds.cpu()[frozen, 1]):
        raise ValueError("Frozen truth lies outside bounds; correct bounds before fitting")
    return result


def actuator_metadata(env, cfg, joint_ids, delay_mode):
    robot = env.unwrapped.scene["robot"]
    if sorted(robot.joint_names) != sorted(cfg.sim2real.joint_order):
        raise ValueError("Articulation and configured joint sets differ")
    spawn = cfg.scene.robot.spawn
    if hasattr(spawn, "asset_path"):
        path = Path(spawn.asset_path)
        asset = {"asset": path.name, "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if spawn.usd_dir:
            asset["usd_path"] = str(Path(spawn.usd_dir) / (spawn.usd_file_name or path.with_suffix(".usd").name))
    else:
        asset = {"asset": spawn.usd_path}
    values = {key: torch.zeros(robot.num_joints) for key in ("kp", "kd", "effort_limit", "velocity_limit")}
    for actuator in robot.actuators.values():
        indices = actuator.joint_indices
        if isinstance(indices, torch.Tensor):
            indices = indices.cpu()
        for key, attr in (("kp", "stiffness"), ("kd", "damping"),
                          ("effort_limit", "effort_limit"), ("velocity_limit", "velocity_limit")):
            values[key][indices] = getattr(actuator, attr)[0].detach().cpu()
    return {
        "delay_mode": delay_mode, "physics_dt": cfg.sim.dt, "decimation": cfg.decimation,
        "self_collisions": cfg.scene.robot.spawn.articulation_props.enabled_self_collisions,
        "robot_name": cfg.sim2real.robot_name, **asset,
        **{key: value[joint_ids.cpu().long()] for key, value in values.items()},
    }


def validate_recording(data, joint_order, selected, current, *, allow_fixture_contact=False,
                       allow_real_delay_override=False, s800_multirate=False):
    if (data.get("experiment", {}).get("actual_clearance") or {}).get("passed") is False:
        raise ValueError("Recording failed leg clearance checks; redesign and recollect before fitting")
    # fit 环境不建支架；接触过支架的数据没有对应接触力模型，默认拒收。
    fixture = data.get("experiment", {}).get("fixture") or {}
    if fixture.get("contact_detected") and not allow_fixture_contact:
        raise ValueError("Recording contacted the fixture; fit does not model it. "
                         "Redesign/recollect, or pass --allow_fixture_contact to inspect anyway.")
    if data.get("joint_names", joint_order) != list(joint_order):
        raise ValueError("Recording joint order differs from environment")
    for key in ("dof_pos", "des_dof_pos"):
        if data[key].shape != (len(data["time"]), len(joint_order)) or not torch.isfinite(data[key]).all():
            raise ValueError(f"Invalid shape or nonfinite values in {key}")
    time = data["time"].cpu().double()
    dt = current["physics_dt"] * current["decimation"]
    if len(time) < 2 or not torch.allclose(time[1:] - time[:-1], torch.full_like(time[1:], dt), atol=2e-6, rtol=1e-4):
        raise ValueError("Recording sampling interval differs from environment step_dt")
    if "excited" in data and not {joint_order[j] for j in selected} <= set(data["excited"]):
        raise ValueError("Requested fit includes unexcited joints; select the matching --group")
    recorded = data.get("experiment", {})
    if s800_multirate and (
        recorded.get("runtime_simulation") is not False or "gt" in data
        or recorded.get("robot_name", "s800_sim") != "s800_sim"
        or (recorded.get("physics_dt"), recorded.get("decimation")) != (.005, 1)
        or (current["physics_dt"], current["decimation"], current["delay_mode"]) != (.001, 5, "torque")
    ):
        raise ValueError("Expected legacy 5 ms S800 samples with five 1 ms torque replay steps")
    for key in ("delay_mode", "physics_dt", "decimation", "self_collisions", "asset", "urdf_sha256"):
        if s800_multirate and key in ("physics_dt", "decimation"):
            continue  # the two grids and sample timestamps were checked above
        if key in recorded and recorded[key] != current.get(key):
            if (key == "delay_mode" and allow_real_delay_override
                    and recorded.get("runtime_simulation") is False and "gt" not in data):
                print(f"[experiment] Real recording delay model override: {recorded[key]} -> {current[key]}; source metadata unchanged")
                continue
            raise ValueError(f"Recording/environment mismatch: {key}")
    for key in ("kp", "kd", "effort_limit", "velocity_limit"):
        if key in recorded and not torch.allclose(recorded[key].cpu(), current[key].cpu()):
            raise ValueError(f"Recording/environment mismatch: {key}")
