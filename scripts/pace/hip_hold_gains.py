"""Per-run hold gains for split leg excitation (no simulator imports)."""
import math
import re


def apply_hip_hold_gains(actuator, joint_names, mode, kp=None, kd=None):
    if kp is None and kd is None:
        return
    if mode != 'knee_pitch':
        raise ValueError('Hip hold gain overrides require --leg_sweep knee_pitch')
    # The full articulation can include wrists owned by a separate actuator.
    patterns = actuator.joint_names_expr
    if isinstance(patterns, str):
        patterns = [patterns]
    joint_names = [name for name in joint_names
                   if any(re.fullmatch(pattern, name) for pattern in patterns)]
    updates = {}
    for attr, values in (('stiffness', kp), ('damping', kd)):
        if values is None:
            continue
        if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Hip gains must be three finite nonnegative values: pitch roll yaw')
        original = getattr(actuator, attr)
        resolved = {}
        for name in joint_names:
            if isinstance(original, dict):
                matches = [value for pattern, value in original.items() if re.fullmatch(pattern, name)]
                if len(matches) != 1:
                    raise ValueError(f'Ambiguous or missing {attr} for {name}')
                resolved[name] = matches[0]
            else:
                resolved[name] = original
        for kind, value in zip(('HIP_PITCH', 'HIP_ROLL', 'HIP_YAW'), values):
            pair = [n for n in joint_names if n[4:-2] == kind and n.endswith(('_L', '_R'))]
            if len(pair) != 2:
                raise ValueError(f'Expected left/right {kind}')
            for name in pair:
                resolved[name] = float(value)
        updates[attr] = resolved
    for attr, values in updates.items():
        setattr(actuator, attr, values)


def apply_stand_holds(actuator, joint_names, mode, stand):
    """Keep sweep gains on the excited pair and use stand gains for selected holds."""
    held_types = {"hip_yaw": ("HIP_PITCH", "HIP_ROLL"), "hip_pitch": ("HIP_ROLL", "HIP_YAW")}
    if mode == "arms":
        from experiment_utils import LEG_JOINT_TYPES
        held_types["arms"] = tuple(k.upper() for k in LEG_JOINT_TYPES)
    if mode not in (*held_types, "knee_pitch"):
        raise ValueError(f"Unsupported stand hold: {mode}")
    for attr, key in (("stiffness", "kp"), ("damping", "kd")):
        original = getattr(actuator, attr)
        values = {}
        for name in joint_names:
            kind = name[4:-2]
            if mode == "knee_pitch" and kind in ("ANKLE_PITCH", "ANKLE_ROLL"):
                # Keep the low ankle gains for hanging knee trials.
                kp, kd = (90., 1.) if kind == "ANKLE_PITCH" else (17.16, .5)
                values[name] = kp if key == "kp" else kd
            elif (mode == "knee_pitch" and kind != "KNEE_PITCH") or kind in held_types.get(mode, ()):
                values[name] = float(stand[name][key])
            else:
                matches = ([v for pattern, v in original.items() if re.fullmatch(pattern, name)]
                           if isinstance(original, dict) else [original])
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous sweep gain: {attr} {name}")
                values[name] = matches[0]
        setattr(actuator, attr, values)
