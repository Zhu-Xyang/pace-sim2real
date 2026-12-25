"""S800 and T800 Pro excitation centers and signed amplitudes, both in radians."""

import numpy as np
import torch

from s800_clearance import with_midpoints

# 500 Hz single-pair retests after the Dec 20 capture. Keep the entire
# pitch excursion forward of neutral, including when the pair is anti-phase.
T800PRO_FORWARD_HIPS = ("hip_pitch", "hip_yaw")
T800PRO_HIP_FREQUENCY_HZ = 2.0


def t800pro_hip_frequency_hz(mode, *, fixture):
    """Cap only the excited pair of a forward hip sweep."""
    return 1.75 if fixture and mode == "hip_pitch" else T800PRO_HIP_FREQUENCY_HZ


def nominal_motion(joint_names, *, hold_arms_outward=False):
    # Explicit centers preserve the former bias*direction*scale pose. Changing an
    # amplitude below no longer moves the center. Encoder bias is a separate value.
    #
    # Arm baseline updated on 2026-11-15: all shoulder/elbow amplitudes
    # are 75% of the original October simulation; wrists are not excited.
    # Previous baseline recording: chirp_arms_wrist26_shoulder80_kp40_kd7.pt;
    # despite its filename, recorded wrist gains are Kp=20, Kd=1.
    # Leg fixture trajectory below is retained. To reproduce the full recording
    # (including its historical leg hold pose), use the shoulder80 trajectory plan.
    # hold_arms_outward remains the separate arm hold pose for leg experiments.
    centers = {"HIP_PITCH": -.55, "HIP_ROLL": .16, "HIP_YAW": 0., "KNEE_PITCH": .10,
               "ANKLE_PITCH": .10, "ANKLE_ROLL": 0.,
               "SHOULDER_PITCH": 0., "SHOULDER_ROLL": .4156, "SHOULDER_YAW": 0.,
               "ELBOW_PITCH": -.3012, "ELBOW_YAW": 0., "WRIST_PITCH": 0., "WRIST_ROLL": 0.}
    amplitudes = {"HIP_PITCH": -.15, "HIP_ROLL": .10, "HIP_YAW": .02, "KNEE_PITCH": .04,
                  "ANKLE_PITCH": .04, "ANKLE_ROLL": .02,
                  "SHOULDER_PITCH": .2625, "SHOULDER_ROLL": .225, "SHOULDER_YAW": .1875,
                  "ELBOW_PITCH": .225, "ELBOW_YAW": .1125, "WRIST_PITCH": 0., "WRIST_ROLL": 0.}
    if hold_arms_outward:
        centers.update(SHOULDER_ROLL=.80, ELBOW_PITCH=-.30, WRIST_ROLL=0.)
    mirrored = {"HIP_ROLL", "HIP_YAW", "ANKLE_ROLL", "SHOULDER_ROLL", "SHOULDER_YAW", "ELBOW_YAW", "WRIST_ROLL"}
    center, amplitude = [], []
    for name in joint_names:
        kind = name[4:-2] if name.endswith(("_L", "_R")) else name[4:]
        if kind == "TORSO_YAW":
            center.append(0.)
            amplitude.append(.4)
        else:
            sign = -1 if name.endswith("_R") and kind in mirrored else 1
            center.append(sign * centers[kind])
            amplitude.append(sign * amplitudes[kind])
    return torch.tensor(center), torch.tensor(amplitude)


def apply_t800pro_elbows(joint_names, selected, center, amplitude, scale=1.):
    """Rest at pd_stand zero or excite flexion only, without targeting hyperextension."""
    for i, name in enumerate(joint_names):
        if name[4:-2] == "ELBOW_PITCH":
            swing = .45 * scale if i in selected else 0.
            center[i], amplitude[i] = -swing, swing


def hold_standing_legs(joint_names, center, amplitude):
    """T800 Pro pd_stand sets all twelve leg targets to zero during arm sweeps."""
    from experiment_utils import select_leg_sweep
    legs = select_leg_sweep(joint_names, "all")
    center[legs] = 0.
    amplitude[legs] = 0.


def split_leg_motion(joint_names, mode, hip_pitch_hold=-0.8, *, reversed_holder=False, knee_yaw_out=False,
                     t800pro=False, anti_phase=None, fixture=False):
    """Two separate recordings; distal amplitudes match the October scale x0.8 data.

    Hip lift is a static initial/hold pose, not an automatically validated entry path.
    """
    from experiment_utils import LEG_JOINT_TYPES, default_anti_phase
    if anti_phase is None:
        anti_phase = default_anti_phase(t800pro, mode) and not reversed_holder and not fixture
    if anti_phase and (not t800pro or mode not in ("hip_pitch", "knee_pitch") or fixture or reversed_holder or knee_yaw_out):
        raise ValueError("anti_phase requires a T800 Pro hip_pitch or knee_pitch sweep in the standard pose")
    pair_mode = mode if mode in LEG_JOINT_TYPES else None
    if mode not in ("hips", "knee_ankle", *LEG_JOINT_TYPES):
        raise ValueError("mode must be hips or knee_ankle")
    if not np.isfinite(hip_pitch_hold) or hip_pitch_hold >= 0:
        raise ValueError("hip_pitch_hold must be finite and negative (forward lift)")
    # 单位 rad；centers 是摆动中心，amplitudes 是带方向的幅值。
    # 以下填写左侧参数，右侧 roll/yaw 在循环中自动镜像。
    # amplitude=0 表示 PD 保持该中心位置，不是机械锁定。
    if mode == "hips" or (pair_mode and pair_mode.startswith("hip_")):
        # 髋部扫频：保持向前、向外；当前 yaw 幅值为 0.15。
        centers = {"HIP_PITCH": -.55, "HIP_ROLL": .24, "HIP_YAW": 0.,
                   "KNEE_PITCH": .10, "ANKLE_PITCH": .10, "ANKLE_ROLL": 0.,
                   "SHOULDER_PITCH": 0., "SHOULDER_ROLL": .80, "SHOULDER_YAW": 0.,
                   "ELBOW_PITCH": -.30, "ELBOW_YAW": 0.,
                   "WRIST_PITCH": 0., "WRIST_ROLL": 0., "TORSO_YAW": 0.}
        amplitudes = {"HIP_PITCH": -.30, "HIP_ROLL": .18, "HIP_YAW": .15,
                      "KNEE_PITCH": 0., "ANKLE_PITCH": 0., "ANKLE_ROLL": 0.,
                      "SHOULDER_PITCH": 0., "SHOULDER_ROLL": 0., "SHOULDER_YAW": 0.,
                      "ELBOW_PITCH": 0., "ELBOW_YAW": 0.,
                      "WRIST_PITCH": 0., "WRIST_ROLL": 0., "TORSO_YAW": 0.}
        excited = {"HIP_PITCH", "HIP_ROLL", "HIP_YAW"}
    else:  # knee_ankle
        # 膝踝扫频：hip_pitch 保持抬腿角度，膝踝采用历史仿真幅值。
        centers = {"HIP_PITCH": hip_pitch_hold, "HIP_ROLL": .16, "HIP_YAW": 0.,
                   "KNEE_PITCH": .4184, "ANKLE_PITCH": 0., "ANKLE_ROLL": -.007308,
                   "SHOULDER_PITCH": 0., "SHOULDER_ROLL": .80, "SHOULDER_YAW": 0.,
                   "ELBOW_PITCH": -.30, "ELBOW_YAW": 0.,
                   "WRIST_PITCH": 0., "WRIST_ROLL": 0., "TORSO_YAW": 0.}
        amplitudes = {"HIP_PITCH": 0., "HIP_ROLL": 0., "HIP_YAW": 0.,
                      "KNEE_PITCH": .40, "ANKLE_PITCH": .2176, "ANKLE_ROLL": .084,
                      "SHOULDER_PITCH": 0., "SHOULDER_ROLL": 0., "SHOULDER_YAW": 0.,
                      "ELBOW_PITCH": 0., "ELBOW_YAW": 0.,
                      "WRIST_PITCH": 0., "WRIST_ROLL": 0., "TORSO_YAW": 0.}
        excited = {"KNEE_PITCH", "ANKLE_PITCH", "ANKLE_ROLL"}

    if pair_mode:
        # Six deployment groups: each type excites its left/right pair only.
        excited = {pair_mode.upper()}
        if pair_mode == "hip_pitch":
            # Original unscaled October amplitude: 0.5 rad, centered at zero.
            # Fold knees to lift feet; PD hold is not a mechanical lock.
            # This pose and the actual response still need fixture collision review.
            centers.update(HIP_PITCH=0., HIP_ROLL=.30, HIP_YAW=0.,
                           KNEE_PITCH=2.10, ANKLE_PITCH=0., ANKLE_ROLL=0.)
            amplitudes["HIP_PITCH"] = .50
        elif pair_mode == "hip_roll":
            # Natural hanging legs; outward center with 90% historical amplitude.
            # Left range [0.10, 0.64], right mirrored; target clearance only.
            centers.update(HIP_PITCH=0., HIP_ROLL=.37, HIP_YAW=0.,
                           KNEE_PITCH=0., ANKLE_PITCH=0., ANKLE_ROLL=0.)
            amplitudes["HIP_ROLL"] = .27
        elif pair_mode == "hip_yaw":
            # Hanging preview: straight legs, slight outward hold (0.15 rad/side).
            # Original October yaw amplitude: +/-0.70 rad, no scale reduction.
            # Outward targets alone do not guarantee clearance under PD tracking.
            centers.update(HIP_PITCH=0., HIP_ROLL=.15, HIP_YAW=0.,
                           KNEE_PITCH=0., ANKLE_PITCH=0., ANKLE_ROLL=0.)
            amplitudes["HIP_YAW"] = .70
        elif pair_mode == "knee_pitch":
            # Holder candidate: retain knee flexion throughout [1.50, 2.35] rad.
            # Match the dedicated PD-stand entry pose; clearance needs preview.
            centers.update(HIP_PITCH=0., HIP_ROLL=.20, HIP_YAW=0.,
                           KNEE_PITCH=1.925, ANKLE_PITCH=0., ANKLE_ROLL=0.)
            amplitudes["KNEE_PITCH"] = .425
        elif pair_mode in ("ankle_pitch", "ankle_roll"):
            # Shared hanging ankle pose: straight legs, slight outward hip hold.
            # Preserve original October ankle centers/amplitudes; hip_pitch_hold
            # is unused for these single-pair profiles.
            centers.update(HIP_PITCH=0., HIP_ROLL=.15, HIP_YAW=0.,
                           KNEE_PITCH=0., ANKLE_PITCH=0., ANKLE_ROLL=-.009135)
            amplitudes.update(ANKLE_PITCH=.272, ANKLE_ROLL=.105)
        amplitudes = {kind: value if kind in excited else 0.
                      for kind, value in amplitudes.items()}

    if t800pro:
        centers["ELBOW_PITCH"] = 0.
        if mode == "hip_pitch":
            centers.update(HIP_YAW=0., KNEE_PITCH=0.)
            if fixture and not reversed_holder:
                # Reduce travel at both ends without changing the entry pose.
                centers.update(HIP_PITCH=-.45, HIP_ROLL=.42)
                amplitudes["HIP_PITCH"] = .11
            else:
                centers.update(HIP_PITCH=-.40, HIP_ROLL=.30)
                amplitudes["HIP_PITCH"] = .18
        elif mode == "hip_yaw":
            # Halve the previous 0.56 rad yaw sweep and keep pitch forward.
            centers.update(HIP_PITCH=-.18, HIP_ROLL=.35)
            amplitudes["HIP_YAW"] = .28
        elif mode == "hips":
            centers["HIP_ROLL"] = .32
        elif mode == "knee_pitch":
            # Preserve at least .03 rad of travel below the 2.355 rad upper limit.
            amplitudes["KNEE_PITCH"] = .40

    if reversed_holder:
        if mode not in ("hip_pitch", "knee_pitch"):
            raise ValueError("reversed_holder requires hip_pitch or knee_pitch")
        # Upright robot turned 180 degrees relative to the stationary holder.
        # Candidate clearance pose, not a hardware-validated entry trajectory.
        centers.update(HIP_PITCH=0., HIP_ROLL=.20, HIP_YAW=0.,
                       KNEE_PITCH=.75, ANKLE_PITCH=0., ANKLE_ROLL=0.)
        amplitudes = {kind: 0. for kind in amplitudes}
        amplitudes[mode.upper()] = .50  # knee range [0.25, 1.25] rad
        if mode == "knee_pitch":
            centers["HIP_PITCH"] = .25  # backward relative to the robot, not world
        else:
            centers["KNEE_PITCH"] = 2.10  # deep flexion; 0.255 rad below URDF upper limit
            centers["HIP_YAW"] = -.15  # folded-knee clearance: left -0.15 / right +0.15 rad

    if knee_yaw_out:
        if mode != "knee_pitch" or reversed_holder:
            raise ValueError("knee_yaw_out requires knee_pitch without reversed_holder")
        # Hanging preview: mirrored yaw holds, synchronous positive knee flexion.
        centers.update(HIP_PITCH=0., HIP_ROLL=.15, HIP_YAW=-1.38 if t800pro else -1.42,
                       KNEE_PITCH=.75, ANKLE_PITCH=0., ANKLE_ROLL=0.)
        amplitudes = {kind: 0. for kind in amplitudes}
        amplitudes["KNEE_PITCH"] = .50  # both knees [0.25, 1.25] rad

    mirrored = {"HIP_ROLL", "HIP_YAW", "ANKLE_ROLL", "SHOULDER_ROLL", "SHOULDER_YAW", "ELBOW_YAW", "WRIST_ROLL"}
    center, amplitude, selected = [], [], []
    for i, name in enumerate(joint_names):
        kind = name[4:-2] if name.endswith(("_L", "_R")) else name[4:]
        sign = -1 if name.endswith("_R") and kind in mirrored else 1
        center.append(sign * centers[kind])
        # Invert only the oscillation, never the knee's positive flexion center.
        direction = -1 if anti_phase and name.endswith("_R") and kind in excited else sign
        amplitude.append(direction * amplitudes[kind])
        if kind in excited:
            selected.append(i)
    if len(selected) != (2 if pair_mode else 6):
        raise ValueError("Unexpected selected joint count for split leg sweep")
    return torch.tensor(center), torch.tensor(amplitude), selected


def scaled_nominal_motion(joint_names, selected, factor, *, hold_arms_outward=False):
    """Restore (chirp + original_bias) * direction * (original_scale * factor).

    Scale both the center and amplitude for excited joints only. This preserves
    the original normalized trajectory bias, not the later wide-stance pose.
    Encoder bias is independent and must not be changed here.
    """
    if not np.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("scale_factor must be finite and in (0, 1]")
    center, amplitude = nominal_motion(joint_names, hold_arms_outward=hold_arms_outward)
    center[selected] *= factor
    amplitude[selected] *= factor
    return center, amplitude


def choose_leg_motion(checker, wave, center, amplitude, encoder_bias, selected, margin):
    """Search roll centers/roll-yaw amplitudes; verify finalists at every sample + midpoint.

    Screening samples only rank candidates. Acceptance always uses the full dense
    trajectory. The reserve above the requested margin is for tracking error,
    but actual recorded motion must independently pass the requested margin.
    """
    wave = np.asarray(wave, dtype=float)
    center, amplitude = np.array(center, dtype=float), np.array(amplitude, dtype=float)
    encoder_bias = np.asarray(encoder_bias, dtype=float)
    names = checker.names
    roll = [names.index(n) for n in ("J01_HIP_ROLL_L", "J07_HIP_ROLL_R")]
    yaw = [names.index(n) for n in ("J02_HIP_YAW_L", "J08_HIP_YAW_R")]
    candidates = []
    reserve = margin + .03
    sparse = wave[::max(1, len(wave)//300)]
    if not set(roll+yaw) <= set(selected):
        candidates = [(0., center, amplitude)]
    else:
        # The legacy full-amplitude sweep hits leg limits during dynamic replay.
        # Start at 60% amplitude; actual-motion acceptance remains mandatory.
        leg_indices = [i for i, n in enumerate(names) if any(k in n for k in ("HIP_", "KNEE_", "ANKLE_"))]
        amplitude[leg_indices] *= .6
        for i, n in enumerate(names):
            if "ANKLE_ROLL" in n:
                amplitude[i] *= .5
        # The smaller geometrically feasible poses still let the feet approach
        # under asymmetric tracking error in the 0.1--8 Hz dynamic replay.
        for c in (.6, .65):
            for ar in (.18, .12, .09, .06):
                # Hip yaw overshoots strongly near the low-frequency resonance.
                for ay in (.21, .15, .105, .06):
                    cc, aa = center.copy(), amplitude.copy()
                    cc[roll], aa[roll], aa[yaw] = [c, -c], [ar, -ar], [ay, -ay]
                    if checker.check(cc+sparse*aa+encoder_bias, margin=reserve)["passed"]:
                        # Prefer preserving excitation, then the smaller outward center.
                        candidates.append((ar/.3 + ay/.7 - .5*c, cc, aa))
    for score, cc, aa in sorted(candidates, key=lambda item: item[0], reverse=True):
        report = checker.check(with_midpoints(cc+wave*aa+encoder_bias), margin=reserve)
        if report["passed"]:
            report.update(planning_reserve_m=.03, midpoint_checks=True,
                          continuous_collision_certificate=False)
            return torch.tensor(cc, dtype=torch.float32), torch.tensor(aa, dtype=torch.float32), report
    raise ValueError("No leg trajectory satisfies the geometry/limit margins. Reduce excitation or redesign the center pose.")
