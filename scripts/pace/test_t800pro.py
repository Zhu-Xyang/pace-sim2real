"""CPU checks for the T800 Pro sweep and generated model."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from experiment_utils import (ARM_JOINT_TYPES, select_arm_sweep, LEG_JOINT_TYPES, check_target_limits, group_chirp,
                              recording_name, select_leg_sweep, validate_robot)
from hip_hold_gains import apply_stand_holds
from prepare_t800pro import DEFAULT_SOURCE, OUTPUT
from s800_clearance import LegClearance
from s800_motion import (T800PRO_HIP_FREQUENCY_HZ, apply_t800pro_elbows,
                         hold_standing_legs, nominal_motion, split_leg_motion, t800pro_hip_frequency_hz)
from s800_fixture import fixture_joint_limit_violation
from experiment_utils import configure_t800pro_hands, fit_delay_override
from wrist_diagnostic import WRISTS, configure


class SweepTests(unittest.TestCase):
    def test_real_t800pro_fit_defaults_to_torque(self):
        record = dict(robot_name="t800pro_sim", runtime_simulation=False, delay_mode="command")
        data = dict(experiment=record)
        self.assertEqual(fit_delay_override(data, None), "torque")
        self.assertEqual(fit_delay_override(data, "command"), "command")
        self.assertEqual(record["delay_mode"], "command")
        self.assertIsNone(fit_delay_override(dict(data, gt={}), None))
        for change in (dict(runtime_simulation=True), dict(runtime_simulation=None), dict(robot_name="s800_sim")):
            self.assertIsNone(fit_delay_override(dict(experiment={**record, **change}), None))

    def test_baseline_clock_and_waveform(self):
        t, q = group_chirp(.002, 20., 1., 2., .1, torch.tensor([4., 6.]),
                           torch.tensor([0., .37]), torch.tensor([.5, .27]), [0, 1])
        self.assertEqual(q.shape, (11000, 2))
        self.assertEqual(q.dtype, torch.float32)
        self.assertAlmostEqual(float(t[-1]), 21.998, places=5)
        torch.testing.assert_close(q[:500], q[-500:])
        # Independent double precision reference at the high-frequency end.
        x = np.arange(10000) / 500
        window = .5 - .5*np.cos(np.pi*np.minimum(x, x[-1]-x).clip(0, 2)/2)
        ref = .37 + .27*window*np.sin(2*np.pi*(.1*x + (6.-.1)*x**2/40))
        np.testing.assert_allclose(q[500:-500,1].numpy(), ref, atol=1e-7, rtol=0)

    def test_anti_phase_changes_only_right_excitation(self):
        for mode, center, amplitude in (("hip_pitch", -.40, .18), ("knee_pitch", 1.925, .4)):
            names = ["J09_KNEE_PITCH_R", "J00_HIP_PITCH_L", "J03_KNEE_PITCH_L", "J06_HIP_PITCH_R"]
            c, a, selected = split_leg_motion(names, mode, t800pro=True, anti_phase=True)
            original, same_phase, indices = split_leg_motion(names, mode, t800pro=True, anti_phase=False)
            _, default, _ = split_leg_motion(names, mode, t800pro=True)
            torch.testing.assert_close(default, a if mode == "hip_pitch" else same_phase)
            self.assertEqual(selected, indices)
            self.assertTrue(torch.equal(c, original))
            right, left = sorted(selected, key=lambda i: names[i][-1], reverse=True)
            same_phase[right] *= -1
            self.assertTrue(torch.equal(a, same_phase))
            self.assertAlmostEqual(float(a[left]), amplitude)
            self.assertAlmostEqual(float(c[left]), center)
            _, cmd = group_chirp(.005, 20., 1., 2., .1, torch.full((1, len(names)), 4.), c, a, selected)
            torch.testing.assert_close(cmd[:, left] + cmd[:, right], torch.full((4400,), 2 * center))
            self.assertEqual(recording_name("legs", "command", mode, anti_phase=True),
                             f"chirp_legs_command_{mode}_anti_phase.pt")

    def test_anti_phase_rejects_other_profiles(self):
        for mode, kwargs in (("hips", {"t800pro": True}), ("hip_pitch", {}),
                             ("knee_pitch", {"t800pro": True, "knee_yaw_out": True})):
            with self.assertRaisesRegex(ValueError, "anti_phase"):
                split_leg_motion([], mode, anti_phase=True, **kwargs)

    def test_identical_joint_names_do_not_permit_cross_robot_replay(self):
        validate_robot({}, "s800_sim")
        validate_robot({"robot_name": "t800pro_sim"}, "t800pro_sim")
        for source, target in ((None, "t800pro_sim"), ("s800_sim", "t800pro_sim"), ("t800pro_sim", "s800_sim")):
            with self.assertRaisesRegex(ValueError, "Robot mismatch"):
                validate_robot({"robot_name": source}, target)
        self.assertEqual(recording_name("legs", "command", "hip_pitch"), "chirp_legs_command_hip_pitch.pt")

    def test_limits_include_encoder_bias(self):
        cmd = torch.tensor([[2.325]])
        limits = torch.tensor([[-.261667, 2.355]])
        check_target_limits(cmd, 0., limits, ["knee"])
        for bias in (.05, float("nan")):
            with self.assertRaisesRegex(ValueError, "knee"):
                check_target_limits(cmd, bias, limits, ["knee"])

    def test_stand_gains_leave_excited_pair_unchanged(self):
        names = ["J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L",
                 "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L", "J13_SHOULDER_PITCH_L"]
        stand = {n: {"kp": 200., "kd": 5.} for n in names}
        for mode, held in (("hip_pitch", [1, 2]), ("hip_yaw", [0, 1]),
                           ("knee_pitch", [0, 1, 2, 6]), ("arms", list(range(6)))):
            actuator = SimpleNamespace(stiffness={".*": 10.}, damping=2.)
            apply_stand_holds(actuator, names, mode, stand)
            for i, name in enumerate(names):
                expected = (200., 5.) if i in held else (10., 2.)
                if mode == "knee_pitch" and i in (4, 5):
                    expected = (90., 1.) if i == 4 else (17.16, .5)
                self.assertEqual((actuator.stiffness[name], actuator.damping[name]), expected)


@unittest.skipUnless((OUTPUT / "motors.json").exists(), "Run prepare_t800pro.py for model tests")
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.path = OUTPUT / "urdf/serial_t800pro_pace_22dof_no_hands.urdf"
        self.root = ET.parse(self.path)
        self.names = sorted(j.get("name") for j in self.root.findall("joint") if j.get("type") != "fixed")

    @unittest.skipUnless(DEFAULT_SOURCE.exists(), "Original T800 Pro model not installed")
    def test_model_matches_source_except_locks_and_mesh_references(self):
        motors = json.loads((OUTPUT / "motors.json").read_text())
        links = ET.parse(DEFAULT_SOURCE / "xml/serial_links.xml")
        for name, settings in motors.items():
            joint = links.find(f".//joint[@name='{name}']")
            self.assertEqual(float(joint.get("armature")), settings["armature"])
        for dof in (22, 26):
            original = ET.parse(DEFAULT_SOURCE / "urdf/serial_t800pro.urdf")
            path = OUTPUT / f"urdf/serial_t800pro_pace_{dof}dof.urdf"
            expected = set(motors) - (set(WRISTS) if dof == 22 else set())
            self.assertEqual(len(expected), dof)
            for j in original.findall("joint"):
                if j.get("name") not in expected:
                    j.set("type", "fixed")
            for mesh in original.iter("mesh"):
                obj = "../" + mesh.get("filename").replace(".dae", ".obj")
                self.assertTrue((path.parent / obj).is_file())
                mesh.set("filename", obj)
            self.assertEqual(ET.tostring(original.getroot()), ET.tostring(ET.parse(path).getroot()))

    def test_bare_wrist_preserves_fixed_frames_and_forearm(self):
        full = ET.parse(OUTPUT / "urdf/serial_t800pro_pace_22dof.urdf")
        def mass(root):
            return sum(float(x.get("value")) for x in root.findall("link/inertial/mass"))
        self.assertAlmostEqual(mass(full) - mass(self.root), 2 * .7225629)
        for side in ("L", "R"):
            for part in ("WRIST_PITCH", "ELBOW_YAW", "ELBOW_PITCH"):
                q = f"link[@name='LINK_{part}_{side}']"
                self.assertEqual(ET.tostring(full.find(q)), ET.tostring(self.root.find(q)))
            self.assertEqual(len(self.root.find(f"link[@name='LINK_WRIST_ROLL_{side}']")), 0)
        self.assertFalse(any("THUMB" in x.get("name") or "INDEX" in x.get("name") or "MIDDLE" in x.get("name")
                             for x in self.root.findall("link")))
        self.assertEqual(len(self.names), 22)

    def test_payload_replay(self):
        spawn = SimpleNamespace(asset_path=str(self.path))
        cfg = SimpleNamespace(sim2real=SimpleNamespace(robot_name="t800pro_sim"),
                              scene=SimpleNamespace(robot=SimpleNamespace(spawn=spawn)))
        self.assertEqual(configure_t800pro_hands(cfg), "no_hands")
        self.assertEqual(Path(spawn.asset_path), self.path)
        self.assertEqual(configure_t800pro_hands(cfg, {"experiment": {}}), "with_hands")
        self.assertEqual(Path(spawn.asset_path).name, "serial_t800pro_pace_22dof.urdf")
        rec = {"experiment": {}, "capture_manifest": {"hand_configuration": "no_hands"}}
        self.assertEqual(configure_t800pro_hands(cfg, rec), "no_hands")
        with self.assertRaisesRegex(ValueError, "26-DoF"):
            configure_t800pro_hands(cfg, rec, wrist_diagnostic=True)
        rec["experiment"]["hand_configuration"] = "with_hands"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            configure_t800pro_hands(cfg, rec)

    def test_individual_500hz_sweeps(self):
        limits = torch.tensor([[float(self.root.find(f"joint[@name='{n}']/limit").get(k))
                                for k in ("lower", "upper")] for n in self.names])
        filenames = set()
        for mode in (*LEG_JOINT_TYPES, *ARM_JOINT_TYPES):
            with self.subTest(mode=mode):
                if mode in ARM_JOINT_TYPES:
                    c, a = nominal_motion(self.names)
                    hold_standing_legs(self.names, c, a)
                    self.assertFalse(c[:12].any() or a[:12].any())
                    selected = select_arm_sweep(self.names, mode)
                    filename = recording_name("arms", "command", arm_sweep=mode)
                else:
                    c, a, selected = split_leg_motion(self.names, mode, t800pro=True)
                    if mode == "hip_yaw":
                        torch.testing.assert_close(c[[1, 7]], torch.tensor([.35, -.35]))
                        torch.testing.assert_close(a[selected], torch.tensor([.28, -.28]))
                        _, old, pair = split_leg_motion(self.names, mode)
                        torch.testing.assert_close(old[pair], torch.tensor([.70, -.70]))
                    filename = recording_name("legs", "command", mode, anti_phase=mode == "hip_pitch")
                apply_t800pro_elbows(self.names, selected, c, a)
                filenames.add(filename)
                _, q = group_chirp(.002, 20., 1., 2., .1, torch.full((1,22), 4.), c, a, selected)
                self.assertEqual(q.shape, (11000, 22))
                moving = (q != c).any(0).nonzero().flatten().tolist()
                self.assertEqual([self.names[j][4:] for j in moving], [mode.upper()+"_L", mode.upper()+"_R"])
                elbows = q[:, select_arm_sweep(self.names, "elbow_pitch")]
                if mode == "elbow_pitch":
                    self.assertAlmostEqual(float(elbows.min()), -.9, places=4)
                    self.assertAlmostEqual(float(elbows.max()), 0., places=4)
                else:
                    self.assertFalse(elbows.any())
                check_target_limits(q, torch.zeros(22), limits, self.names)
        self.assertEqual(len(filenames), 11)
        with self.assertRaises(ValueError):
            select_arm_sweep(self.names[:-1], "elbow_yaw")
        with self.assertRaises(ValueError):
            recording_name("legs", "command", arm_sweep="shoulder_pitch")

    def test_forward_hip_retests(self):
        for mode, anti_phase, speed in (("hip_pitch", True, 2.1), ("hip_pitch", False, 2.1),
                                       ("hip_yaw", False, 3.3)):
            with self.subTest(mode=mode, anti_phase=anti_phase):
                c, a, selected = split_leg_motion(self.names, mode, t800pro=True, anti_phase=anti_phase)
                f1 = torch.full((1, 22), T800PRO_HIP_FREQUENCY_HZ)
                _, q = group_chirp(.002, 20., 1., 2., .1, f1, c, a, selected)
                self.assertTrue(fixture_joint_limit_violation(q, self.names)["passed"])
                self.assertLess(float(q[:, [0, 6]].max()), -.17)
                self.assertFalse(q[:, [3, 9]].any())
                self.assertLess(float(q[:, selected].diff(dim=0).abs().max()) / .002, speed)
                torch.testing.assert_close(q[[0, -1]], c.repeat(2, 1))

    def test_fixture_hip_pitch_return_and_suspended_ankles(self):
        c, a, pair = split_leg_motion(self.names, "hip_pitch", t800pro=True, fixture=True)
        torch.testing.assert_close(c[:6], torch.tensor([-.45, .42, 0., 0., 0., 0.]))
        torch.testing.assert_close(c[6:12], torch.tensor([-.45, -.42, 0., 0., 0., 0.]))
        torch.testing.assert_close(a[pair], torch.tensor([.11, .11]))
        cap = t800pro_hip_frequency_hz("hip_pitch", fixture=True)
        self.assertEqual(cap, 1.75)
        self.assertEqual(t800pro_hip_frequency_hz("hip_pitch", fixture=False), 2.)
        self.assertEqual(t800pro_hip_frequency_hz("hip_yaw", fixture=True), 2.)
        f1 = torch.full((1, 22), 4.)
        f1[:, pair] = cap
        _, q = group_chirp(.002, 20., 1., 2., .1, f1, c, a, pair)
        torch.testing.assert_close(q[:, pair[0]], q[:, pair[1]])
        self.assertAlmostEqual(float(q[:, pair].min()), -.56, places=5)
        self.assertAlmostEqual(float(q[:, pair].max()), -.34, places=5)
        self.assertLess(float(q[:, pair].diff(dim=0).abs().max()) / .002, 1.11)
        torch.testing.assert_close(q[[0, -1]], c.repeat(2, 1))
        self.assertTrue(fixture_joint_limit_violation(q, self.names)["passed"])
        with self.assertRaisesRegex(ValueError, "anti_phase"):
            split_leg_motion(self.names, "hip_pitch", t800pro=True, fixture=True, anti_phase=True)
        for mode in ("ankle_pitch", "ankle_roll"):
            center, _, _ = split_leg_motion(self.names, mode, t800pro=True)
            torch.testing.assert_close(center[[0, 1, 3, 6, 7, 9]], torch.tensor([0., .15, 0., 0., -.15, 0.]))

    def test_arm_sweeps_follow_pd_stand(self):
        import yaml
        from prepare_t800pro import DEFAULT_STAND
        stand = yaml.safe_load(DEFAULT_STAND.read_text())
        motors = json.loads((OUTPUT / "motors.json").read_text())
        actuator = SimpleNamespace(stiffness=10., damping=2.)
        apply_stand_holds(actuator, self.names, "arms", motors)
        for key in ("stiffness", "damping"):
            gains = getattr(actuator, key)
            self.assertEqual([gains[n] for n in self.names[:12]], sum(stand[key][:2], []))
        for names in (self.names, sorted(self.names + list(WRISTS))):
            c, a = nominal_motion(names)
            previous = c.clone(), a.clone()
            hold_standing_legs(names, c, a)
            self.assertEqual(c[:12].tolist(), sum(stand["desired_joint_position"][:2], []))
            self.assertFalse(a[:12].any())
            for new, old in zip((c, a), previous):
                torch.testing.assert_close(new[12:], old[12:])

    def test_bilateral_plans(self):
        self.assertEqual(len(self.names), 22)
        checker = LegClearance(self.path, self.names, base_height=1.2)
        for mode in ("hips", "knee_ankle", *LEG_JOINT_TYPES):
            with self.subTest(mode=mode):
                c, a, selected = split_leg_motion(self.names, mode, t800pro=True)
                self.assertEqual(selected, select_leg_sweep(self.names, mode))
                _, cmd = group_chirp(.005, 1., .1, .1, .1, torch.full((1, 22), 4.), c, a, selected)
                self.assertEqual(torch.nonzero((cmd != c).any(dim=0)).flatten().tolist(), selected)
                report = checker.check(c.numpy() + np.linspace(-1., 1., 201)[:, None] * a.numpy())
                self.assertTrue(report["passed"], report)

    def test_wrist_asset_is_t800pro(self):
        robot = SimpleNamespace(spawn=SimpleNamespace(asset_path=str(self.path)),
                                actuators={"joints": SimpleNamespace()})
        cfg = SimpleNamespace(sim2real=SimpleNamespace(robot_name="t800pro_sim", joint_order=self.names,
                                                      bounds_params=torch.zeros(89, 2)),
                              scene=SimpleNamespace(robot=robot))
        configure(cfg, 20., 1.)
        self.assertIn("serial_t800pro_pace_26dof", robot.spawn.asset_path)
        self.assertEqual(cfg.sim2real.joint_order, sorted(self.names + list(WRISTS)))
        self.assertEqual(robot.actuators["wrists"].velocity_limit, dict.fromkeys(WRISTS, 1.))


class TestPerSideFim(unittest.TestCase):
    def test_side_projection_and_joint_audit(self):
        from collections import defaultdict
        from t800pro_fim import compare_sides

        for dim in (3, 4):
            j = np.zeros((40, dim * 2))
            # Opposite encoders have no signal in this block diagonal case.
            for side in (0, 1):
                j[side::2, side::2] = np.eye(20, dim) * (side + 1)
            for coupling in (0., 0.5):
                j[1::2, 0] = coupling * j[1::2, 1]
                tables = defaultdict(list)
                compare_sides(tables, dict(step_factor=1., mode='fixed_0'), j, j, ['central'] * (dim * 2))
                self.assertEqual([r['dim'] for r in tables['summary']], [dim, dim])
                self.assertEqual(tables['joint_summary'][0]['dim'], 2 * dim)
                self.assertEqual(len(tables['matrices']), 2 * dim**2)
                self.assertEqual(len(tables['joint_matrices']), (2 * dim)**2)
                for r in tables['columns']:
                    self.assertTrue(r['closest'].endswith(r['side']))
                    self.assertAlmostEqual(r['conditional_info'], (1 if r['side'] == 'L' else 4) / 20)
                cross = max(r['max_abs_cosine'] for r in tables['cross_side'])
                self.assertAlmostEqual(cross, np.sqrt(.5) if coupling else 0.)
                if not coupling:
                    for r in tables['cross_side']:
                        self.assertAlmostEqual(r['joint_equiv_deg'], r['single_deg'])


class TestYawReferenceDesign(unittest.TestCase):
    def test_budget_and_smooth_edges(self):
        from t800pro_idtd import budget, population, waves, DT, REST, N
        t = np.arange(N)*DT
        gate = .5-.5*np.cos(np.pi*np.minimum(t,t[-1]-t).clip(0,2)/2)
        chirp = .28*gate*np.sin(2*np.pi*(.1*t+1.9*t*t/40))
        base = np.pad(chirp, REST).astype(np.float32)
        knots = population(12, 331)
        np.testing.assert_array_equal(knots, population(12, 331))
        x, scale = waves(knots, base)
        self.assertTrue((scale <= 1).all())
        self.assertTrue((budget(x) <= budget(base)+1e-6).all())
        self.assertEqual(x.shape, (12,11000))
        self.assertFalse(x[:,:REST+1].any() or x[:,-REST-1:].any())

    def test_segment_coverage_vs_full_information(self):
        from t800pro_idtd import stats
        block = np.eye(4)
        j = np.tile(block, (2, 4, 1))
        j[:,4:,1] += j[:,4:,2]
        info, cosine, coverage = stats(j)
        np.testing.assert_allclose(coverage, 1.)
        np.testing.assert_allclose(cosine, .75/np.sqrt(1.75))
        np.testing.assert_allclose(info[:,0], .25)
        self.assertTrue((info[:,2] < .25).all())

    def test_hip_gain_override_follows_mapping_and_keeps_controls(self):
        from t800pro_fim import apply_reference_gains
        order = torch.tensor([1, 3, 0, 2])
        owners = torch.tensor([0, 0, 1, 1, 2, 2])
        pd = torch.tensor([[25., 1.], [25., 1.], [21., .7]])
        drive = SimpleNamespace(stiffness=torch.tensor([[77., 25., 88., 25.]]).repeat(6, 1),
                                damping=torch.tensor([[5., 1., 6., 1.]]).repeat(6, 1))
        apply_reference_gains(drive, order, torch.tensor([2, 3]), owners, pd)
        for k, gains in enumerate((drive.stiffness, drive.damping)):
            torch.testing.assert_close(gains[:, 1], pd[owners, k])
            torch.testing.assert_close(gains[:, 3], pd[owners, k])
            torch.testing.assert_close(gains[:, ::2], gains[:1, ::2].expand(6, 2))
        with self.assertRaises(ValueError):
            apply_reference_gains(drive, order, torch.tensor([2, 3]), owners, -pd)

    def test_joint_selection_excludes_control_and_excess_motion(self):
        from t800pro_idtd import choose_joint
        s = dict(score=np.tile([0.,1.,9.,99.,99.,2.,0.,0.], (5,1)),
                 peaks=np.ones((8,2)), error=np.ones(8), ratio=np.ones((5,8,2,4)))
        s['peaks'][2,1] = 1.01
        self.assertEqual(choose_joint(s),5)
        s['peaks'][2,1] = 1.
        self.assertEqual(choose_joint(s),2)
        s['ratio'][4,2,1,3] = .99
        self.assertEqual(choose_joint(s),5)
