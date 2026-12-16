"""CPU checks for the T800 Pro sweep and generated model."""

import json
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from experiment_utils import (LEG_JOINT_TYPES, check_target_limits, group_chirp,
                              recording_name, select_leg_sweep, validate_robot)
from hip_hold_gains import apply_stand_holds
from prepare_t800pro import DEFAULT_SOURCE, OUTPUT
from s800_clearance import LegClearance
from s800_motion import split_leg_motion
from wrist_diagnostic import WRISTS, configure


class SweepTests(unittest.TestCase):
    def test_anti_phase_changes_only_right_excitation(self):
        for mode, center, amplitude in (("hip_pitch", 0., .5), ("knee_pitch", 1.925, .4)):
            names = ["J09_KNEE_PITCH_R", "J00_HIP_PITCH_L", "J03_KNEE_PITCH_L", "J06_HIP_PITCH_R"]
            c, a, selected = split_leg_motion(names, mode, t800pro=True, anti_phase=True)
            original, same_phase, indices = split_leg_motion(names, mode, t800pro=True)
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
        for mode, held in (("hip_pitch", [1, 2]), ("hip_yaw", [0, 1]), ("knee_pitch", [0, 1, 2, 6])):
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
        self.path = OUTPUT / "urdf/serial_t800pro_pace_22dof.urdf"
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
