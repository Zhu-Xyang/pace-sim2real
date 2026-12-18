"""CPU-only contracts for recorded-state initialization and multi-horizon loss."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from spi import replay


def scene(num_envs):
    """A short recording with distinct clocks and recording channels."""
    frame = torch.arange(24, dtype=torch.float32)[:, None]
    channel = torch.arange(3, dtype=torch.float32)
    records = {}
    for i, key in enumerate(("a", "b")):
        base = 1000*i + channel
        records[key] = dict(dof_pos=base+5*frame, dof_vel=base+10*frame+100,
                            des_dof_pos=base+15*frame+200,
                            experiment=dict(kp=base+30, kd=base+10))
    return SimpleNamespace(records=records, device="cpu", ix=[0, 2],
                           env=SimpleNamespace(unwrapped=SimpleNamespace(num_envs=num_envs)))


class SegmentedReplay(unittest.TestCase):
    def test_covered_plan_scores_each_sweep_frame_once_including_both_edges(self):
        for seed, begin, end in ((331, 200, 4200), (0, 201, 4199), (44, 200, 4200)):
            starts, lengths, weights = replay.covered_clip_plan(
                64, seed, begin=begin, end=end, minimum=10, maximum=400)
            self.assertTrue((starts % 2 == 0).all())
            self.assertTrue(((10 <= lengths) & (lengths <= 400)).all())
            frames = starts[:, None] + np.arange(1, 401)
            self.assertFalse(weights[frames > (starts+lengths)[:, None]].any())
            totals = np.bincount(frames.ravel(), weights=weights.ravel(), minlength=4400)
            expected = np.zeros(4400)
            expected[begin:end] = 1/(end-begin)
            np.testing.assert_allclose(totals, expected, rtol=1e-6)

    def test_impossible_coverage_fails_instead_of_silently_dropping_frames(self):
        with self.assertRaises(ValueError):
            replay.covered_clip_plan(4, 331, begin=200, end=4200, minimum=10, maximum=400)

    def test_balanced_loss_averages_squared_residuals_within_overlap(self):
        # Frame 2 has two predictions with opposite errors. They must not cancel.
        truth = torch.zeros(1, 2, 2, 1)
        pred = torch.tensor([[1., 2.], [-2., 3.]])[None, None, :, :, None]
        weights = torch.tensor([[1., .5], [.5, 1.]])/3
        result = replay.weighted_mse(pred, truth, weights)
        torch.testing.assert_close(result, torch.tensor([[14/3]]))

    def test_clip_plan_aligns_odd_bounds_and_respects_last_observation(self):
        starts, lengths = replay.clip_plan(6, 9, first=3, last=21, minimum=7, maximum=7)
        np.testing.assert_array_equal(starts, [4, 6, 8, 10, 12, 14])
        np.testing.assert_array_equal(lengths, [7]*6)
        with self.assertRaises(ValueError):
            replay.clip_plan(7, 9, first=3, last=21, minimum=7, maximum=7)

    def test_odd_delay_uses_even_prehistory_and_spare_environments_repeat_last_row(self):
        b = replay.make_batch(scene(6), ("a", "b"), 2, [4], 5, delay_ms=9)
        self.assertEqual((b.used, b.delay_ms, len(b.history)), (4, 9, 10))
        self.assertEqual(b.shape, (2, 2, 1))
        self.assertEqual(b.model.tolist(), [0, 0, 1, 1, 1, 1])
        self.assertEqual(b.group.tolist(), [0, 1, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            replay.make_batch(scene(1), ("a",), 1, [2], 1, delay_ms=11)

    def test_unequal_continuous_recordings_hold_last_command_without_extending_clips(self):
        s = scene(2)
        for key in ("dof_pos", "dof_vel", "des_dof_pos"):
            s.records["a"][key] = s.records["a"][key][:18]
        b = replay.make_batch(s, ("a", "b"), 1, [0], 23, continuous=True)
        torch.testing.assert_close(b.u[0, 18:], s.records["a"]["des_dof_pos"][-1].expand(6, -1))
        with self.assertRaises(ValueError):
            replay.make_batch(s, ("a", "b"), 1, [4], 14)

    def test_free_delay_primes_max_history_and_applies_each_candidate_lag(self):
        s = scene(6)
        with self.assertRaises(ValueError):
            replay.make_batch(s, ("a",), 3, [8], 2, delay_ms=None)
        b = replay.make_batch(s, ("a",), 3, [10,12], 2, delay_ms=None)
        self.assertEqual(len(b.history), 50)
        b.checked = True
        s.names, s.ids = ["L", "held", "R"], torch.arange(3)
        s.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(6,3)),
                                  write_joint_velocity_to_sim=Mock())
        drive = SimpleNamespace(encoder_bias=torch.zeros(6,3), stiffness=torch.zeros(6,3),
                                damping=torch.zeros(6,3), compute=Mock(), physics_ticks=60, pd_ticks=30)
        s.drives = [(drive, s.ids)]
        s.env.step, s.env.reset, s.env.action_space = Mock(), Mock(), SimpleNamespace(shape=(6,3))
        params = torch.zeros(3,13)
        params[:,-1] = torch.tensor([0.,13.,50.])
        optimizer = Mock()
        modules = {"isaaclab.utils.types": SimpleNamespace(ArticulationActions=SimpleNamespace),
                   "pace_sim2real": SimpleNamespace(CMAESOptimizer=optimizer)}
        with patch.dict("sys.modules", modules):
            replay.rollout(s,b,params)
            writer = optimizer.update_simulator.call_args.args[0]
            self.assertEqual(writer.sim_params[:,writer.delay_idx].tolist(), [0,0,13,13,50,50])
            for bad in (-1, 1.25, 51):
                params[0,-1] = bad
                with self.assertRaises(ValueError):
                    replay.rollout(s,b,params)
            b.delay_ms = 10
            with self.assertRaises(ValueError):
                replay.rollout(s,b,params.fill_(9))

    def test_candidate_recording_clip_order_and_future_targets(self):
        s = scene(8)
        b = replay.make_batch(s, ("b", "a"), 2, [4, 12], 5)
        self.assertEqual(b.shape, (2, 2, 2))
        self.assertEqual(b.truth.shape, (2, 2, 5, 2))
        self.assertEqual(b.first_indices, {"b": 0, "a": 2})
        for i, name in enumerate(("b", "a")):
            d = s.records[name]
            for j, start in enumerate((4, 12)):
                torch.testing.assert_close(b.truth[i, j], d["dof_pos"][start+1:start+6, [0, 2]])
                for k in range(2):
                    row = k*4+i*2+j
                    self.assertEqual((b.group[row], b.start[row]), (i, start))
                    torch.testing.assert_close(b.q0[row], d["dof_pos"][start])
                    torch.testing.assert_close(b.v0[row], d["dof_vel"][start])
                    for attr, key in (("stiffness", "kp"), ("damping", "kd")):
                        torch.testing.assert_close(b.gains[attr][row], d["experiment"][key])

    def test_causal_history_and_isolated_ablations(self):
        count, cold, zero = 3, 1, 2
        s = scene(count)
        b = replay.make_batch(s, ("a",), count, [4], 5, cold_model=cold, zero_v_model=zero)
        channel = torch.arange(3.)
        self.assertEqual(len(b.history), 10)
        for row in range(count):
            expected_v = torch.zeros(3) if row == zero else torch.arange(3.)+140
            torch.testing.assert_close(b.v0[row], expected_v)
            for ms, (q, v, u) in enumerate(b.history, start=-10):
                # Cold repeats the start state. Zero-v affects only the initial
                # simulated velocity, leaving the measured PD history intact.
                t = 0 if row == cold else ms
                torch.testing.assert_close(q[row], channel + 20 + t)
                torch.testing.assert_close(v[row], channel + 140 + 2*t)
                torch.testing.assert_close(u[row], channel + 260 + 15*(t//5))
        for key in ("dof_pos", "dof_vel", "des_dof_pos"):
            s.records["a"][key][5:] += 500
        changed = replay.make_batch(s, ("a",), count, [4], 5, cold_model=cold, zero_v_model=zero)
        torch.testing.assert_close((changed.q0, changed.v0, changed.history), (b.q0, b.v0, b.history))
        torch.testing.assert_close(changed.truth, b.truth+500)

    def test_rollout_maps_recording_channels_to_each_drive_only_once(self):
        # Pure tensor plumbing: the mock echoes each command as a position,
        # with the corresponding physical encoder offset. No simulator imports.
        s = scene(3)
        b = replay.make_batch(s, ("a", "b"), 1, [4], 2)
        b.checked = True
        s.names, s.ids = ["L", "held", "R"], torch.tensor([1, 2, 0])
        params = torch.zeros(1, 13)
        params[0, -4:] = torch.tensor([.25, .5, .75, 10.])
        bias = params[:, 9:12].expand(3, -1)
        s.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(3, 3)),
                                  write_joint_velocity_to_sim=Mock())
        s.drives = []
        for ix in (torch.tensor([2, 0]), torch.tensor([1])):
            d = SimpleNamespace(encoder_bias=bias[:, ix], stiffness=torch.zeros(3, len(ix)),
                                damping=torch.zeros(3, len(ix)), compute=Mock(),
                                physics_ticks=20, pd_ticks=10)
            s.drives.append((d, ix))

        def echo(commands):
            s.robot.data.joint_pos[:, s.ids] = commands[:, s.ids] + bias

        s.env.step, s.env.reset, s.env.action_space = echo, Mock(), SimpleNamespace(shape=(3, 3))
        modules = {"isaaclab.utils.types": SimpleNamespace(ArticulationActions=SimpleNamespace),
                   "pace_sim2real": SimpleNamespace(CMAESOptimizer=Mock())}
        with patch.dict("sys.modules", modules):
            y = replay.rollout(s, b, params)
        self.assertEqual(y.shape, (1, 2, 1, 2, 2))
        torch.testing.assert_close(y[0, :, 0], b.u[:, 4:6, s.ix])
        for d, ix in s.drives:
            torch.testing.assert_close(d.stiffness, b.gains["stiffness"][:, ix])
            torch.testing.assert_close(d.damping, b.gains["damping"][:, ix])
            self.assertEqual(d.compute.call_count, len(b.history))
            for (q, v, u), call in zip(b.history, d.compute.call_args_list):
                action, pos, vel = call.args
                torch.testing.assert_close(action.joint_positions, u[:, ix])
                torch.testing.assert_close(pos, (q+bias)[:, ix])
                torch.testing.assert_close(vel, v[:, ix])

    def test_full_rollout_reference_and_invalid_clips(self):
        s = scene(1)
        b = replay.make_batch(s, ("a",), 1, [0], 23, continuous=True)
        self.assertFalse(b.history)
        torch.testing.assert_close(b.v0, torch.zeros_like(b.v0))
        torch.testing.assert_close(b.truth[0, 0], s.records["a"]["dof_pos"][1:, [0, 2]])
        for starts, steps in (([0], 2), ([3], 4), ([4.], 5), ([20], 4), ([2, 4], 1), ([2], 0)):
            with self.subTest(starts=starts, steps=steps), self.assertRaises(ValueError):
                replay.make_batch(s, ("a",), 1, starts, steps)
        with self.assertRaises(ValueError):
            replay.make_batch(s, ("a",), 1, [0], 22, continuous=True)

    def test_frame_weighted_loss_keeps_candidate_and_recording_axes(self):
        truth = torch.ones(2, 2, 3, 2)
        errors = torch.tensor([[[1., 3.], [99., 99.], [99., 99.]],
                               [[2., 0.], [2., 0.], [2., 0.]]])
        multipliers = torch.tensor([[1., 2.], [3., 4.], [0., 1.]])
        pred = truth + multipliers[..., None, None, None] * errors
        # One frame with joint MSE 5 and three with MSE 2, normalized by four.
        torch.testing.assert_close(replay.loss(pred, truth, [1, 3]), multipliers.square()*2.75)
        for lengths in ([1], [1, 0], [4, 2]):
            with self.assertRaises(ValueError):
                replay.loss(pred, truth, lengths)


if __name__ == "__main__":
    unittest.main()
