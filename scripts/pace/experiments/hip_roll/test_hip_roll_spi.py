"""CPU checks for segmented S800 datasets and objectives. No simulator startup."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import hip_roll_spi as spi
from experiments.hip_roll import hip_roll_spi_fit as fit


class SegmentedReplay(unittest.TestCase):
    def test_clip_starts_and_stratified_horizons(self):
        starts, lengths = spi.clips(391)
        self.assertTrue(np.all(np.diff(starts) > 0))
        self.assertTrue(np.all(starts % 2 == 0))
        self.assertTrue(np.all(starts*5 >= spi.HISTORY))
        self.assertTrue(np.all(starts + max(spi.HORIZONS) < spi.N))
        np.testing.assert_array_equal(np.sort(lengths), np.arange(10, 401))
        np.testing.assert_array_equal(spi.clips(391)[1], lengths)
        other_starts, other_lengths = spi.clips(391, seed=spi.SEED+1)
        np.testing.assert_array_equal(other_starts, starts)
        self.assertFalse(np.array_equal(other_lengths, lengths))
        for count in (1, 1802):
            with self.assertRaises(ValueError):
                spi.clips(count)

    def test_historical_window_schedule(self):
        starts, lengths = spi.clips(64)
        self.assertEqual((starts[0], starts[-1]), (200, 3800))
        self.assertEqual((lengths.min(), lengths.max(), lengths.sum()), (12, 398, 13121))

    def test_probe_records_and_scene_use_shared_replay(self):
        s = SimpleNamespace(records={"a": {"dof_pos": torch.zeros(4, 3), "dof_vel": torch.ones(4, 3)}},
                            drive=object(), drive_ix=torch.tensor([2, 0, 1]))
        with patch.object(spi, "setup_step32", return_value=s):
            self.assertIs(spi.setup(1, "cpu"), s)
        self.assertIs(s.drives[0][0], s.drive)
        torch.testing.assert_close(s.drives[0][1], s.drive_ix)
        with patch.object(spi.replay, "make_batch") as make:
            spi.make_batch(s, ("a",), len(spi.LABELS), [2], 1, probe=True)
            self.assertEqual(make.call_args.kwargs["cold_model"], spi.LABELS.index("cold"))
            self.assertEqual(make.call_args.kwargs["zero_v_model"], spi.LABELS.index("zero_v"))
            self.assertEqual(make.call_args.kwargs["delay_ms"], 10)

    def test_probe_bank_shares_parameters_and_perturbs_only_the_named_axis(self):
        models = {key: torch.tensor([float(i)]*12+[10.]) for i, key in enumerate(spi.GROUPS)}
        s = SimpleNamespace(names=["left", "held", "right"], ix=[0, 2], models={"B_10ms": models})
        targets = ("low_kp", "mid_kp")
        bank = spi.models_for_probe(s, targets)
        self.assertEqual(bank.shape, (len(spi.LABELS), len(targets), 13))
        for key in spi.GROUPS:
            torch.testing.assert_close(bank[spi.LABELS.index(key)], models[key].expand(2, -1))
        ref = torch.stack([models["low_kp"], models["high_kd"]])
        for label in ("repeat", "cold", "zero_v"):
            torch.testing.assert_close(bank[spi.LABELS.index(label)], ref)
        for k, label in enumerate(spi.PARAMS):
            expected = ref.clone()
            expected[:, (k//2)*3+(k%2)*2] += spi.STEPS[k]
            torch.testing.assert_close(bank[spi.LABELS.index(label)], expected)


    def test_shared_parameter_mapping(self):
        anchor = torch.arange(89, dtype=torch.float32)
        anchor[-1] = 10
        columns = [1, 7, 23, 29, 45, 51, 67, 73]
        p = fit.expand_candidates(anchor, columns, np.stack([np.zeros(8), np.ones(8)]))
        torch.testing.assert_close(p[:,0], p[:,1])
        torch.testing.assert_close(p[0,0], anchor)
        updated = anchor.clone()
        updated[columns] += fit.SCALE
        torch.testing.assert_close(p[1,1], updated)
        self.assertEqual(float(p[1,0,-1]), 10.)

    def test_matched_control_is_at_identical_timestamps(self):
        starts, lengths = np.array([2,4]), np.array([4,2])
        y = torch.arange(1,spi.N, dtype=torch.float32).view(1,1,1,-1,1).repeat(3,2,1,1,2)
        y[1] *= 2
        truth = torch.zeros_like(y[0])
        cost = fit.objective(y, truth, "matched", starts, lengths)
        # Frames 5 and 6 must count twice. Initial states at frames 2 and 4 don't count.
        expected = torch.tensor([3.,4.,5.,6.,5.,6.]).square().mean()
        torch.testing.assert_close(cost[:,0], expected*torch.tensor([1.,4.,1.]))
        full = fit.objective(y,truth,"pace",starts,lengths)
        torch.testing.assert_close(full[0,0],torch.arange(spi.N,dtype=torch.float32).square().mean())
        stacked = torch.stack([y[:,:,0,i:i+4] for i in starts],dim=2)
        torch.testing.assert_close(fit.objective(stacked, torch.zeros_like(stacked[0]),
                                                 "spi", starts,lengths),cost)

if __name__ == "__main__":
    unittest.main()
