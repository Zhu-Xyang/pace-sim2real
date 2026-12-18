"""CPU tests for S800 trajectory and constant hip-roll PD co-design."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_joint_refine import local_designs
from experiments.hip_roll import hip_roll_joint_search as search
from experiments.hip_roll import hip_roll_joint_validate as validation
from experiments.hip_roll.hip_roll_step32 import override_hip_gains


class JointDesign(unittest.TestCase):
    def test_hip_override_handles_shuffled_drive_and_repeated_trials(self):
        d = SimpleNamespace(stiffness=torch.arange(12.).reshape(3, 4), damping=torch.ones(3, 4))
        s = SimpleNamespace(drive=d, device="cpu", ix=[0, 2], drive_ix=torch.tensor([3, 2, 1, 0]))
        before = d.stiffness.clone()
        ids = torch.tensor([1, 0, 1])
        override_hip_gains(s, [[100., 23.], [300., 32.]], ids, 2)
        torch.testing.assert_close(d.stiffness[:, [0, 2]], before[:, [0, 2]])
        torch.testing.assert_close(d.damping[:, [0, 2]], torch.ones(3, 2))
        for j in [1, 3]:
            torch.testing.assert_close(d.stiffness[:, j], torch.tensor([300., 100., 300.]))
            torch.testing.assert_close(d.damping[:, j], torch.tensor([32., 23., 32.]))
        for bad in ([[1., 2.]], [[1., np.nan], [10., 20.]], [[1., 2.], [0., 1.]]):
            with self.assertRaises(ValueError):
                override_hip_gains(s, bad, ids, 2)

    def test_pd_bounds(self):
        z = np.zeros((3, search.DIM + 2))
        z[1, -2:] = 1.
        z[2, -2] = 1.
        np.testing.assert_allclose(search.decode(z), [search.LOW, search.HIGH, search.FIXED])
        z[1, -1] = 1.01
        with self.assertRaises(ValueError):
            search.decode(z)

    def test_delay_pairs_and_perturbations(self):
        p = torch.tensor([.01, .05, .2, .3, .5, .6, .0, .0, 10.], dtype=torch.float64)
        s = SimpleNamespace(names=["L", "R"], ix=[0, 1],
                            bounds=torch.tensor([[.01, 1.]]*2+[[0., 2.]]*4+[[-.1, .1]]*2+[[0., 50.]]),
                            models={"B_10ms": {t: p for t in validation.GROUPS}})
        ids, targets, batch, nom = search.layout(s, 2)
        self.assertEqual([ids[i] for i in nom], [0, 0, 1, 1])
        self.assertEqual(set(targets), {"high_kp"})
        a, b = torch.stack(batch[:2*search.SIZE]).chunk(2)
        torch.testing.assert_close(a[:, :-1], b[:, :-1])
        self.assertTrue((a[:, -1] == 8).all() and (b[:, -1] == 10).all())
        torch.testing.assert_close(a[0], a[-1])
        torch.testing.assert_close(a[1:3]-a[0], 2*(a[9:11]-a[0]))
        _, targets, params, nom, cols = validation.layout(s, len(validation.LABELS))
        self.assertEqual(targets[nom[-1]], "high_kd")
        self.assertEqual(validation.SCENARIOS[:2], [("high_kp", d) for d in search.LAGS])
        self.assertEqual(len(nom), len(validation.LABELS)*len(validation.SCENARIOS))
        x = torch.stack(params[:validation.COUNT])[:, cols].numpy()
        # A linear response should be recovered exactly, including a parameter on its bound.
        j = np.random.default_rng(321).normal(size=(18, 2, 8))
        y = np.einsum("bi,tki->btk", x, j)
        for i in range(len(validation.SCALES)):
            np.testing.assert_allclose(validation.derivatives(y, x, i), j, atol=1e-11)
        self.assertEqual(p[-1], 10)

    def test_local_design_pairs(self):
        t = np.arange(search.N) * .005
        wave = .37 + .2*np.sin(t*8.)
        labels = validation.LABELS
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            np.savez(out/"designs.npz", labels=labels, simulation_only=True, names=["L", "R"],
                     ix=[0, 1], template=np.stack([wave, -wave], axis=1),
                     commands=np.tile(wave, (len(labels), 1)),
                     gains=np.tile(search.FIXED, (len(labels), 1)))
            names, cmds, pd, *_ = local_designs(out)
        self.assertEqual(len(set(names)), 15)
        cells = slice(2, -1)
        self.assertEqual(len(np.unique(pd[cells], axis=0)), 6)
        np.testing.assert_array_equal(pd[2:-1:2], pd[3:-1:2])
        np.testing.assert_allclose(cmds[2:-1:2], np.tile(wave, (6, 1)))
        np.testing.assert_allclose(cmds[3:-1:2]-.37, (cmds[2:-1:2]-.37)*.97, atol=1e-12)

    def test_score_worst_delay_and_weak_parameter(self):
        x = np.ones((4, 2, 8))
        x[1:, :, :6] *= 2
        x[2, 1, :2] = .5
        x[3, :, 6:] = .25
        score, ratios = search.score(x, np.ones_like(x))
        np.testing.assert_allclose(ratios[0], 1.)
        self.assertEqual(score[0], 0.)
        self.assertGreater(score[1], score[3])
        self.assertGreater(score[3], 0.)
        self.assertLess(score[2], 0.)


if __name__ == "__main__":
    unittest.main()
