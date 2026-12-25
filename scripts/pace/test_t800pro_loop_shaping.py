"""Small-signal checks for the T800 Pro screen. No recordings or simulator needed."""
import unittest

import numpy as np
from scipy.linalg import expm

import t800pro_loop_shaping as ls


class LoopTest(unittest.TestCase):
    def test_information_and_bandwidth(self):
        # Exactly redundant signals carry no conditional information.
        u = np.array([1., 2., 3.])
        np.testing.assert_allclose(ls.conditional_energy([u, -2*u]), 0, atol=1e-18)
        np.testing.assert_allclose(ls.conditional_energy([u, np.array([2., -1., 0.])]), [14., 5.])
        response = .3/(1+1j*ls.FREQ/2)
        self.assertAlmostEqual(ls.bandwidth(response, .3), 2*np.sqrt(10**.3-1), places=4)
        self.assertIsNone(ls.bandwidth(np.ones(5), 1))

    def test_ankle_and_idtd_do_not_share_a_reference(self):
        labels, ratios, _ = ls.controls("ankle_roll", (17.16, .5), "ankle_hold/06_ankle_roll")
        self.assertNotIn("old_C_PD", labels)
        self.assertEqual(len(ratios), 1421)
        with self.assertRaises(AssertionError):
            ls.controls("hip_roll", (200., 22.565), "idtd/08_hip_roll")

    def test_open_axis_matches_full_closed_transfer(self):
        # Off-diagonal inertia and a non-zero derivative gain on both axes.
        mass = np.array([[.3, .12], [.12, .18]])
        a = np.zeros((6, 6))
        a[:2, 2:4] = np.eye(2)
        a[2:4] = np.linalg.solve(mass, np.c_[-3*np.eye(2), -.5*np.eye(2), np.eye(2)])
        disc = expm(ls.H*a)
        ad, bd = disc[:4, :4], disc[:4, 4:]
        f = np.array([[80., 0., 4., 0.], [0., 70., 0., .9]])
        gains = np.array([[50., 2.]])
        freq = np.array([.15, 1., 2., 5., 10., 80., 250.])
        for delay in (0, 1, 3, 4):
            pq, pv = ls.open_axis(ad, bd, delay, f, 1, freq)
            response = 50*pq/(1 + 50*pq + 2*pv)
            matrix = ls.closed_matrix(ad, bd, delay, f, 1, gains)[0]
            injection = np.zeros(len(matrix))
            if delay:
                injection[-1] = 50
            else:
                injection[:] = 50*bd[:, 1]
            expected = [np.linalg.solve(z*np.eye(len(matrix))-matrix, injection)[1]
                        for z in np.exp(2j*np.pi*freq*ls.H)]
            np.testing.assert_allclose(response, expected, atol=1e-10)

    def test_nearest_crossing_and_nyquist(self):
        # Cross at -110 and -160 degrees. The second crossing limits phase margin.
        loop = np.array([[.5, 2., 2., .5, .25]])*np.exp(1j*np.deg2rad([-110, -110, -160, -160, -180]))
        result = ls.margins(loop, np.array([1., 4., 9., 16., 250.]))
        self.assertEqual(result["crossings"][0], 2)
        self.assertAlmostEqual(result["PM_deg"][0], 20.)
        self.assertAlmostEqual(result["fc_Hz"][0], 12.)
        self.assertAlmostEqual(result["GM_dB"][0], 20*np.log10(4))

    def test_no_crossover_is_not_accepted(self):
        loop = np.array([[.2-.3j, .1-.2j, -.05+0j]])
        result = ls.margins(loop, np.array([.1, 10., 250.]))
        self.assertTrue(np.isnan(result["PM_deg"][0]))


if __name__ == "__main__":
    unittest.main()
