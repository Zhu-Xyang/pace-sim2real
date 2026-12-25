"""CPU-only checks for the 22-axis T800 Pro, with the prepared no-hand URDF."""
import unittest

import numpy as np

import t800pro_coupled as coupled


@unittest.skipUnless(coupled.URDF.exists(), "prepare_t800pro.py assets required")
class CoupledTests(unittest.TestCase):
    def test_only_requested_limb_moves_during_sweep(self):
        for group, indices in [('arms', range(12, 22)), ('legs', range(12))]:
            for held in (False, True):
                b = coupled.plan(group, held)
                np.testing.assert_array_equal(b.selected, indices)
                np.testing.assert_array_equal(np.flatnonzero(np.ptp(b.commands, axis=0)), indices)
                self.assertEqual(b.commands.shape, (11000, 22))
                self.assertEqual(b.cycle.shape, (16500 if group == 'arms' else 21000, 22))
                self.assertFalse((b.commands[:501] - b.center).any())
                self.assertFalse((b.commands[-501:] - b.center).any())
                if group == 'arms':
                    self.assertFalse(b.commands[:, :12].any())
                else:
                    np.testing.assert_allclose(b.commands[:, [13, 18]], np.tile([.55, -.55], (11000, 1)))
                velocity, correlation = coupled.checks(b)
                self.assertLess(correlation, .25)
                self.assertLess(velocity.max(), 4.)

    def test_seated_approach_and_return(self):
        from t800pro_knee_stand import posture
        for held in (False, True):
            b = coupled.plan('legs', held)
            np.testing.assert_allclose(b.center[:6], [-1.55, .28, -.12, 1.12, 0., 0.])
            np.testing.assert_allclose(b.center[6:12], [-1.55, -.28, .12, 1.12, 0., 0.])
            np.testing.assert_array_equal(b.cycle[0], posture(.51,.34,.05))
            np.testing.assert_array_equal(b.cycle[1749], posture(.94,.32,.40))
            np.testing.assert_array_equal(b.cycle[2999], posture(1.32,.28,.90))
            np.testing.assert_array_equal(b.cycle[:4250], b.cycle[:-4251:-1])
            np.testing.assert_allclose(b.cycle[5250:16250], b.commands, atol=1e-7)
            self.assertEqual(coupled.LEG_PHASES['sweep'], (b.active.start, b.active.stop))
            self.assertEqual(coupled.LEG_PHASES['return'][1], len(b.cycle))

    def test_held_recording_changes_phase_only(self):
        for group in coupled.SPECS:
            base, held = coupled.plan(group), coupled.plan(group, True)
            for key in ('pd', 'center', 'amp', 'end'):
                np.testing.assert_array_equal(getattr(base, key), getattr(held, key))
            self.assertTrue((held.phase[held.selected] != base.phase[base.selected]).all())
            for b in (base, held):
                for i in b.left:
                    j = b.keys.index((b.keys[i][0], 'R'))
                    sign = -1 if group == 'legs' or 'PITCH' not in b.names[i] else 1
                    np.testing.assert_allclose(b.commands[:, j] - b.center[j],
                                               sign * (b.commands[:, i] - b.center[i]), atol=1e-7)

    def test_chirp_phase_and_envelope(self):
        for group in coupled.SPECS:
            b = coupled.plan(group)
            for t in (.5, 2., 10., 17., 19.5):
                i = 500 + round(t * coupled.HZ)
                phase = 2 * np.pi * t * (.1 + (b.end - .1) * t / 40) + np.deg2rad(b.phase)
                edge = min(t, 19.998 - t, 2.)
                wave = b.amp * np.sin(phase) * np.sin(np.pi * edge / 4)**2
                np.testing.assert_allclose(b.commands[i], b.center + wave, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
