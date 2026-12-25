"""Controller-tick alignment and phase boundaries for the offline Hip Yaw audit."""
import unittest

import numpy as np

from t800pro_preview import N, phase_metrics


class HipChirpTest(unittest.TestCase):
    def test_three_hz_taper_and_mirroring(self):
        from t800pro_hip_chirp import chirp, DT
        for pair, amp, sign, speed in [('hip_pitch', .11, 1, 1.09), ('hip_yaw', .28, -1, 3.17)]:
            center = np.array([-.45, -.45, .42]) if sign == 1 else np.array([0., 0., .35])
            cmd, freq, window = chirp(pair, center, np.array([amp, sign*amp, 0.]))
            self.assertEqual(cmd.shape, (11000, 3))
            np.testing.assert_allclose(cmd[:500], np.tile(center, (500,1)))
            np.testing.assert_allclose(cmd[-500:], np.tile(center, (500,1)))
            np.testing.assert_allclose(cmd[:, 2], center[2])
            np.testing.assert_allclose(cmd[:, 0], sign*cmd[:, 1])
            self.assertLess(np.max(np.abs(np.diff(cmd[:, 0])))/DT, speed)
            np.testing.assert_allclose(freq[9000:10500], 3.)
            self.assertTrue(np.all(np.diff(freq[500:10500])>=0))
            np.testing.assert_allclose(window[9000:9500],window[9000])
            tone = cmd[9000:9500, 0]-center[0]
            self.assertEqual(np.argmax(abs(np.fft.rfft(tone))), 3)
            self.assertLess(np.ptp(tone), 2*amp)
            flat, freq2, win2 = chirp(pair, center, np.array([amp, sign*amp, 0.]), tapered=False)
            np.testing.assert_array_equal(freq, freq2)
            np.testing.assert_allclose(win2[1500:9500], 1.)
            np.testing.assert_allclose(flat[:,0],sign*flat[:,1])
            np.testing.assert_allclose(flat[:,2],center[2])
            self.assertAlmostEqual(np.ptp(flat[9000:9500,0]),2*amp,places=4)
            self.assertTrue(np.all(window<=win2))


class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.cmd = np.zeros((N, 22))
        self.pos = np.zeros((N+1, 22))
        self.vel = np.zeros_like(self.pos)
        self.force = np.zeros(N)

    def metrics(self, start=0, end=N):
        m = dict(effort_limit=[100]*22, tracking_error_limit=.75, sweep_tracking_error_limit=.85,
                 measured_velocity_limit=12.)
        rows = phase_metrics('test', start, self.pos[start:end+1], self.vel[start:end+1],
                             np.zeros_like(self.cmd[start:end]), self.force[start:end], self.cmd,
                             np.ones((2, 22)), m, np.tile([-2., 2.], (22, 1)))
        return {row['phase']: row for row in rows}

    def test_previous_command_and_active_only(self):
        self.cmd[3999:4001, 2] = .8
        self.cmd[13999:14001, 8] = .8
        self.cmd[4001, 1] = .8
        self.cmd[4002, 8] = 1.
        self.pos[4003, 8] = 1.
        rows = self.metrics()
        for phase in ('rest1', 'active', 'rest2'):
            self.assertEqual(rows[phase]['tracking_frames'], 1)
        self.assertEqual(rows['plan22']['tracking_frames'], 3)
        self.assertEqual(rows['active']['yaw_peak_rad'], .8)

    def test_center_offset_and_unrecorded_last_feedback(self):
        self.vel[2501, 8] = 12.1
        self.force[3499] = 1.1
        self.force[3500] = 1.
        rows = self.metrics(2500, N-1)
        self.assertNotIn('entry', rows)
        self.assertAlmostEqual(rows['hold']['first_violation_s'], 5.002)
        self.assertEqual(rows['hold']['last_contact_s'], 7.)
        self.assertEqual(rows['plan22']['samples'], 10999)
        self.assertEqual(rows['plan22']['contact_frames'], 0)

    def test_delay_grid_and_kd_control(self):
        from t800pro_preview import delay_cases, DELAYS, VARIANTS, YAW
        commands = np.arange(3*7*22).reshape(3, 7, 22)
        gains = np.ones((3, 2, 22))
        gains[2, 0, YAW] = 21.
        gains[2, 1, YAW] = .51
        labels, refs, pd = delay_cases(commands, gains)
        self.assertEqual(len(set(labels)), 44)
        self.assertIn(4, DELAYS)
        for ms in DELAYS:
            for case in VARIANTS:
                i = labels.index((case, ms))
                source = 'ABC'.index(case[0])
                np.testing.assert_array_equal(refs[i], commands[source])
                expected = gains[source].copy()
                if case == 'Ckd1':
                    expected[1, YAW] = 1.
                np.testing.assert_array_equal(pd[i], expected)
        np.testing.assert_array_equal(gains[2, 1, YAW], [.51, .51])
