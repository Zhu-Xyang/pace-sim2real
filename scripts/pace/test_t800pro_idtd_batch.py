"""CPU tests of joint-specific IDTD references, without the robot recordings."""
import unittest
import numpy as np
import t800pro_idtd_batch as batch


class ReferenceTest(unittest.TestCase):
    def test_joint_specific_envelopes(self):
        for center, amp, freq in [([-.45,-.45],[.11,.11],1.75),
                                  ([.37,-.37],[.27,-.27],4.),
                                  ([1.925,1.925],[.4,.4],4.)]:
            t = np.arange(10000)*.002
            gate = .5-.5*np.cos(np.pi*np.minimum(t,t[-1]-t).clip(0,2)/2)
            y = np.pad(gate*np.sin(2*np.pi*(.1*t+(freq-.1)/40*t*t)),(500,500))
            center, amp = np.array(center,dtype='f'), np.array(amp,dtype='f')
            base = (center+y[:,None]*amp).astype('f')
            r = dict(center_rad=center,signed_amplitude_rad=amp,kp=np.array([90.,90.]),
                     kd=np.ones(2),f0=.1,f1_per_joint=np.full(2,freq),ramp=2.)
            class Array(np.ndarray):
                def numpy(self):
                    return np.asarray(self)
            d = dict(experiment={k:v.view(Array) if isinstance(v,np.ndarray) else v for k,v in r.items()},
                     fit={'fitted_joints':[0,1]},des_dof_pos=base.view(Array))
            z = batch.new_knots(6,np.random.default_rng(4))
            refs, scales = batch.render(d,z)
            self.assertTrue((scales>0).all())
            np.testing.assert_allclose(refs[:, :500],np.broadcast_to(center,(6,500,2)))
            np.testing.assert_allclose(refs[:, -500:],np.broadcast_to(center,(6,500,2)))
            np.testing.assert_allclose((refs-center)[:,:,0]/amp[0],(refs-center)[:,:,1]/amp[1],atol=2e-6)
            self.assertTrue((batch.idtd.budget((refs-center).transpose(0,2,1))
                             <= batch.idtd.budget((base-center).T)+1e-6).all())

    def test_suspension_hold_scales_leave_sweep_gains_untouched(self):
        for pair, _, pr, yaw in batch.HOLD_TESTS:
            f = batch.held_factors(pair, pr, yaw)
            expected = np.ones(22, dtype='f')
            if pair == 'knee_pitch':
                expected[:3] = expected[6:9] = [pr, pr, yaw]
            np.testing.assert_array_equal(f, expected)
            self.assertTrue(((0 < f) & (f <= 1)).all())
        np.testing.assert_array_equal(batch.held_factors('hip_roll', .5, .75), np.ones(22))
