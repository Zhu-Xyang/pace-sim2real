"""CPU-only tests. No simulator, recordings or SDK required."""
import unittest

import numpy as np

import t800pro_cycle as cycle


class CycleTests(unittest.TestCase):
    names = ['J00_HIP_PITCH_L','J03_KNEE_PITCH_L','J06_HIP_PITCH_R','J09_KNEE_PITCH_R',
             'J04_ANKLE_PITCH_L','J10_ANKLE_PITCH_R']

    def test_independent_gains(self):
        base = np.ones((2,6))
        gains = cycle.plan_pd(self.names,base,'knee_pitch',(156,8.5),{'HIP_PITCH':(810,18.75)})
        np.testing.assert_array_equal(gains,[[810,156,810,156,1,1],[18.75,8.5,18.75,8.5,1,1]])
        np.testing.assert_array_equal(base,1)
        for holds in ({'KNEE_PITCH':(3,2)}, {'UNKNOWN':(3,2)}, {'HIP_PITCH':(np.nan,2)}):
            with self.assertRaises(ValueError):
                cycle.plan_pd(self.names,base,'knee_pitch',(156,8.5),holds)

    def test_path_stops_at_each_waypoint(self):
        pts = np.array([[.2,0],[.2,.35],[.2,.70],[.2,1.05]])
        q = cycle.entry_path(np.zeros(2),pts,5000)
        np.testing.assert_allclose(q[1249::1250],pts,atol=1e-7)
        self.assertLess(abs(q[1250]-q[1249]).max(),1e-6)
        self.assertTrue((np.diff(q,axis=0)>=0).all())
        with self.assertRaises(ValueError):
            cycle.entry_path(np.zeros(2),pts,5001)

    def test_cycle_covers_all_ticks(self):
        for n in (2500,5000):
            phases = cycle.phase_ranges(n)
            blocks = list(phases.values())[:8]
            self.assertEqual(blocks[0][0],0)
            self.assertTrue(all(a[1]==b[0] for a,b in zip(blocks,blocks[1:])))
            self.assertEqual(phases['plan22'],(n+1000,n+12000))
            self.assertEqual(phases['cycle'],(0,n+14750))
            self.assertEqual(phases['cycle'][1],blocks[-1][1])


class SeatedKneeTests(unittest.TestCase):
    def test_same_phase_and_approach(self):
        from types import SimpleNamespace
        import t800pro_knee_stand as knee
        q = knee.posture(0.,.2,1.05)
        base = SimpleNamespace(center=q,plan=np.tile(q,(3,11000,1)),gains=np.ones((3,2,22)))
        base.plan[:,1000,knee.KNEE] += .25
        b = knee.design(base,'check',(1.6,.24,1.4),(1080,32),.8)
        b.center[[2,8]] = [-.15,.15]
        b.refs[:,:,[2,8]] = b.center[[2,8]]
        start = knee.posture(.51,.34,.05)
        knee.sequence(b,start)
        self.assertEqual(b.refs.shape,(3,21500,22))
        np.testing.assert_array_equal(b.refs[:,:,3],b.refs[:,:,9])
        np.testing.assert_allclose(b.refs[:,7000,3],1.6,atol=1e-6)
        np.testing.assert_allclose(b.refs[2,4999],b.center)
        np.testing.assert_allclose(b.refs[2,-1],start)
        np.testing.assert_array_equal(b.gains[2][:,knee.PITCH],[[1080,1080],[32,32]])
        np.testing.assert_array_equal(base.gains,1)
        self.assertLess(abs(np.diff(b.refs[2,:5000],axis=0)).max(),.002)
