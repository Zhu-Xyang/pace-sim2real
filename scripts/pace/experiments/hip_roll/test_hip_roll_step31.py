"""Check feasible differencing, exact lag units and time windows without Isaac."""
import unittest

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_step31 import derivative, windows
from experiments.hip_roll.hip_roll_step31_replay import design, GROUPS, STEPS, SCALES


class Step31Tests(unittest.TestCase):
    def setUp(self):
        self.bounds = torch.tensor([[.01, 1.]]*2+[[0.,10.]]*4+[[-.2,.2]]*2+[[0.,50.]])
        self.models = {}
        for case, lag in (("legacy",15.), ("A_free",8.), ("B_10ms",10.)):
            self.models[case] = {g: torch.tensor([.01, .08, 1., 2., 3., 4., .01, .02, lag])
                                 for g in GROUPS}

    def test_boundary_slope(self):
        keys, params, cols = design(1000,[0,1],2,self.models,self.bounds)
        p = dict(zip(keys,params[:,cols].double().numpy()))
        weights = np.arange(1,9)
        pred = {key: np.full((2,2), v[:8]@weights) for key,v in p.items()}
        for scale in SCALES:
            jac, sides, _ = derivative(pred,p,"A_free/low_kp/low_kp",scale,np.array(STEPS))
            np.testing.assert_allclose(jac[0,0],weights,rtol=1e-5)
            self.assertEqual(sides,["forward"]+["central"]*7)
        self.assertTrue((params >= self.bounds[:,0]).all())

    def test_exact_lag(self):
        keys, p, _ = design(200,[0,1],2,self.models,self.bounds)
        self.assertFalse(any(key.startswith("A_free/") for key in keys))
        self.assertEqual(p[keys.index("legacy/low_kp/low_kp"),-1],15.)
        self.assertTrue((p[:,-1]%5 == 0).all())

    def test_disjoint_windows(self):
        w = windows(np.arange(4400)*.005)
        self.assertEqual(w["middle9_13"].sum(),800)
        self.assertTrue(np.all(w["middle9_13"] != w["outside9_13"]))
        self.assertTrue(np.all(sum(w[f"seg{i}"] for i in range(1,5))==1))
