"""Step 3.2 offline numerical tests. No GPU or robot access required."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_step32 import (
    N, DIM, DT, CENTER, STEPS, GROUPS, TARGETS, statistics, generate, envelope, search_layout,
)
from experiments.hip_roll.hip_roll_step32_validate import layout, SCENARIOS, PER_MODEL, LABELS, matched_chirp
from experiments.hip_roll.hip_roll_fim import conditional


class Step32(unittest.TestCase):
    def test_reference_limits(self):
        t=np.arange(N)*DT
        baseline=CENTER+.27*np.sin(2*np.pi*2*t)
        z=np.vstack([np.random.default_rng(32).random((50,DIM)),np.zeros(DIM),np.ones(DIM)])
        x=generate(z,baseline)
        self.assertTrue((envelope(x)<=envelope(baseline)+1e-5).all())
        np.testing.assert_allclose(x[:,:200],CENTER)
        np.testing.assert_allclose(x[:,-200:],CENTER)
        np.testing.assert_array_equal(generate(z[:1],baseline),x[:1])
        matched=matched_chirp(baseline,x[0])
        self.assertAlmostEqual(float(envelope(matched)[3]),float(envelope(x[0])[3]))
        self.assertTrue((envelope(matched)<=envelope(baseline)+1e-5).all())

    def test_statistics_match_projection(self):
        j=np.random.default_rng(3).normal(size=(8,N,2))
        j[4]+=1.5*j[2]
        y=np.zeros((1,2,9,N,2))
        y[:,:,1:]=j*np.asarray(STEPS)[:,None,None]
        st=statistics(y)
        full=conditional(j.transpose(1,2,0))
        np.testing.assert_allclose(st["info"][0,0],full[2],rtol=1e-10)
        np.testing.assert_allclose(st["cos"][0,1,0],full[1][2,4])
        coverage=np.max([conditional(seg)[3] for seg in np.split(j.transpose(1,2,0),4)],axis=0)
        np.testing.assert_allclose(st["coverage"][0,0],coverage,rtol=1e-8)
        self.assertAlmostEqual(st["default"][0,0],float(-np.log(coverage+1e-6).sum()))

    def test_layout(self):
        p=torch.tensor([.01,.05,.2,.3,.5,.6,.0,.0,10.])
        bounds=torch.tensor([[.01,1.]]*2+[[0.,2.]]*4+[[-.1,.1]]*2+[[0.,50.]])
        s=SimpleNamespace(names=["L","R"],ix=[0,1],bounds=bounds,
                          models={c:{t:p for t in GROUPS} for c in ("A_free","B_10ms")})
        ids,t,trial=search_layout(s,2)
        self.assertEqual(t[:19],[TARGETS[0]]*9+[TARGETS[1]]*9+["high_kp"])
        self.assertEqual(ids,[0]*19+[1]*19)
        ids,t,trial,nom,cols=layout(s)
        self.assertEqual(len(nom),len(LABELS)*len(SCENARIOS))
        self.assertEqual(nom,list(range(0,len(trial),PER_MODEL)))
        self.assertEqual(ids[nom[len(SCENARIOS)]],1)
        self.assertTrue((torch.stack(trial)>=bounds[:,0]).all())
        for k,h in enumerate(STEPS):
            self.assertAlmostEqual(float(trial[17+k][k]-p[k]),h)
        torch.testing.assert_close(trial[25],p)
        self.assertEqual(cols,list(range(8)))


if __name__=="__main__":
    unittest.main()
