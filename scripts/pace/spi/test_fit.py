"""Exercise the unified entry without Isaac, optimization or local recording dependencies."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import fit_spi as cli
from spi.records import select_joints


class FitPlan(unittest.TestCase):
    def test_hybrid_uses_same_candidates_and_training_records_for_both_terms(self):
        records = [dict(time=torch.arange(n)) for n in (5, 5, 12)]
        plan = SimpleNamespace(train=[0, 1], records=records, starts=[0],
                               lengths=torch.tensor([2]), weights=torch.tensor([[.5, .5]]))
        s = SimpleNamespace(device="cpu")
        params = torch.ones(3, 9)

        def batch(scene, ids, pop, starts, steps, **kwargs):
            self.assertEqual(ids, [0, 1])
            self.assertEqual(pop, 3)
            self.assertIsNone(kwargs["delay_ms"])
            return SimpleNamespace(truth=torch.zeros(2, 1, steps, 1),
                                   continuous=kwargs.get("continuous", False))

        def predict(scene, b, p):
            self.assertIs(p, params)
            factor = 3. if b.continuous else 2.
            return (torch.ones(3, *b.truth.shape) * factor *
                    torch.arange(1, 4)[:, None, None, None, None])

        with patch.object(cli, "make_batch", side_effect=batch), patch.object(cli, "rollout", side_effect=predict):
            for w in (None, 0., .25, 1.):
                args = SimpleNamespace(full_weight=w, delay_ms=10, free_delay=True)
                mixed, clips, full = cli.training_objective(s, plan, args, 3)(params)
                scale = torch.arange(1., 4.)[:, None].square().expand(3, 2)
                # The first of five whole-record frames has zero error by construction.
                expected = scale * ((1-(w or 0))*4 + (w or 0)*9*4/5)
                torch.testing.assert_close(mixed, expected)
                self.assertEqual(clips is None, w == 1.)
                self.assertEqual(full is None, not w)

    def test_joint_selection(self):
        names = ["J01_HIP_ROLL_L","J07_HIP_ROLL_R","J16_ELBOW_PITCH_L","J18_WRIST_PITCH_L",
                 "J30_ELBOW_PITCH_R"]
        arms = dict(joint_names=names, excited=[names[2],names[4]])
        legs = dict(joint_names=names, excited=names[:2])
        self.assertEqual(select_joints([arms],"elbow_pitch"),[2,4])
        self.assertEqual(select_joints([arms],"J16_ELBOW_PITCH_L"),[2])
        self.assertEqual(select_joints([legs]),[0,1])
        for records, key in (([arms],"wrist_pitch"),([arms,legs],"auto"),([legs],"elbow_pitch")):
            with self.assertRaises(ValueError):
                select_joints(records,key)

    def test_active_dimensions_and_frozen_delay(self):
        names = ["J16_ELBOW_PITCH_L", "J18_WRIST_PITCH_L", "J30_ELBOW_PITCH_R"]
        data = dict(joint_names=names,excited=[names[0],names[2]],experiment=dict(rest=.1,group="arms"),
                    time=torch.arange(640)*.005)
        with TemporaryDirectory() as tmp, patch.object(cli,"load_records",return_value=[data,data]), patch("builtins.print"):
            prior = Path(tmp)/"prior.pt"
            torch.save(torch.ones(13),prior)
            args = cli.parse_args(["--data","train","--validate","test","--delay-ms","15",
                                   "--warm-start",str(prior),"--check"])
            plan = cli.prepare(args)
            self.assertEqual(plan.train,[0])
            self.assertEqual(plan.count,args.clips*args.population)
            self.assertEqual(plan.cols,[0,2,3,5,6,8,9,11])
            self.assertTrue((plan.starts+plan.lengths <= 620).all())
            values = cli.candidates(plan,torch.ones(2,8),torch.ones(8))
            torch.testing.assert_close(values[:,plan.cols],torch.full((2,8),2.))
            torch.testing.assert_close(values[:,1:12:3],torch.ones(2,4))
            self.assertEqual(values[0,-1],15)
            self.assertEqual([row["joint"] for row in cli.parameter_rows(plan,values[0])],data["excited"])

    def test_free_delay_adds_one_rounded_coordinate_for_both_sides(self):
        names = ["J01_HIP_ROLL_L", "J07_HIP_ROLL_R"]
        data = dict(joint_names=names, excited=names, experiment=dict(rest=1., group="legs"),
                    time=torch.arange(4400)*.005)
        with TemporaryDirectory() as tmp, patch.object(cli, "load_records", return_value=[data]), \
                patch("builtins.print"):
            prior = Path(tmp)/"prior.pt"
            torch.save(torch.ones(9), prior)
            for mode in ("command", "torque"):
                args = cli.parse_args(["--data","train","--warm-start",str(prior),"--free-delay",
                                       "--delay-mode",mode,"--full-weight","0","--check"])
                plan = cli.prepare(args)
                self.assertEqual(plan.cols, list(range(9)))
                bounds, mean, scale = cli.search_space(plan, torch.tensor([[0.,2.]]*8+[[0.,50.]]))
                self.assertEqual(bounds[-1].tolist(), [0,50])
                self.assertEqual((mean[-1].item(),scale[-1].item()), (10.,5.))
                z = torch.zeros(5,9)
                z[:,-1] = torch.tensor([-2.,-.65,0.,.76,8.])
                p = cli.candidates(plan,z,scale)
                self.assertEqual(p[:,-1].tolist(), [0,7,10,14,50])
                self.assertTrue((p[:,:-1] == 1).all())
                self.assertEqual([r["delay_ms"] for r in cli.parameter_rows(plan,p[1])], [7,7])

    def test_full_validation_splits_and_trims_holdout(self):
        names = ["J16_ELBOW_PITCH_L","J30_ELBOW_PITCH_R"]
        records = [dict(recording_path=tag,dof_pos=torch.zeros(n,2),time=torch.arange(n))
                   for tag,n in (("a",5),("b",3))]
        plan = SimpleNamespace(records=records,train=[0],names=names,joints=names,selected=[0,1])
        s = SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(num_envs=2)))
        args = SimpleNamespace(delay_mode="command",delay_ms=10,validate=["b"])
        p = torch.zeros(9)
        p[-1] = 13
        p[6:8] = .125
        positions = torch.full((1,2,1,4,2),.125)
        positions[0,1,0,2:] = 100.
        with TemporaryDirectory() as tmp, patch.object(cli,"make_batch") as batch, \
                patch.object(cli,"rollout",return_value=positions), patch("builtins.print"):
            out = Path(tmp)
            cli.validate(s,plan,args,out,p)
            self.assertTrue(batch.call_args.kwargs["continuous"])
            self.assertEqual(batch.call_args.kwargs["delay_ms"], 13)
            with (out/"validation.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["split"] for r in rows],["train","held_out"])
            self.assertEqual([float(r["rmse_deg"]) for r in rows],[0.,0.])


if __name__ == "__main__":
    unittest.main()
