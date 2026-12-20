"""CPU regression tests for Step 2.5, no simulator startup."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
import queue_step25_arms as queue
from unittest.mock import patch

import torch

from experiment_utils import (validate_recording, configure_recording_clock, configure_s800_multirate,
                              multirate_metadata, sdk_robot_name, single_rate_metadata, convert_delay_units)
from hip_roll_step25 import params_for_case


def load_drive():
    """Isolate PACE's clock from Isaac's DC motor model using a unit-gain motor."""
    class Motor:
        def compute(self, action, joint_pos, joint_vel):
            action.joint_efforts = action.joint_positions - joint_pos
            return action

        def reset(self, env_ids):
            pass

    path = Path(__file__).resolve().parents[2]/'source/pace_sim2real/pace_sim2real/utils/pace_actuator.py'
    spec = importlib.util.spec_from_file_location('test_drive', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        'isaaclab.actuators': SimpleNamespace(DCMotor=Motor),
        'isaaclab.utils.types': SimpleNamespace(ArticulationActions=object),
        'isaaclab.utils': SimpleNamespace(DelayBuffer=object),
    }):
        spec.loader.exec_module(module)
    return module.PaceDCMotor500Hz


class History:
    def __init__(self, delay):
        self.delay = delay

    def reset(self, env_ids):
        self.values = []

    def compute(self, value):
        self.values.append(value)
        return self.values[max(0, len(self.values)-1-self.delay)]


class MultirateTests(unittest.TestCase):
    def test_hold_and_delay(self):
        cls = load_drive()
        for lag in (0, 10, 15):
            drive = cls.__new__(cls)
            drive.encoder_bias = 0.
            drive.torques_delay_buffer = History(lag)
            for _ in range(2):
                drive.reset()
                for t in range(40):
                    action = SimpleNamespace(joint_positions=100*(t//5))
                    applied = drive.compute(action, t, 0).joint_efforts
                    # Physical feedback increments every tick. A command sent
                    # at t=5 must not affect a PD update until t=6.
                    sample = 2*(max(0, t-lag)//2)
                    self.assertEqual(applied, 100*(sample//5)-sample)
                self.assertEqual((drive.physics_ticks, drive.pd_ticks), (40, 20))

    def test_delay_units_and_frozen_prior(self):
        b = torch.tensor([[0., 1.]]*8+[[0., 50.]])
        p = torch.tensor([.5, 4.]*4+[5.])
        for fixed in (None, 10, 15):
            bounds, warm = params_for_case(b, [0], p, fixed)
            self.assertEqual(warm[-1], 25 if fixed is None else fixed)
            self.assertTrue(torch.all(bounds[:, 0] < bounds[:, 1]))
            self.assertTrue(torch.all(bounds[1:8:2, 1] >= 4))
            self.assertEqual(p[-1], 5)

    def test_effective_delay_conversion(self):
        for raw, source_ms in ((2.1, 5), (9.8, 1), (5., 2)):
            params = torch.tensor([.25, raw])
            actual = convert_delay_units(params, source_ms, 2)
            torch.testing.assert_close(actual, torch.tensor([.25, 5.]))
            self.assertEqual(params[-1], torch.tensor(raw))
        with self.assertRaisesRegex(ValueError, "15 ms"):
            convert_delay_units(torch.tensor([15.]), 1, 2)

    def test_new_and_legacy_clocks(self):
        for dt, steps in ((.002, 2), (.005, 5)):
            drive = SimpleNamespace()
            cfg = SimpleNamespace(sim=SimpleNamespace(dt=.002),
                sim2real=SimpleNamespace(bounds_params=torch.zeros(9,2)),
                scene=SimpleNamespace(robot=SimpleNamespace(actuators={'joints': drive})))
            rec = dict(physics_dt=dt, decimation=1, runtime_simulation=False, delay_mode='torque')
            data = dict(time=torch.arange(11)*dt, experiment=rec, dof_pos=torch.zeros(11,1),
                        des_dof_pos=torch.zeros(11,1))
            configure_recording_clock(cfg, rec)
            self.assertEqual((cfg.sim.dt, cfg.decimation, drive.max_delay), (dt, 1, 50//steps))
            self.assertEqual(cfg.sim2real.bounds_params[-1,1], 50//steps)
            if dt == .002:
                for robot in ("t800pro_sim", "s800_sim"):
                    for mode in ("command", "torque"):
                        rec.update(robot_name=robot, delay_mode=mode)
                        meta = single_rate_metadata(cfg.sim.dt, mode)
                        self.assertEqual((meta["pd_dt"], meta["sample_dt"], meta["delay_step_ms"]), (.002, .002, 2))
                        validate_recording(data, ['hip'], [0], meta)
                        with self.assertRaisesRegex(ValueError, 'legacy'):
                            configure_s800_multirate(cfg, data, mode)
                        with self.assertRaises(ValueError):
                            validate_recording(data, ['hip'], [0], dict(meta, physics_dt=.001, decimation=2),
                                               s800_multirate=True)
                with self.assertRaises(ValueError):
                    configure_recording_clock(cfg, dict(rec, sample_dt=.005))
                continue
            with patch.dict(sys.modules, {'pace_sim2real.utils.pace_actuator': SimpleNamespace(PaceDCMotor500Hz=object)}):
                configure_s800_multirate(cfg, data, 'torque')
            self.assertEqual((cfg.sim.dt, cfg.decimation, drive.max_delay), (.001, steps, 50))
            self.assertEqual(cfg.sim2real.bounds_params[-1,1], 50)
            current = multirate_metadata()
            validate_recording(data, ['hip'], [0], current, s800_multirate=True)
            current['decimation'] = 7-steps
            with self.assertRaises(ValueError):
                validate_recording(data, ['hip'], [0], current, s800_multirate=True)
        self.assertEqual(sdk_robot_name({'sample_dt':.005}), 's800_sim')
        self.assertEqual(sdk_robot_name({'robot':'t800pro','sample_dt':.002}), 't800pro_sim')
        with self.assertRaises(ValueError):
            sdk_robot_name({'sample_dt':.002})

    def test_recording_clock_guard(self):
        rec = dict(physics_dt=.005, decimation=1, runtime_simulation=False, delay_mode='command')
        data = dict(time=torch.arange(4)*.005, experiment=rec,
                    dof_pos=torch.zeros(4,1), des_dof_pos=torch.zeros(4,1))
        now = dict(physics_dt=.001, decimation=5, delay_mode='torque')
        def check(**options):
            validate_recording(data, ['hip'], [0], now, allow_real_delay_override=True, **options)
        check(s800_multirate=True)
        with self.assertRaises(ValueError):
            check()
        rec['runtime_simulation'] = True
        with self.assertRaises(ValueError):
            check(s800_multirate=True)
        rec['runtime_simulation'] = False
        data['time'][2] += .001
        with self.assertRaises(ValueError):
            check(s800_multirate=True)


class ArmQueueTests(unittest.TestCase):
    def test_wait_for_final_replay_and_exit(self):
        with TemporaryDirectory() as tmp:
            hip = Path(tmp)
            status = hip/"status.txt"
            status.write_text("time completed 1000/1000")
            self.assertFalse(queue.ready(hip))
            status.write_text("time DONE 1000/1000, 27 cross-replays")
            self.assertFalse(queue.ready(hip))
            (hip/"final_cross.pt").write_bytes(b"test")
            states = [SimpleNamespace(stdout=state, stderr="") for state in ("active", "inactive")]
            with patch.object(queue.subprocess, "run", side_effect=states), patch.object(queue.time, "sleep") as wait:
                queue.wait_for_hip("hip.service", hip)
                wait.assert_called_once_with(30)
            with patch.object(queue.subprocess, "run", return_value=SimpleNamespace(stdout="failed", stderr="")):
                with self.assertRaises(RuntimeError):
                    queue.wait_for_hip("hip.service", hip)
            status.write_text("time generation 125/1000")
            with patch.object(queue.subprocess, "run", return_value=states[1]):
                with self.assertRaises(RuntimeError):
                    queue.wait_for_hip("hip.service", hip)


if __name__ == '__main__':
    unittest.main()
