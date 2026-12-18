"""CPU regression tests for Step 2.5, no simulator startup."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiment_utils import multirate_metadata, validate_recording
from experiments.hip_roll import queue_step25_arms as queue
from experiments.hip_roll.hip_roll_step25 import params_for_case


def load_drive(mode="torque"):
    """Isolate PACE's clock from Isaac's DC motor model using a unit-gain motor."""
    class Motor:
        def compute(self, action, joint_pos, joint_vel):
            action.joint_efforts = (action.joint_positions - joint_pos
                                    + getattr(action, "joint_velocities", 0) - joint_vel
                                    + getattr(action, "joint_efforts", 0))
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
    return module.PaceDCMotor500HzCmdDelay if mode == "command" else module.PaceDCMotor500Hz


class History:
    def __init__(self, delay):
        self.delay = delay

    def reset(self, env_ids):
        self.values = []

    def compute(self, value):
        self.values.append(value)
        return self.values[max(0, len(self.values)-1-self.delay)]


class MultirateTests(unittest.TestCase):
    def test_command_mode_delays_inputs_only_and_restarts_with_recorded_history(self):
        def replay(mode, lag, start, end):
            cls = load_drive(mode)
            drive = cls.__new__(cls)
            drive.encoder_bias = 0.5
            drive.torques_delay_buffer = History(lag)
            self.assertEqual(drive.delay_mode, mode)
            for _ in range(2):
                drive.reset()
                values = []
                for t in range(start, end):
                    u = torch.tensor([[float(t//5)]])
                    action = SimpleNamespace(joint_positions=100*u, joint_velocities=10*u, joint_efforts=u)
                    effort = drive.compute(action, t, 2*t).joint_efforts.item()
                    values.append(effort)
                    if mode == "command":
                        pd_tick = t - t%2
                        target_tick = max(start, pd_tick-lag)
                        self.assertEqual(effort, 111*(target_tick//5) - 3*pd_tick + .5)
                self.assertEqual((drive.physics_ticks, drive.pd_ticks), (end-start, (end-start+1)//2))
            return values

        self.assertEqual(replay("command", 0, 0, 50), replay("torque", 0, 0, 50))
        self.assertNotEqual(replay("command", 10, 0, 50), replay("torque", 10, 0, 50))
        for lag in (1, 9, 10, 15):
            warm = lag + lag%2
            self.assertEqual(replay("command", lag, 0, 50)[30:],
                             replay("command", lag, 30-warm, 50)[warm:])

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

    def test_recording_clock_guard(self):
        rec = dict(physics_dt=.005, decimation=1, runtime_simulation=False, delay_mode='command')
        data = dict(time=torch.arange(4)*.005, experiment=rec,
                    dof_pos=torch.zeros(4,1), des_dof_pos=torch.zeros(4,1))
        now = dict(physics_dt=.001, decimation=5, delay_mode='torque')
        def check(**options):
            validate_recording(data, ['hip'], [0], now, allow_real_delay_override=True, **options)
        check(s800_multirate=True)
        self.assertEqual(multirate_metadata()['delay_mode'], 'torque')
        now.update(multirate_metadata("command"))
        check(s800_multirate=True)
        now['delay_mode'] = 'both'
        with self.assertRaises(ValueError):
            check(s800_multirate=True)
        now['delay_mode'] = 'torque'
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
