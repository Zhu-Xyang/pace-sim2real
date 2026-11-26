import unittest
from types import SimpleNamespace
from hip_hold_gains import apply_hip_hold_gains

class HipHoldTests(unittest.TestCase):
    def test_override_and_preserve(self):
        names = [f'J{i:02d}_{kind}_{side}' for i,(kind,side) in enumerate(
            [(k,s) for s in ('L','R') for k in ('HIP_PITCH','HIP_ROLL','HIP_YAW','KNEE_PITCH')])]
        a=SimpleNamespace(joint_names_expr=['.*'], stiffness={'.*':10.}, damping={'.*':2.})
        apply_hip_hold_gains(a,names,'knee_pitch',[240,200,113],None)
        self.assertEqual(a.damping,{'.*':2.})
        for n in names:
            self.assertEqual(a.stiffness[n],dict(HIP_PITCH=240,HIP_ROLL=200,HIP_YAW=113,KNEE_PITCH=10)[n[4:-2]])
        old=a.stiffness.copy()
        for mode,kp in [('hip_pitch',[1,2,3]),('knee_pitch',[1,float('nan'),3]),('knee_pitch',[-1,2,3])]:
            with self.assertRaises(ValueError): apply_hip_hold_gains(a,names,mode,kp)
            self.assertEqual(a.stiffness,old)
    def test_defaults(self):
        a=SimpleNamespace(stiffness=10,damping=2)
        apply_hip_hold_gains(a,[],'hips')
        self.assertEqual(a.stiffness,10)

    def test_separate_wrist_actuator(self):
        names = [f'J{i:02d}_{kind}_{side}' for i,(kind,side) in enumerate(
            [(k,s) for s in ('L','R') for k in ('HIP_PITCH','HIP_ROLL','HIP_YAW','KNEE_PITCH')])]
        wrists = ['J18_WRIST_PITCH_L','J19_WRIST_ROLL_L','J32_WRIST_PITCH_R','J33_WRIST_ROLL_R']
        a=SimpleNamespace(joint_names_expr=names, stiffness={n:240. for n in names}, damping={n:5.8 for n in names})
        w=SimpleNamespace(joint_names_expr=wrists, stiffness=12.5, damping=.13)
        apply_hip_hold_gains(a, names+wrists, 'knee_pitch', [300,250,140], [8,6,4])
        self.assertEqual(set(a.stiffness),set(names))
        self.assertEqual(set(a.damping),set(names))
        for n in names:
            kind=n[4:-2]
            self.assertEqual(a.stiffness[n],dict(HIP_PITCH=300,HIP_ROLL=250,HIP_YAW=140,KNEE_PITCH=240)[kind])
            self.assertEqual(a.damping[n],dict(HIP_PITCH=8,HIP_ROLL=6,HIP_YAW=4,KNEE_PITCH=5.8)[kind])
        self.assertEqual((w.stiffness,w.damping),(12.5,.13))
