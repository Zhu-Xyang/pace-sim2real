"""Fixed-base EngineAI T800 Pro for grouped PACE sweeps."""

import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from pace_sim2real.utils import project_root
from .s800_pace_env_cfg import S800PaceCfg, S800PaceEnvCfg

ASSET_DIR = project_root() / "assets_robot/t800pro"


@configclass
class T800ProPaceCfg(S800PaceCfg):
    # Same 22 body joint names, sweep PD and search bounds as the S800 experiment.
    robot_name: str = "t800pro_sim"
    data_dir: str = "t800pro_sim/chirp_data.pt"


@configclass
class T800ProPaceEnvCfg(S800PaceEnvCfg):
    sim2real: T800ProPaceCfg = T800ProPaceCfg()

    def __post_init__(self):
        super().__post_init__()
        urdf = ASSET_DIR / "urdf/serial_t800pro_pace_22dof_no_hands.urdf"
        if not urdf.is_file() or not (ASSET_DIR / "motors.json").is_file():
            raise FileNotFoundError("Run python scripts/pace/prepare_t800pro.py first")
        joints = {j.get("name"): j.find("limit") for j in ET.parse(urdf).findall("joint")
                  if j.get("type") != "fixed"}
        if sorted(joints) != self.sim2real.joint_order:
            raise ValueError("T800 Pro moving joints differ from the PACE body joint order")

        robot = self.scene.robot
        robot.spawn = sim_utils.UrdfFileCfg(
            asset_path=str(urdf),
            usd_dir=str(ASSET_DIR / "usd_locked" / "no_hands"),
            fix_base=True,
            merge_fixed_joints=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.)
            ),
            rigid_props=robot.spawn.rigid_props,
            articulation_props=robot.spawn.articulation_props,
        )
        motor = robot.actuators["joints"]
        motor.effort_limit = {n: float(limit.get("effort")) for n, limit in joints.items()}
        motor.velocity_limit = {n: float(limit.get("velocity")) for n, limit in joints.items()}
        # Suspended simulation pose, independent of S800 fixture measurements.
        robot.init_state.pos = (0., 0., 1.20)
        self.scene.ground = None
        self.scene.sky_light.spawn.texture_file = None
