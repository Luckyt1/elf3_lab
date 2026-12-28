"""Articulation for the supplied 31-joint ELF3 with head and hands."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim.converters import UrdfConverterCfg

from legged_lab.assets.elf3_lite import ELF3LITE_CFG
from legged_lab.assets.elf4_xmz import XmzUrdfCfg, spawn_xmz

PROJECT = Path(__file__).resolve().parents[3]
URDF = Path(__file__).resolve().parent / "urdf" / "elf3_dof31_head1_modelhand.urdf"
HEAD_JOINTS = ("head_y_joint", "head_z_joint")
HAND_COLLISION_BODIES = ("l_wrist_z_link", "r_wrist_z_link")

# Match the joint armatures in the controller's elf3_hand.xml.
ARMATURE_BY_JOINT = {
    "waist_y_joint": 0.0274702,
    "waist_x_joint": 0.0412054,
    "waist_z_joint": 0.044688,
    "l_hip_y_joint": 0.044688,
    "l_hip_x_joint": 0.044688,
    "l_hip_z_joint": 0.0137351,
    "l_knee_y_joint": 0.044688,
    "l_ankle_y_joint": 0.00848397,
    "l_ankle_x_joint": 0.00551458,
    "r_hip_y_joint": 0.044688,
    "r_hip_x_joint": 0.044688,
    "r_hip_z_joint": 0.0137351,
    "r_knee_y_joint": 0.044688,
    "r_ankle_y_joint": 0.00848397,
    "r_ankle_x_joint": 0.00551458,
    "l_shoulder_y_joint": 0.0137351,
    "l_shoulder_x_joint": 0.0137351,
    "l_shoulder_z_joint": 0.00424198,
    "l_elbow_y_joint": 0.0137351,
    "l_wrist_x_joint": 0.00424198,
    "l_wrist_y_joint": 0.00424198,
    "l_wrist_z_joint": 0.00424198,
    "r_shoulder_y_joint": 0.0137351,
    "r_shoulder_x_joint": 0.0137351,
    "r_shoulder_z_joint": 0.00424198,
    "r_elbow_y_joint": 0.0137351,
    "r_wrist_x_joint": 0.00424198,
    "r_wrist_y_joint": 0.00424198,
    "r_wrist_z_joint": 0.00424198,
    "head_z_joint": 0.00424198,
    "head_y_joint": 0.00424198,
}


def spawn_elf3_modelhand_no_hand_collisions(prim_path, cfg, translation=None, orientation=None):
    return spawn_xmz(
        prim_path, cfg.replace(func=spawn_xmz), translation, orientation,
        disabled_collision_bodies=HAND_COLLISION_BODIES,
    )


def make_elf3_modelhand_cfg(*, hand_collisions_enabled=True):
    robot = ELF3LITE_CFG.copy()
    robot.spawn = XmzUrdfCfg(
        func=spawn_xmz if hand_collisions_enabled else spawn_elf3_modelhand_no_hand_collisions,
        mounting_pairs=[("torso_link", "head_z_link")],
        asset_path=str(URDF),
        usd_dir=str(PROJECT / "logs" / "elf3_modelhand_asset_cache"),
        usd_file_name="elf3_modelhand.usd",
        root_link_name="torso_link",
        fix_base=False,
        merge_fixed_joints=True,
        self_collision=True,
        activate_contact_sensors=True,
        collider_type="convex_hull",
        rigid_props=robot.spawn.rigid_props,
        articulation_props=robot.spawn.articulation_props,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    robot.soft_joint_pos_limit_factor = 0.95
    robot.init_state.joint_pos.update(dict.fromkeys(HEAD_JOINTS, 0.0))
    robot.actuators["head"] = ImplicitActuatorCfg(
        joint_names_expr=list(HEAD_JOINTS), stiffness=16.747, damping=1.066,
    )

    limits = {joint.get("name"): joint.find("limit") for joint in ET.parse(URDF).getroot().findall("joint")
              if joint.get("type") == "revolute"}
    if set(limits) != set(robot.init_state.joint_pos):
        raise ValueError("ELF3 URDF joints differ from the default pose")
    if limits.keys() != ARMATURE_BY_JOINT.keys():
        raise ValueError("ELF3 URDF joints differ from the armature configuration")
    for actuator in robot.actuators.values():
        joints = [name for name in limits if any(re.fullmatch(expr, name) for expr in actuator.joint_names_expr)]
        actuator.effort_limit_sim = {name: float(limits[name].get("effort")) for name in joints}
        actuator.velocity_limit_sim = {name: float(limits[name].get("velocity")) for name in joints}
        actuator.armature = {name: ARMATURE_BY_JOINT[name] for name in joints}
    return robot
