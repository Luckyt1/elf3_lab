"""Zero-command PPO standing on the supplied GL-165 CAD articulation."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import spawn_from_urdf
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Usd, UsdPhysics
import torch

import legged_lab.mdp as mdp
from legged_lab.assets.gl_165.gl_165 import disable_gl165_body_collisions, make_gl165_cfg
from legged_lab.assets.gl_165.model import ARM_JOINT_NAMES, ORIGINAL_JOINT_POS, POLICY_JOINT_PATTERN
from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseEnvCfg

from .rewards import yaw_from_quat
from .scene import Gl165SceneCfg
from .stand_cfg import StandRewardCfg


PROJECT = Path(__file__).resolve().parents[3]
URDF = PROJECT / "data/165robot_urdf_261123_2/165robot_urdf_261123(2)/urdf/165half.SLDASM_full.urdf"
FEET = ["lankle_x_link", "rankle_x_link"]
TORSO = "waist_y_link"
HEAD = ("head_y_joint", "head_z_joint")
STAND_HEIGHT = 0.987365


@clone
def spawn_gl165_urdf(prim_path, cfg, translation=None, orientation=None, *, arm_collisions_enabled=True):
    # Keep the shared converted USD; collision overrides belong to this scene.
    urdf_cfg = cfg if arm_collisions_enabled else cfg.replace(func=spawn_gl165_urdf)
    prim = spawn_from_urdf(prim_path, urdf_cfg, translation, orientation)
    bodies = {p.GetName(): p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = ET.parse(cfg.asset_path).getroot().findall("joint")
    pairs = [(j.find("parent").get("link"), j.find("child").get("link"))
             for j in joints if j.get("type") == "revolute"]
    # Non-adjacent meshes overlap where the CAD parts meet in the nominal pose.
    pairs += [("waist_z_link", "waist_y_link")]
    pairs += [(f"{side}{first}", f"{side}{second}") for side in ("l", "r") for first, second in (
        ("wrist_x_link", "wrist_y_link"), ("knee_y_link", "ankle_x_link"),
    )]
    for first, second in pairs:
        UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel().AddTarget(bodies[second].GetPath())
    if not arm_collisions_enabled:
        arm_links = [j.find("child").get("link") for j in joints if j.get("name") in ARM_JOINT_NAMES]
        if len(arm_links) != len(ARM_JOINT_NAMES):
            raise ValueError("GL-165 URDF is missing arm joints")
        disable_gl165_body_collisions(bodies, arm_links)
    return prim


def spawn_gl165_urdf_no_arm_collisions(prim_path, cfg, translation=None, orientation=None):
    return spawn_gl165_urdf(prim_path, cfg, translation, orientation, arm_collisions_enabled=False)


def make_gl165_urdf_cfg():
    robot = make_gl165_cfg()
    robot.spawn = robot.spawn.replace(
        asset_path=str(URDF),
        func=spawn_gl165_urdf,
        usd_dir=str(PROJECT / "logs/gl165_urdf_asset_cache"),
        usd_file_name="gl165_urdf.usd",
    )
    robot.init_state.pos = (0.0, 0.0, STAND_HEIGHT + 0.003)
    robot.init_state.joint_pos = {**ORIGINAL_JOINT_POS, **dict.fromkeys(HEAD, 0.0)}
    # Balance the CAD feet's contact geometry while keeping the sole pitch.
    for side in ("l", "r"):
        robot.init_state.joint_pos[f"{side}hip_y_joint"] -= 0.05
        robot.init_state.joint_pos[f"{side}ankle_y_joint"] += 0.05
    robot.actuators["head"] = ImplicitActuatorCfg(
        joint_names_expr=list(HEAD), stiffness=16.747, damping=1.066,
    )
    joints = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")
              if j.get("type") == "revolute"}
    if joints.keys() != robot.init_state.joint_pos.keys():
        raise ValueError("GL-165 URDF joints differ from the configured standing pose")
    for actuator in robot.actuators.values():
        actuator.effort_limit_sim = {n: float(joints[n].get("effort")) for n in actuator.joint_names_expr}
        actuator.velocity_limit_sim = {n: float(joints[n].get("velocity")) for n in actuator.joint_names_expr}
    return robot


def reset_standing_joints(env, env_ids, position_range, velocity_range):
    mdp.reset_joints_by_offset(env, env_ids, position_range, velocity_range)
    robot, fixed = env.robot, env.fixed_joint_ids
    position = robot.data.default_joint_pos[env_ids[:, None], fixed]
    velocity = robot.data.default_joint_vel[env_ids[:, None], fixed]
    robot.write_joint_state_to_sim(position, velocity, joint_ids=fixed, env_ids=env_ids)
    robot.set_joint_position_target(position, joint_ids=fixed, env_ids=env_ids)


@configclass
class Gl165UrdfStandCfg(BaseEnvCfg):
    reward = StandRewardCfg()
    policy_joint_names: tuple[str, ...] = ()

    def __post_init__(self):
        self.scene.robot = make_gl165_urdf_cfg()
        self.scene.terrain_type = "plane"
        self.robot.feet_body_names = FEET
        self.robot.terminate_contacts_body_names = [
            "base_link", "waist_y_link", "head_.*_link", "[lr]hip_.*_link", "[lr]knee_y_link",
            "[lr]shouder_.*_link", "(r)?elbow_y_link", "[lr]wrist_.*_link",
        ]
        self.commands.rel_standing_envs = 1.0
        self.commands.rel_heading_envs = 0.0
        self.commands.heading_command = False
        self.commands.debug_vis = False
        for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z", "heading"):
            setattr(self.commands.ranges, name, (0.0, 0.0))
        self.normalization.obs_scales.joint_vel = 0.1
        self.noise.noise_scales.ang_vel = 0.1
        self.noise.noise_scales.joint_vel = 0.5
        self.reward.height.params["target_height"] = STAND_HEIGHT
        self.reward.feet_slide.params["asset_cfg"].body_names = FEET
        self.reward.feet_slide.params["sensor_cfg"].body_names = FEET
        # These two terms use the XML-derived sole spheres.
        self.reward.feet_clearance = self.reward.feet_lift = None
        self.reward.action_rate.weight = -0.02
        self.reward.action_smooth = None

        events = self.domain_rand.events
        events.add_base_mass = None
        events.push_robot = None
        events.physics_material.params["static_friction_range"] = (0.7, 1.0)
        events.physics_material.params["dynamic_friction_range"] = (0.6, 0.9)
        events.reset_base.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)}
        events.reset_base.params["velocity_range"] = {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "yaw": (-0.05, 0.05)}
        events.reset_robot_joints.func = reset_standing_joints
        events.reset_robot_joints.params = {
            "position_range": (-0.015, 0.015),
            "velocity_range": (-0.05, 0.05),
        }


class Gl165UrdfStandEnv(BaseEnv):
    scene_cfg_type = Gl165SceneCfg
    recovering = None

    def init_buffers(self):
        self.policy_joint_ids, names = self.robot.find_joints(POLICY_JOINT_PATTERN)
        self.fixed_joint_ids = sorted(set(range(self.robot.num_joints)) - set(self.policy_joint_ids))
        if self.robot.is_fixed_base or len(names) != 15 or len(self.fixed_joint_ids) != 16:
            raise ValueError("GL-165 standing requires a floating base and 15 controlled joints of 31")
        self.cfg.policy_joint_names = tuple(names)
        self.torso_body_id = self.robot.find_bodies(TORSO)[0][0]
        self.feet_body_ids = self.robot.find_bodies(FEET, preserve_order=True)[0]
        self.waist_joint_ids = self.robot.find_joints("waist_.*")[0]
        self.effort_limits = self.robot.data.joint_effort_limits.clamp(min=1.0)
        self.foot_recovery_until = torch.zeros(self.num_envs, device=self.device)
        self.stand_anchor_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.stand_anchor_yaw = torch.zeros(self.num_envs, device=self.device)
        self.feet_anchor_xy = torch.zeros(self.num_envs, 2, 2, device=self.device)
        super().init_buffers()

    def reset(self, env_ids):
        super().reset(env_ids)
        self.set_stand_anchors(env_ids)

    def set_stand_anchors(self, env_ids):
        if len(env_ids):
            data = self.robot.data
            self.stand_anchor_xy[env_ids] = data.root_pos_w[env_ids, :2]
            self.stand_anchor_yaw[env_ids] = yaw_from_quat(data.root_quat_w[env_ids])
            self.feet_anchor_xy[env_ids] = data.body_pos_w[env_ids][:, self.feet_body_ids, :2]

    def process_actions(self, actions):
        target = self.robot.data.default_joint_pos.clone()
        target[:, self.policy_joint_ids] += actions * self.action_scale
        limits = self.robot.data.soft_joint_pos_limits
        return target.clamp(limits[..., 0], limits[..., 1])

    def standing_drift_failure(self):
        return (self.robot.data.root_pos_w[:, :2] - self.stand_anchor_xy).norm(dim=-1) > 0.60

    def check_reset(self):
        data = self.robot.data
        contacts = self.contact_sensor.data.net_forces_w_history[:, :, self.termination_contact_cfg.body_ids]
        failed = (
            (contacts.norm(dim=-1).amax(dim=1) > 1.0).any(dim=-1)
            | (data.root_pos_w[:, 2] - self.scene.env_origins[:, 2] < 0.75)
            | (data.projected_gravity_b[:, 2] > -math.cos(0.65))
            | self.standing_drift_failure()
        )
        timeout = self.episode_length_buf >= self.max_episode_length
        return failed | timeout, timeout & ~failed
