"""Train the original GL-165 articulation with XMZ walking terms and PPO."""

from math import radians
import xml.etree.ElementTree as ET

from isaaclab.envs.mdp import randomize_rigid_body_com
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
import torch

from legged_lab.envs.base.base_env_config import BaseAgentCfg
from legged_lab.envs.elf3.walk_cfg import GaitCfg
from legged_lab.envs.xmz.motion import ARM
from legged_lab.envs.xmz.walk_cfg import XmzWalkCfg
from legged_lab.envs.xmz.walk_env import reset_joints_with_fixed_arms

from .rewards import yaw_from_quat
from .stand_urdf import (
    FEET, TORSO, URDF, Gl165UrdfStandCfg, Gl165UrdfStandEnv, spawn_gl165_urdf_no_arm_collisions,
)


# CAD forward kinematics at the configured nominal pose, metres.
ANKLE_WIDTH = 0.1488935255
TERMINATION_CONTACTS = [
    "[lr]hip_z_link", "[lr]shouder_[yz]_link", "[lr]wrist_[zy]_link", "waist_z_link", TORSO,
]


def reset_joints_with_sampled_arm_pose(env, env_ids, position_range, velocity_range):
    poses = env.arm_reset_poses
    progress = poses.new_empty(len(env_ids)).uniform_(0.0, len(poses) - 1)
    segment = progress.long().clamp_max(len(poses) - 2)
    pose = torch.lerp(poses[segment], poses[segment + 1], (progress - segment).unsqueeze(1))
    # Share the per-episode reference across the reset, PD targets, and posture rewards.
    env.robot.data.default_joint_pos[env_ids[:, None], env.arm_pose_joint_ids] = pose
    reset_joints_with_fixed_arms(env, env_ids, position_range, velocity_range)


def feet_x_distance(env, deadband):
    data = env.robot.data
    left, right = env.feet_body_ids
    dx, dy = (data.body_link_pos_w[:, left, :2] - data.body_link_pos_w[:, right, :2]).unbind(dim=1)
    yaw = yaw_from_quat(data.root_link_quat_w)
    return ((dx * yaw.cos() + dy * yaw.sin()).abs() - deadband).clamp_min(0.0)


@configclass
class Gl165XmzCfg(Gl165UrdfStandCfg):
    gait = GaitCfg()

    def __post_init__(self):
        super().__post_init__()
        xmz = XmzWalkCfg()
        self.scene.terrain_type = xmz.scene.terrain_type
        self.scene.terrain_generator = xmz.scene.terrain_generator.copy()
        self.scene.max_init_terrain_level = xmz.scene.max_init_terrain_level
        self.commands = xmz.commands.copy()
        self.normalization = xmz.normalization.copy()
        self.noise = xmz.noise.copy()
        self.gait = xmz.gait.copy()
        self.sim = xmz.sim.copy()

        self.robot.terminate_contacts_body_names = TERMINATION_CONTACTS
        self.reward = xmz.reward.copy()
        reward = self.reward
        reward.undesired_contacts.params["sensor_cfg"].body_names = TERMINATION_CONTACTS + [
            "[lr]knee_y_link", "[lr]hip_y_link", "(r)?elbow_y_link",
        ]
        for term in (reward.body_orientation_l2, reward.body_orientation_euler):
            term.params["asset_cfg"].body_names = [TORSO]
        for term in (reward.feet_slide, reward.feet_force, reward.feet_stumble, reward.fly):
            term.params["sensor_cfg"].body_names = FEET
        reward.feet_slide.params["asset_cfg"].body_names = FEET
        reward.feet_too_near.params["asset_cfg"].body_names = FEET
        reward.feet_too_near.params["threshold"] *= ANKLE_WIDTH / reward.feet_y_distance.params["target_distance"]
        reward.feet_y_distance.params["target_distance"] = ANKLE_WIDTH
        reward.joint_deviation_arms.params["asset_cfg"].joint_names = ["[lr]shouder_[xz]_joint", "[lr]wrist_.*"]
        reward.joint_deviation_legs.params["asset_cfg"].joint_names = [
            "waist_.*", "[lr]shouder_y_joint", "[lr]elbow_y_joint", "[lr]hip_y_joint",
            "[lr]knee_y_joint", "[lr]ankle_[xy]_joint",
        ]

        self.domain_rand = xmz.domain_rand.copy()
        events = self.domain_rand.events
        for term in (events.add_base_mass, events.torso_link_com):
            term.params["asset_cfg"].body_names = [TORSO]
        # Whole-robot shifts measured with GL-165's nominal and extended arm poses.
        events.torso_link_com.params["elbow_shift_xz"] = (-0.00310, -0.00074)
        events.torso_link_com.params["reach_shift_xz"] = (0.02456, 0.02700)
        children = {joint.get("name"): joint.find("child").get("link")
                    for joint in ET.parse(URDF).getroot().findall("joint")}
        for side in ("l", "r"):
            for part in ARM:
                old_name = f"{side}_{part}_link_com"
                link = children[f"{side}{part.replace('shoulder', 'shouder')}_joint"]
                event = getattr(events, old_name)
                event.params["asset_cfg"].body_names = [link]
                setattr(events, f"{link}_com", event)
                delattr(events, old_name)


@configclass
class Gl165XmzStandCfg(Gl165XmzCfg):
    arm_collisions_enabled: bool = False

    # (shoulder pitch, elbow pitch) for both arms, in degrees. None uses the nominal joint angles.
    arm_reset_poses_deg: tuple[tuple[float, float] | None, ...] = (
        (90.0, 90.0),   # Rear horizontal.
        (45.0, 90.0),   # Rear and down.
        (0.0, 90.0),    # Straight down.
        None,           # Nominal.
        (-90.0, 90.0),  # Front horizontal.
        (-120.0, 90.0), # Front up about 30 degrees.
        (-150.0, 90.0), # Front up about 60 degrees.
        (-158.0, 90.0), # Front up about 67 degrees.
    )

    def __post_init__(self):
        super().__post_init__()
        if not self.arm_collisions_enabled:
            self.scene.robot.spawn.func = spawn_gl165_urdf_no_arm_collisions
        # MuJoCo IK: 19.05 cm between ankles with the original foot height and orientation.
        self.scene.robot.init_state.joint_pos.update({
            "lhip_y_joint": -0.36981233739652924,
            "lhip_x_joint": 0.020299499366115237,
            "lhip_z_joint": -0.06695830439537093,
            "lknee_y_joint": 0.5997262181452439,
            "lankle_y_joint": -0.2505312099678102,
            "lankle_x_joint": -0.03010106214369179,
            "rhip_y_joint": -0.36981233739652924,
            "rhip_x_joint": -0.020299499366115237,
            "rhip_z_joint": 0.06695830439537093,
            "rknee_y_joint": 0.5997262181452439,
            "rankle_y_joint": -0.2505312099678102,
            "rankle_x_joint": 0.03010106214369179,
        })
        self.reward.feet_y_distance.params["target_distance"] = 0.1905
        self.reward.feet_x_distance = RewardTermCfg(func=feet_x_distance, weight=-4.0, params={"deadband": 0.02})
        self.commands.rel_standing_envs = 1.0
        ranges = self.commands.ranges
        ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
        events = self.domain_rand.events
        events.reset_robot_joints.func = reset_joints_with_sampled_arm_pose
        # The physical arm poses already produce the measured fore/aft and vertical CoM shifts.
        torso_com = events.torso_link_com
        torso_com.func = randomize_rigid_body_com
        torso_com.params = {
            "asset_cfg": torso_com.params["asset_cfg"],
            "com_range": {"y": torso_com.params["lateral_range"]},
        }


@configclass
class Gl165XmzAgentCfg(BaseAgentCfg):
    runner_class_name = "OnPolicyRunner"
    experiment_name = "walk_gl165_xmz_ppo"
    logger = "tensorboard"


class Gl165XmzEnv(Gl165UrdfStandEnv):
    def init_buffers(self):
        super().init_buffers()
        self.action = torch.zeros_like(self.robot.data.default_joint_pos)
        if isinstance(self.cfg, Gl165XmzStandCfg):
            names = [f"{side}{part}_joint" for side in ("l", "r") for part in ("shouder_y", "elbow_y")]
            self.arm_pose_joint_ids = self.robot.find_joints(names, preserve_order=True)[0]
            nominal = tuple(self.cfg.scene.robot.init_state.joint_pos[name] for name in names)
            self.arm_reset_poses = self.action.new_tensor([
                nominal if pose is None else tuple(radians(angle) for angle in pose) * 2
                for pose in self.cfg.arm_reset_poses_deg
            ])
        self.ankle_joint_ids = self.robot.find_joints("[lr]ankle_[xy]_joint")[0]
        self.left_leg_ids, self.right_leg_ids = (
            self.robot.find_joints(
                [f"{side}{part}_joint" for part in ("hip_y", "hip_x", "hip_z", "knee_y", "ankle_y", "ankle_x")],
                preserve_order=True,
            )[0] for side in ("l", "r")
        )
        self.feet_sensor_ids = self.contact_sensor.find_bodies(FEET, preserve_order=True)[0]
        shape = (self.num_envs, len(FEET))
        self.gait_phase = torch.zeros(shape, device=self.device)
        self.avg_feet_force_per_step = torch.zeros_like(self.gait_phase)
        self.avg_feet_speed_per_step = torch.zeros_like(self.gait_phase)
        gait = self.cfg.gait
        self.phase_ratio = self.gait_phase.new_tensor((gait.gait_air_ratio_l, gait.gait_air_ratio_r)).expand_as(
            self.gait_phase
        )
        self.phase_offset = self.gait_phase.new_tensor((gait.gait_phase_offset_l, gait.gait_phase_offset_r))

    def reset(self, env_ids):
        super().reset(env_ids)
        standing = env_ids[self.command_generator.is_standing_env[env_ids]]
        self.command_generator.command[standing] = 0.0
        self.avg_feet_force_per_step[env_ids] = 0.0
        self.avg_feet_speed_per_step[env_ids] = 0.0

    def process_actions(self, actions):
        self.action[:, self.policy_joint_ids] = actions
        return super().process_actions(actions)

    def step(self, actions):
        self.avg_feet_force_per_step.zero_()
        self.avg_feet_speed_per_step.zero_()
        return super().step(actions)

    def after_physics_step(self):
        forces = self.contact_sensor.data.net_forces_w[:, self.feet_sensor_ids]
        velocities = self.robot.data.body_lin_vel_w[:, self.feet_body_ids]
        self.avg_feet_force_per_step.add_(forces.norm(dim=-1))
        self.avg_feet_speed_per_step.add_(velocities.norm(dim=-1))

    def check_reset(self):
        phase = self.episode_length_buf[:, None] * self.step_dt / self.cfg.gait.gait_cycle
        self.gait_phase.copy_((phase + self.phase_offset) % 1.0)
        self.avg_feet_force_per_step.div_(self.cfg.sim.decimation)
        self.avg_feet_speed_per_step.div_(self.cfg.sim.decimation)
        contacts = self.contact_sensor.data.net_forces_w_history[:, :, self.termination_contact_cfg.body_ids]
        failed = (contacts.norm(dim=-1).amax(dim=1) > 500.0).any(dim=-1)
        timeout = self.episode_length_buf >= self.max_episode_length
        return failed | timeout, timeout & ~failed
