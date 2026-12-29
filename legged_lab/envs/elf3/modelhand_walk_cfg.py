"""XMZ walking rewards and PPO configuration applied to the ELF3 ModelHand."""

import torch
from isaaclab.envs.mdp import randomize_actuator_gains, randomize_rigid_body_mass
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from legged_lab.assets.elf3_modelhand import HEAD_JOINTS, make_elf3_modelhand_cfg
from legged_lab.envs.xmz.motion import DATA
from legged_lab.envs.xmz.walk_cfg import XmzWalkAgentCfg, XmzWalkCfg
from legged_lab.envs.xmz.walk_env import XmzEnv
from legged_lab.mdp.rewards_elf3 import FeetSupportRoll, StandKneeAnkleVelocity

WRIST_PAYLOAD_BODIES = ("l_wrist_z_link", "r_wrist_z_link")
LINK_MASS_BODIES = (
    "waist_y_link",
    "waist_x_link",
    "waist_z_link",
    "l_hip_y_link",
    "l_hip_x_link",
    "l_hip_z_link",
    "l_knee_y_link",
    "l_ankle_y_link",
    "l_ankle_x_link",
    "r_hip_y_link",
    "r_hip_x_link",
    "r_hip_z_link",
    "r_knee_y_link",
    "r_ankle_y_link",
    "r_ankle_x_link",
    "l_shoulder_y_link",
    "l_shoulder_x_link",
    "l_shoulder_z_link",
    "l_elbow_y_link",
    "l_wrist_x_link",
    "l_wrist_y_link",
    "r_shoulder_y_link",
    "r_shoulder_x_link",
    "r_shoulder_z_link",
    "r_elbow_y_link",
    "r_wrist_x_link",
    "r_wrist_y_link",
    "head_z_link",
    "head_y_link",
)


def randomize_wrist_payload(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg,
    mass_distribution_params: tuple[float, float],
    empty_fraction: float = 0.2,
    recompute_inertia: bool = True,
):
    """Add independent per-wrist payloads while keeping a fraction of envs unloaded."""
    ids = torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    if ids.numel() == 0:
        return
    if not 0.0 <= empty_fraction <= 1.0:
        raise ValueError("empty_fraction must be within [0, 1]")
    perm = ids[torch.randperm(len(ids))]
    empty_count = int(len(perm) * empty_fraction)
    empty_ids = perm[:empty_count]
    loaded_ids = perm[empty_count:]
    if empty_ids.numel():
        randomize_rigid_body_mass(
            env,
            empty_ids,
            asset_cfg,
            mass_distribution_params=(0.0, 0.0),
            operation="add",
            distribution="uniform",
            recompute_inertia=recompute_inertia,
        )
    if loaded_ids.numel():
        randomize_rigid_body_mass(
            env,
            loaded_ids,
            asset_cfg,
            mass_distribution_params=mass_distribution_params,
            operation="add",
            distribution="uniform",
            recompute_inertia=recompute_inertia,
        )


class Elf3ModelHandVelocityCommand(UniformVelocityCommand):
    """Mix pure low-speed commands into the usual locomotion distribution."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        settings = self._env.cfg
        forward_share = settings.low_speed_forward_fraction
        lateral_share = settings.pure_lateral_fraction
        if forward_share == lateral_share == 0.0:
            return
        moving_share = 1.0 - self.cfg.rel_standing_envs
        if min(forward_share, lateral_share) < 0.0 or forward_share + lateral_share > moving_share:
            raise ValueError("Specialized ELF3 command fractions must fit within moving commands")

        velocity = self.vel_command_b[env_ids]
        # The configured fractions are relative to all draws; standing keeps its own share.
        draw = torch.rand_like(velocity[:, 0]) * moving_share
        moving = ~self.is_standing_env[env_ids]
        forward = moving & (draw < forward_share)
        lateral = moving & (draw >= forward_share) & (draw < forward_share + lateral_share)
        forward_speed = torch.empty_like(draw).uniform_(*settings.low_speed_forward_range)
        lateral_speed = torch.empty_like(draw).uniform_(*settings.pure_lateral_speed_range)
        lateral_speed = torch.where(draw < forward_share + lateral_share / 2, -lateral_speed, lateral_speed)
        velocity[:, 0] = torch.where(forward, forward_speed, torch.where(lateral, 0.0, velocity[:, 0]))
        velocity[:, 1] = torch.where(lateral, lateral_speed, torch.where(forward, 0.0, velocity[:, 1]))
        velocity[:, 2] = torch.where(forward | lateral, 0.0, velocity[:, 2])
        self.vel_command_b[env_ids] = velocity
        self.is_heading_env[env_ids] &= ~(forward | lateral)


class Elf3ModelHandEnv(XmzEnv):
    extra_fixed_joint_names = HEAD_JOINTS
    velocity_command_type = Elf3ModelHandVelocityCommand


@configclass
class Elf3ModelHandWalkCfg(XmzWalkCfg):
    hand_collisions_enabled: bool = False
    low_speed_forward_fraction: float = 0.125
    pure_lateral_fraction: float = 0.125
    low_speed_forward_range: tuple[float, float] = (0.15, 0.35)
    pure_lateral_speed_range: tuple[float, float] = (0.15, 0.30)
    link_mass_scale_range: tuple[float, float] = (0.85, 1.15)
    wrist_payload_kg_range: tuple[float, float] = (0.0, 2.0)
    wrist_payload_empty_fraction: float = 0.2
    pd_stiffness_scale_range: tuple[float, float] = (0.85, 1.15)
    pd_damping_scale_range: tuple[float, float] = (0.85, 1.15)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = make_elf3_modelhand_cfg(hand_collisions_enabled=self.hand_collisions_enabled)
        self.robot.action_scale.update(dict.fromkeys(HEAD_JOINTS, 0.0))
        self.reward.track_lin_vel_xy_exp.params.update(
            low_speed_range=self.low_speed_forward_range, low_speed_std=0.25
        )
        feet = self.robot.feet_body_names
        self.reward.feet_support_roll = RewardTermCfg(
            func=FeetSupportRoll,
            weight=-0.5,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=feet, preserve_order=True),
                "min_load_fraction": 0.15,
                "min_support_time_s": 0.05,
                "tolerance_deg": 3.0,
                "scale_deg": 3.0,
            },
        )
        self.reward.stand_knee_ankle_velocity = RewardTermCfg(
            func=StandKneeAnkleVelocity,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["[lr]_knee_y_joint", "[lr]_ankle_y_joint"]),
                "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=feet, preserve_order=True),
                "min_load_fraction": 0.15,
                "min_support_time_s": 0.05,
                "linear_command_threshold": 0.05,
                "yaw_command_threshold": 0.05,
                "velocity_deadband": 0.05,
                "velocity_scale": 0.25,
            },
        )
        events = self.domain_rand.events
        events.link_mass = EventTermCfg(
            func=randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=list(LINK_MASS_BODIES)),
                "mass_distribution_params": self.link_mass_scale_range,
                "operation": "scale",
                "recompute_inertia": True,
            },
        )
        events.wrist_payload = EventTermCfg(
            func=randomize_wrist_payload,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=list(WRIST_PAYLOAD_BODIES)),
                "mass_distribution_params": self.wrist_payload_kg_range,
                "empty_fraction": self.wrist_payload_empty_fraction,
                "recompute_inertia": True,
            },
        )
        events.actuator_gains = EventTermCfg(
            func=randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": self.pd_stiffness_scale_range,
                "damping_distribution_params": self.pd_damping_scale_range,
                "operation": "scale",
            },
        )
        # Re-register torso_link_com after mass/payload randomization so whole-robot mass ratio is exact.
        torso_com_event = events.torso_link_com
        torso_com = torso_com_event.params
        torso_com["elbow_shift_xz"] = (-0.00349, -0.00531)  # Straight arms down.
        torso_com["reach_shift_xz"] = (0.05090, 0.04690)  # Front horizontal.
        torso_com["arm_raise_shifts_xz"] = ((0.04430, 0.07369), (0.02519, 0.09360))
        torso_com["arm_rear_shifts_xz"] = ((-0.05570, 0.04908), (-0.04086, 0.01108))
        delattr(events, "torso_link_com")
        events.torso_link_com = torso_com_event


@configclass
class Elf3ModelHandWalkAgentCfg(XmzWalkAgentCfg):
    experiment_name = "walk_elf3_modelhand"

    def __post_init__(self):
        locomotion_dir = DATA / "elf3_amp_v4" / "tienkung" / "WalkandRun"
        self.amp_motion_files = sorted(str(path) for path in locomotion_dir.glob("*.txt"))
