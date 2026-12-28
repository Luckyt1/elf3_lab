"""XMZ walking rewards and PPO configuration applied to the ELF3 ModelHand."""

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from legged_lab.assets.elf3_modelhand import HEAD_JOINTS, make_elf3_modelhand_cfg
from legged_lab.envs.xmz.motion import DATA
from legged_lab.envs.xmz.walk_cfg import XmzWalkAgentCfg, XmzWalkCfg
from legged_lab.envs.xmz.walk_env import XmzEnv
from legged_lab.mdp.rewards_elf3 import FeetSupportRoll, StandKneeAnkleVelocity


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
        # Whole-robot X/Z offsets from the measured ELF3 arm poses, in metres.
        torso_com = self.domain_rand.events.torso_link_com.params
        torso_com["elbow_shift_xz"] = (-0.00349, -0.00531)  # Straight arms down.
        torso_com["reach_shift_xz"] = (0.05090, 0.04690)  # Front horizontal.
        torso_com["arm_raise_shifts_xz"] = ((0.04430, 0.07369), (0.02519, 0.09360))
        torso_com["arm_rear_shifts_xz"] = ((-0.05570, 0.04908), (-0.04086, 0.01108))


@configclass
class Elf3ModelHandWalkAgentCfg(XmzWalkAgentCfg):
    experiment_name = "walk_elf3_modelhand"

    def __post_init__(self):
        locomotion_dir = DATA / "elf3_amp_v4" / "tienkung" / "WalkandRun"
        self.amp_motion_files = sorted(str(path) for path in locomotion_dir.glob("*.txt"))
