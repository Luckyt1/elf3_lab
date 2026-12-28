"""GL-165 PPO velocity tracking and standing on the XMZ gravel terrain."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
import torch

from legged_lab.envs.xmz.walk_cfg import XmzWalkCfg

from .stand_urdf import Gl165UrdfStandCfg, Gl165UrdfStandEnv


def command_filtered_reward(env, reward_func, reward_params, standing):
    active = env.standing if standing else ~env.standing
    return reward_func(env, **reward_params) * active


def for_command(term, *, standing):
    return RewardTermCfg(func=command_filtered_reward, weight=term.weight, params={
        "reward_func": term.func,
        "reward_params": term.params,
        "standing": standing,
    })


@configclass
class Gl165UrdfWalkCfg(Gl165UrdfStandCfg):
    def __post_init__(self):
        super().__post_init__()
        xmz = XmzWalkCfg()
        self.scene.terrain_type = xmz.scene.terrain_type
        self.scene.terrain_generator = xmz.scene.terrain_generator.copy()
        self.scene.max_init_terrain_level = xmz.scene.max_init_terrain_level
        self.commands = xmz.commands.copy()

        for name in ("stationary", "position", "heading", "support", "feet_drift", "feet_heading"):
            setattr(self.reward, name, for_command(getattr(self.reward, name), standing=True))
        tracking = xmz.reward
        self.reward.track_lin_vel_xy_exp = for_command(tracking.track_lin_vel_xy_exp, standing=False)
        self.reward.track_ang_vel_z_exp = for_command(tracking.track_ang_vel_z_exp, standing=False)


class Gl165UrdfWalkEnv(Gl165UrdfStandEnv):
    def init_buffers(self):
        self.standing = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        super().init_buffers()

    def reset(self, env_ids):
        super().reset(env_ids)
        standing_ids = env_ids[self.command_generator.is_standing_env[env_ids]]
        self.command_generator.command[standing_ids] = 0.0
        self.standing[env_ids] = (self.command_generator.command[env_ids] == 0.0).all(dim=1)

    def check_reset(self):
        standing = (self.command_generator.command == 0.0).all(dim=1)
        stopped = (standing & ~self.standing).nonzero(as_tuple=False).flatten()
        self.set_stand_anchors(stopped)
        self.standing.copy_(standing)
        return super().check_reset()

    def standing_drift_failure(self):
        return self.standing & super().standing_drift_failure()
