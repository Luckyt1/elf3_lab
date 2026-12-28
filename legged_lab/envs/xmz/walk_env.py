"""XMZ action limits and AMP observations for the shared TienKung walker."""

import torch
from isaaclab.envs.mdp import reset_joints_by_scale
from isaaclab.utils.math import quat_apply_inverse

from legged_lab.envs.elf3.elf3_env import Elf3Env

from .motion import ARM, DISPLAY_JOINTS, END_EFFECTORS, side_joints


def randomize_torso_com_for_arm_reach(
    env, env_ids, asset_cfg, elbow_shift_xz, reach_shift_xz, lateral_range,
    arm_raise_shifts_xz=(), arm_rear_shifts_xz=(),
):
    """Reproduce the measured robot CoM shift with fixed arm targets."""
    view = env.scene[asset_cfg.name].root_physx_view
    coms = view.get_coms().clone()
    if env_ids is None:
        env_ids = torch.arange(coms.shape[0], device=coms.device)
    else:
        env_ids = env_ids.to(device=coms.device)
    torso_id, = asset_cfg.body_ids
    masses = view.get_masses()[env_ids]

    if arm_raise_shifts_xz or arm_rear_shifts_xz:
        # Keep X and Z coupled along the measured poses, from rear reach through front raise.
        poses = coms.new_tensor((
            *arm_rear_shifts_xz, elbow_shift_xz, (0.0, 0.0), reach_shift_xz, *arm_raise_shifts_xz,
        ))
        progress = coms.new_empty(len(env_ids)).uniform_(0.0, len(poses) - 1)
        segment = progress.long().clamp_max(len(poses) - 2)
        shift_xz = torch.lerp(poses[segment], poses[segment + 1], (progress - segment).unsqueeze(1))
    else:
        blend = coms.new_empty((len(env_ids), 1)).uniform_(-1.0, 1.0)
        shift_xz = (
            blend.clamp_min(0.0) * coms.new_tensor(reach_shift_xz)
            + (-blend).clamp_min(0.0) * coms.new_tensor(elbow_shift_xz)
        )
    torso_xz = shift_xz * (masses.sum(dim=1) / masses[:, torso_id]).unsqueeze(1)
    coms[env_ids, torso_id, 0] += torso_xz[:, 0]
    coms[env_ids, torso_id, 1] += coms.new_empty(len(env_ids)).uniform_(*lateral_range)
    coms[env_ids, torso_id, 2] += torso_xz[:, 1]
    view.set_coms(coms, env_ids)


def reset_joints_with_fixed_arms(env, env_ids, position_range, velocity_range):
    reset_joints_by_scale(env, env_ids, position_range, velocity_range)
    robot = env.robot
    fixed_ids = env.fixed_joint_ids
    positions = robot.data.default_joint_pos[env_ids[:, None], fixed_ids]
    velocities = robot.data.default_joint_vel[env_ids[:, None], fixed_ids]
    robot.write_joint_state_to_sim(positions, velocities, joint_ids=fixed_ids, env_ids=env_ids)
    robot.set_joint_position_target(positions, joint_ids=fixed_ids, env_ids=env_ids)


class XmzEnv(Elf3Env):
    extra_fixed_joint_names = ()

    def init_buffers(self):
        arm_names = side_joints("l", ARM) + side_joints("r", ARM)
        expected_joints = set(DISPLAY_JOINTS).union(self.extra_fixed_joint_names)
        if set(self.robot.joint_names) != expected_joints or len(self.robot.joint_names) != len(expected_joints):
            raise ValueError("Articulation joints differ from the expected waist, leg, and fixed joint layout")
        self.fixed_joint_ids, _ = self.robot.find_joints(arm_names + list(self.extra_fixed_joint_names))
        waist_leg_ids = tuple(index for index in range(len(expected_joints)) if index not in self.fixed_joint_ids)
        self.policy_action_indices = waist_leg_ids if self.cfg.policy_waist_legs_only else None
        self.observed_joint_ids = None if self.cfg.observe_arm_joints else waist_leg_ids
        super().init_buffers()
        self.amp_joints, _ = self.robot.find_joints(DISPLAY_JOINTS, preserve_order=True)
        self.amp_bodies, _ = self.robot.find_bodies(END_EFFECTORS, preserve_order=True)
        if len(self.amp_joints) != 29 or len(self.amp_bodies) != 4:
            raise ValueError("XMZ AMP requires all 29 joints and four wrist and ankle links")
        self.amp_observation_indices = None
        if not self.cfg.amp_include_arms:
            joint_indices = [i for i, name in enumerate(DISPLAY_JOINTS) if name not in arm_names]
            joint_count = len(DISPLAY_JOINTS)
            foot_indices = [2 * joint_count + 3 * i + axis
                            for i, name in enumerate(END_EFFECTORS) if name in self.cfg.robot.feet_body_names
                            for axis in range(3)]
            if len(joint_indices) != 15 or len(foot_indices) != 6:
                raise ValueError("XMZ AMP requires 15 waist/leg joints and two ankle links")
            self.amp_observation_indices = tuple(
                joint_indices + [i + joint_count for i in joint_indices] + foot_indices
            )

    def step(self, actions: torch.Tensor):
        active = self.policy_action_indices
        if active is not None and actions.shape[-1] == len(active):
            full_actions = actions.new_zeros((actions.shape[0], self.num_actions))
            full_actions[:, active] = actions
        else:
            full_actions = actions.clone()
            full_actions[:, self.fixed_joint_ids] = 0.0
        return super().step(full_actions)

    def action_targets(self):
        targets = super().action_targets()
        limits = self.robot.data.soft_joint_pos_limits
        return targets.clamp(limits[..., 0], limits[..., 1])

    def get_amp_obs_for_expert_trans(self, env_ids=slice(None)):
        data = self.robot.data
        offsets = data.body_link_pos_w[env_ids][:, self.amp_bodies] - data.root_link_pos_w[env_ids, None]
        rotation = data.root_link_quat_w[env_ids, None].expand(-1, len(self.amp_bodies), -1)
        local = quat_apply_inverse(rotation.reshape(-1, 4), offsets.reshape(-1, 3))
        observations = torch.cat((data.joint_pos[env_ids][:, self.amp_joints],
                                  data.joint_vel[env_ids][:, self.amp_joints],
                                  local.reshape(len(offsets), 12)), dim=-1)
        if self.amp_observation_indices is not None:
            observations = observations[:, self.amp_observation_indices]
        return observations

    def reset(self, env_ids):
        if len(env_ids) and hasattr(self, "reset_env_ids"):
            self.extras["terminal_amp_states"] = self.get_amp_obs_for_expert_trans(env_ids)
        else:
            self.extras.pop("terminal_amp_states", None)
        super().reset(env_ids)
