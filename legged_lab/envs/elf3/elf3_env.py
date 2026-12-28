# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

import isaaclab.sim as sim_utils
import isaacsim.core.utils.torch as torch_utils  # type: ignore
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventManager, RewardManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sensors.camera import TiledCamera
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
# from isaaclab.utils.math import quat_apply, quat_conjugate, quat_rotate
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_apply
from scipy.spatial.transform import Rotation

# from legged_lab.envs.elf3.run_cfg import Elf3RunFlatEnvCfg
# from legged_lab.envs.elf3.run_with_sensor_cfg import Elf3RunWithSensorFlatEnvCfg
from legged_lab.envs.elf3.walk_cfg import Elf3WalkFlatEnvCfg
# from legged_lab.envs.elf3.walk_with_sensor_cfg import (
#     Elf3WalkWithSensorFlatEnvCfg,
# )
from legged_lab.utils.env_utils.scene import SceneCfg
from rsl_rl.env import VecEnv
from rsl_rl.utils import AMPLoaderDisplay


class Elf3Env(VecEnv):
    velocity_command_type = UniformVelocityCommand

    def __init__(
        self,
        # cfg: (
        #     Elf3RunFlatEnvCfg
        #     | Elf3WalkFlatEnvCfg
        #     | Elf3WalkWithSensorFlatEnvCfg
        #     | Elf3RunWithSensorFlatEnvCfg
        # ),
        cfg: (
            Elf3WalkFlatEnvCfg
        ),
        headless,
    ):
        # self.cfg: (
        #     Elf3RunFlatEnvCfg
        #     | Elf3WalkFlatEnvCfg
        #     | Elf3WalkWithSensorFlatEnvCfg
        #     | Elf3RunWithSensorFlatEnvCfg
        # )
        self.cfg: (
            Elf3WalkFlatEnvCfg
        )

        self.cfg = cfg
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt
        self.num_envs = self.cfg.scene.num_envs
        self.seed(cfg.scene.seed)

        sim_cfg = sim_utils.SimulationCfg(
            device=cfg.device,
            dt=cfg.sim.dt,
            render_interval=cfg.sim.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
        )
        self.sim = SimulationContext(sim_cfg)

        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt,
                             local_materials=getattr(cfg, "xmz_model", False))
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        # self.robot: Articulation = self.scene["robot"]
        self.robot: Articulation = self.scene["robot"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]

        if self.cfg.scene.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]

        # Instantiate LiDAR and Depth Camera Sensors if enabled
        if self.cfg.scene.lidar.enable_lidar:
            self.lidar: RayCaster = self.scene.sensors["lidar"]
        if self.cfg.scene.depth_camera.enable_depth_camera:
            self.depth_camera: TiledCamera = self.scene.sensors["depth_camera"]

        command_cfg = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=self.cfg.commands.resampling_time_range,
            rel_standing_envs=self.cfg.commands.rel_standing_envs,
            rel_heading_envs=self.cfg.commands.rel_heading_envs,
            heading_command=self.cfg.commands.heading_command,
            heading_control_stiffness=self.cfg.commands.heading_control_stiffness,
            debug_vis=self.cfg.commands.debug_vis,
            ranges=self.cfg.commands.ranges,
        )
        self.command_generator = self.velocity_command_type(cfg=command_cfg, env=self)
        self.reward_manager = RewardManager(self.cfg.reward, self)

        self.init_buffers()

        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.cfg.domain_rand.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        self.reset(env_ids)

        self.amp_loader_display = AMPLoaderDisplay(
            motion_files=self.cfg.amp_motion_files_display, device=self.device, time_between_frames=self.physics_dt
        )
        self.motion_len = self.amp_loader_display.trajectory_num_frames[0]

    def init_buffers(self):
        self.extras = {}

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        self.num_actions = self.robot.data.default_joint_pos.shape[1]
        self.clip_actions = self.cfg.normalization.clip_actions
        self.clip_obs = self.cfg.normalization.clip_observations

        # 支持标量或逐关节列表的action_scale
        scale = self.cfg.robot.action_scale
        if isinstance(scale, dict):
            scale = [scale[name] for name in self.robot.joint_names]
        if isinstance(scale, (list, tuple)):
            self.action_scale = torch.tensor(scale, dtype=torch.float, device=self.device)
        else:
            self.action_scale = self.cfg.robot.action_scale
        self.action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )
        self.action_buffer.compute(
            torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))

        self.robot_cfg = SceneEntityCfg(name="robot")
        self.robot_cfg.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor", body_names=self.cfg.robot.terminate_contacts_body_names
        )
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.cfg.robot.feet_body_names)
        self.feet_cfg.resolve(self.scene)
        
        ###########################################################################add joint and body ids
        self.waist_ids, _ = self.robot.find_joints(
            name_keys=[
                "waist_y_joint",
                "waist_x_joint",
                "waist_z_joint",
            ],
            preserve_order=True,
        )
        self.left_wrist_ids, _ = self.robot.find_joints(
            name_keys=[
                "l_wrist_x_joint",
                "l_wrist_y_joint",
                "l_wrist_z_joint",
            ],
            preserve_order=True,
        )
        self.right_wrist_ids, _ = self.robot.find_joints(
            name_keys=[
                "r_wrist_x_joint",
                "r_wrist_y_joint",
                "r_wrist_z_joint",
            ],
            preserve_order=True,
        )
        ###########################################################################
        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["l_ankle_x_link", "r_ankle_x_link"], preserve_order=True
        )
        self.elbow_body_ids, _ = self.robot.find_bodies(
            name_keys=["l_elbow_y_link", "r_elbow_y_link"], preserve_order=True
        )
        self.left_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "l_hip_y_joint",
                "l_hip_x_joint",
                "l_hip_z_joint",
                "l_knee_y_joint",
                "l_ankle_y_joint",
                "l_ankle_x_joint",
            ],
            preserve_order=True,
        )
        self.right_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "r_hip_y_joint",
                "r_hip_x_joint",
                "r_hip_z_joint",
                "r_knee_y_joint",
                "r_ankle_y_joint",
                "r_ankle_x_joint",
            ],
            preserve_order=True,
        )
        self.left_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "l_shoulder_y_joint",
                "l_shoulder_x_joint",
                "l_shoulder_z_joint",
                "l_elbow_y_joint",
            ],
            preserve_order=True,
        )
        self.right_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "r_shoulder_y_joint",
                "r_shoulder_x_joint",
                "r_shoulder_z_joint",
                "r_elbow_y_joint",
            ],
            preserve_order=True,
        )
        self.ankle_joint_ids, _ = self.robot.find_joints(
            name_keys=["l_ankle_y_joint", "r_ankle_y_joint", "l_ankle_x_joint", "r_ankle_x_joint"],
            preserve_order=True,
        )

        self.obs_scales = self.cfg.normalization.obs_scales
        self.add_noise = self.cfg.noise.add_noise

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.left_arm_local_vec = torch.tensor([0.0, 0.0, -0.3], device=self.device).repeat((self.num_envs, 1))
        self.right_arm_local_vec = torch.tensor([0.0, 0.0, -0.3], device=self.device).repeat((self.num_envs, 1))

        
        # # Init gait parameter
        self.gait_phase = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
        self.gait_cycle = torch.full(
            (self.num_envs,), self.cfg.gait.gait_cycle, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.phase_ratio = torch.tensor(
            [self.cfg.gait.gait_air_ratio_l, self.cfg.gait.gait_air_ratio_r], dtype=torch.float, device=self.device
        ).repeat(self.num_envs, 1)
        self.phase_offset = torch.tensor(
            [self.cfg.gait.gait_phase_offset_l, self.cfg.gait.gait_phase_offset_r],
            dtype=torch.float,
            device=self.device,
        ).repeat(self.num_envs, 1)
        
        # self.leg_phase = torch.zeros(self.num_envs, 2, device=self.device)
        
        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.init_obs_buffer()

    def visualize_motion(self, time):
        """
        根据给定时间的 AMP 运动捕捉数据更新机器人模拟状态。

        该函数设置关节位置和速度、根位置和方向，
        以及根据指定时间的 AMP 运动框架的线/角速度，
        然后逐步进行模拟并更新场景。

        参数：
            time（浮点数）：获取 AMP 运动帧的时间（以秒为单位）。

        返回：
            无
        """
        visual_motion_frame = self.amp_loader_display.get_full_frame_at_time(0, time)
        device = self.device
        
        # # ====== 新增：关键调试信息 ======
        # print(f'[DEBUG] 运动数据总维度: {visual_motion_frame.shape}') # 应为70
        # print(f'[DEBUG] 机器人关节数: {self.robot.num_joints}') # 应为29

        # # 打印前35维（关节位置）和后35维（关节速度）的样例，了解数据范围
        # print(f'[DEBUG] 关节位置数据样例 (前10维): {visual_motion_frame[:10].cpu().numpy().round(3)}')
        # print(f'[DEBUG] 关节速度数据样例 (索引35-44): {visual_motion_frame[35:45].cpu().numpy().round(3)}')
        # # 打印最后几维，确认根信息
        # print(f'[DEBUG] 数据最后几维 (索引-12): {visual_motion_frame[-12:].cpu().numpy().round(3)}')
        # # ====== 调试结束 ======
        #数据输入

        dof_pos = torch.zeros((self.num_envs, self.robot.num_joints), device=device)#35
        dof_vel = torch.zeros((self.num_envs, self.robot.num_joints), device=device)#35
        # root pos: 0-3
        # root euler: 3-6
        dof_pos[:, self.waist_ids] = visual_motion_frame[6:9]#
        dof_pos[:, self.left_leg_ids] = visual_motion_frame[9:15]#3+3+3+6
        dof_pos[:, self.right_leg_ids] = visual_motion_frame[15:21]#3+3+3+6+6
        dof_pos[:, self.left_arm_ids] = visual_motion_frame[21:25]#3+3+3+6+6+4
        dof_pos[:, self.left_wrist_ids] = visual_motion_frame[25:28]#3+3+3+6+6+4+3
        dof_pos[:, self.right_arm_ids] = visual_motion_frame[28:32]#3+3+3+6+6+4+3+4
        dof_pos[:, self.right_wrist_ids] = visual_motion_frame[32:35]#3+3+3+6+6+4+3+4+3
        #root_lin_vel: 35-38 
        #root_ang_vel: 38-41
        dof_vel[:, self.waist_ids] = visual_motion_frame[41:44]#35+3+3+3+6
        dof_vel[:, self.left_leg_ids] = visual_motion_frame[44:50]#35+3+3+3+6
        dof_vel[:, self.right_leg_ids] = visual_motion_frame[50:56]#35+3+3+6+6
        dof_vel[:, self.left_arm_ids] = visual_motion_frame[56:60]#35+3+3+6+6+4
        dof_vel[:, self.left_wrist_ids] = visual_motion_frame[60:63]#35+3+3+6+6+4+3
        dof_vel[:, self.right_arm_ids] = visual_motion_frame[63:67]#35+3+3+6+6+4+3+4
        dof_vel[:, self.right_wrist_ids] = visual_motion_frame[67:70]#35+3+3+6+6+4+3+4+3

        self.robot.write_joint_position_to_sim(dof_pos)#35
        self.robot.write_joint_velocity_to_sim(dof_vel)#35

        env_ids = torch.arange(self.num_envs, device=device)

        root_pos = visual_motion_frame[:3].clone()
        root_pos[2] += 0.3

        euler = visual_motion_frame[3:6].cpu().numpy()
        quat_xyzw = Rotation.from_euler("XYZ", euler, degrees=False).as_quat()  # [x, y, z, w]
        quat_wxyz = torch.tensor(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=torch.float32, device=device
        )

        lin_vel = visual_motion_frame[35:38].clone()
        ang_vel = torch.zeros_like(lin_vel)

        # root state: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
        root_state = torch.zeros((self.num_envs, 13), device=device)
        root_state[:, 0:3] = torch.tile(root_pos.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 3:7] = torch.tile(quat_wxyz.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 7:10] = torch.tile(lin_vel.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 10:13] = torch.tile(ang_vel.unsqueeze(0), (self.num_envs, 1))

        self.robot.write_root_state_to_sim(root_state, env_ids)  # gmr转motion_data数据写入模拟器
        self.sim.render()
        self.sim.step()
        self.scene.update(dt=self.step_dt)

        left_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[0], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[0], 3:7], self.left_arm_local_vec)
        )
        right_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[1], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[1], 3:7], self.right_arm_local_vec)
        )
        left_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_hand_pos)
        right_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_hand_pos)
        left_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[0], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        right_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[1], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        left_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_foot_pos)
        right_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_foot_pos)

        self.waist_dof_pos =  dof_pos[:, self.waist_ids] 
        self.left_leg_dof_pos =  dof_pos[:, self.left_leg_ids] 
        self.right_leg_dof_pos = dof_pos[:, self.right_leg_ids]
        self.left_arm_dof_pos =  dof_pos[:, self.left_arm_ids +self.left_wrist_ids] 
        # self.left_wrist_dof_pos = dof_pos[:, self.left_wrist_ids]
        self.right_arm_dof_pos = dof_pos[:, self.right_arm_ids + self.right_wrist_ids]
        # self.right_wrist_dof_pos = dof_pos[:, self.right_wrist_ids]
        
        
        self.waist_dof_vel =  dof_vel[:, self.waist_ids]
        self.left_leg_dof_vel =  dof_vel[:, self.left_leg_ids] 
        self.right_leg_dof_vel = dof_vel[:, self.right_leg_ids]
        self.left_arm_dof_vel =  dof_vel[:, self.left_arm_ids + self.left_wrist_ids] 
        # self.left_wrist_dof_vel = dof_vel[:, self.left_wrist_ids]
        self.right_arm_dof_vel = dof_vel[:, self.right_arm_ids + self.right_wrist_ids]
        # self.right_wrist_dof_vel = dof_vel[:, self.right_wrist_ids]

        return torch.cat(
            (   
                
                self.right_arm_dof_pos,
                self.left_arm_dof_pos,
                self.waist_dof_pos,
                self.right_leg_dof_pos,
                self.left_leg_dof_pos,
                
                
                self.right_arm_dof_vel,
                self.left_arm_dof_vel,
                self.waist_dof_vel,
                self.right_leg_dof_vel,
                self.left_leg_dof_vel,
                
                
                left_hand_pos,
                right_hand_pos,
                left_foot_pos,
                right_foot_pos,
            ),
            dim=-1,
        )


    observed_joint_ids: tuple[int, ...] | None = None

    def compute_current_observations(self):
        robot = self.robot
        # print("robot data default joint pos:", robot.data.default_joint_pos)#默认关节位置
        # print(robot.data.joint_names)#关节名称
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command
        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        if self.observed_joint_ids is not None:
            joint_pos = joint_pos[:, self.observed_joint_ids]
            joint_vel = joint_vel[:, self.observed_joint_ids]
            action = action[:, self.observed_joint_ids]
        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5

        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,  # 3
                projected_gravity * self.obs_scales.projected_gravity,  # 3
                command * self.obs_scales.commands,  # 3
                joint_pos * self.obs_scales.joint_pos,
                joint_vel * self.obs_scales.joint_vel,
                action * self.obs_scales.actions,
                # torch.sin(2 * torch.pi * self.gait_phase),  # 2
                # torch.cos(2 * torch.pi * self.gait_phase),  # 2
                # self.phase_ratio,  # 2
            ],
            dim=-1,
        )
        current_critic_obs = torch.cat([current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact], dim=-1)

        return current_actor_obs, current_critic_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
        if self.cfg.scene.height_scanner.enable_height_scan:
            height_scan = (
                self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                - self.height_scanner.data.ray_hits_w[..., 2]
                - self.cfg.normalization.height_scan_offset
            ) * self.obs_scales.height_scan
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
            if self.add_noise:
                height_scan += (2 * torch.rand_like(height_scan) - 1) * self.height_scan_noise_vec
            actor_obs = torch.cat([actor_obs, height_scan], dim=-1)

        if self.cfg.scene.depth_camera.enable_depth_camera:
            depth_image = self.depth_camera.data.output["distance_to_image_plane"]

            # (num_envs, height, width, 1) --> (num_envs, height * width)
            flattened_depth = depth_image.view(self.num_envs, -1)

            # Append the flattened depth data to the end of the actor and critic observation vectors.
            actor_obs = torch.cat([actor_obs, flattened_depth], dim=-1)
            critic_obs = torch.cat([critic_obs, flattened_depth], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return

        # Reset buffer
        self.avg_feet_force_per_step[env_ids] = 0.0
        self.avg_feet_speed_per_step[env_ids] = 0.0

        self.extras["log"] = dict()
        if self.cfg.scene.terrain_generator is not None:
            if self.cfg.scene.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)
                self.extras["log"].update(terrain_levels)

        self.scene.reset(env_ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.cfg.sim.decimation,
            )

        reward_extras = self.reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.episode_length_buf[env_ids] = 0

        self.scene.write_data_to_sim()
        self.sim.forward()

    def action_targets(self):
        return self.action * self.action_scale + self.robot.data.default_joint_pos

    def step(self, actions: torch.Tensor):
        delayed_actions = self.action_buffer.compute(actions)
        self.action = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)

        processed_actions = self.action_targets()

        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        for _ in range(self.cfg.sim.decimation):
            self.sim_step_counter += 1
            self.robot.set_joint_position_target(processed_actions)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

            self.avg_feet_force_per_step += torch.norm(
                self.contact_sensor.data.net_forces_w[:, self.feet_cfg.body_ids, :3], dim=-1
            )
            self.avg_feet_speed_per_step += torch.norm(self.robot.data.body_lin_vel_w[:, self.feet_body_ids, :], dim=-1)

        self.avg_feet_force_per_step /= self.cfg.sim.decimation
        self.avg_feet_speed_per_step /= self.cfg.sim.decimation

        if not self.headless:
            self.sim.render()

        self.episode_length_buf += 1
        self._calculate_gait_para()

        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.reset_buf, self.time_out_buf = self.check_reset()
        reward_buf = self.reward_manager.compute(self.step_dt)
        self.reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset(self.reset_env_ids)

        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}

        return actor_obs, reward_buf, self.reset_buf, self.extras

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        reset_buf = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,
                ),
                dim=1,
            )[0]
            # > 1.0,  # 原阈值：1.0N，过低，正常行走的轻微接触就会触发；提高到200N才表示真正的碰撞/倒地
            # > 10.0,  # 提高阈值：1.0N太低，正常行走的轻微接触就会触发；200N才表示真正的碰撞/倒地
            # > 100.0,  # 提高阈值：1.0N太低，正常行走的轻微接触就会触发；200N才表示真正的碰撞/倒地
            # > 200.0,  # 提高阈值：1.0N太低，正常行走的轻微接触就会触发；200N才表示真正的碰撞/倒地
            > 500.0,  # 提高阈值：1.0N太低，正常行走的轻微接触就会触发；200N才表示真正的碰撞/倒地
            dim=1,
        )
        time_out_buf = self.episode_length_buf >= self.max_episode_length
        reset_buf |= time_out_buf
        return reset_buf, time_out_buf

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            # noise_vec[:3] = noise_scales.lin_vel * self.obs_scales.lin_vel         #3
            # noise_vec[3:6] = noise_scales.ang_vel * self.obs_scales.ang_vel        #3   
            # noise_vec[6:9] = noise_scales.projected_gravity * self.obs_scales.projected_gravity     #3
            # noise_vec[9:12] = 0      #commands no noise        #3   
            # noise_vec[12 : 12 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos      #29
            # noise_vec[12 + self.num_actions : 12 + self.num_actions * 2] = ( #29
            #     noise_scales.joint_vel * self.obs_scales.joint_vel
            # )
            # noise_vec[12 + self.num_actions * 2 : 12 + self.num_actions * 3] = 0.0  #actions no noise   #29
            # noise_vec[12 + self.num_actions * 3 : 18 + self.num_actions * 3] = 0.0  #gait phase sin no noise   #6
            
            noise_vec[:3] = noise_scales.ang_vel * self.obs_scales.ang_vel        #3   
            noise_vec[3:6] = noise_scales.projected_gravity * self.obs_scales.projected_gravity     #3
            noise_vec[6:9] = 0      #commands no noise        #3   
            num_observed_joints = (self.num_actions if self.observed_joint_ids is None
                                   else len(self.observed_joint_ids))
            position_end = 9 + num_observed_joints
            velocity_end = position_end + num_observed_joints
            noise_vec[9:position_end] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[position_end:velocity_end] = noise_scales.joint_vel * self.obs_scales.joint_vel
            # noise_vec[9 + self.num_actions * 3 : 15 + self.num_actions * 3] = 0.0  #gait phase sin no noise   #6
            
            self.noise_scale_vec = noise_vec

            if self.cfg.scene.height_scanner.enable_height_scan:
                height_scan = (
                    self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
                    - self.height_scanner.data.ray_hits_w[..., 2]
                    - self.cfg.normalization.height_scan_offset
                )
                height_scan_noise_vec = torch.zeros_like(height_scan[0])
                height_scan_noise_vec[:] = noise_scales.height_scan * self.obs_scales.height_scan
                self.height_scan_noise_vec = height_scan_noise_vec

        self.actor_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.critic_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )

    def update_terrain_levels(self, env_ids):
        distance = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.scene.terrain.cfg.terrain_generator.size[0] / 2
        move_down = (
            distance < torch.norm(self.command_generator.command[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        )
        move_down *= ~move_up
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)
        extras = {}
        extras["Curriculum/terrain_levels"] = torch.mean(self.scene.terrain.terrain_levels.float())
        return extras

    def get_observations(self):
        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}
        return actor_obs, self.extras

    def get_amp_motion_mask(self, lin_threshold: float = 0.1, yaw_threshold: float = 0.1) -> torch.Tensor:
        """
        Returns a mask indicating whether AMP reward should be applied.
        Returns 1.0 for moving commands, 0.0 for near-zero commands.
        This allows disabling AMP's periodic motion encouragement when standing still.
        """
        cmd = self.command_generator.command
        is_moving = (torch.norm(cmd[:, :2], dim=-1) >= lin_threshold) | (torch.abs(cmd[:, 2]) >= yaw_threshold)
        return is_moving.float()

    def get_amp_obs_for_expert_trans(self):
        """Gets amp obs from policy"""
        left_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[0], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[0], 3:7], self.left_arm_local_vec)
        )
        right_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[1], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[1], 3:7], self.right_arm_local_vec)
        )
        left_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_hand_pos)
        right_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_hand_pos)
        left_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[0], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        right_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[1], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        left_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_foot_pos)
        right_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_foot_pos)
        
        self.waist_dof_pos = self.robot.data.joint_pos[:, self.waist_ids]
        self.left_leg_dof_pos = self.robot.data.joint_pos[:, self.left_leg_ids]
        self.right_leg_dof_pos = self.robot.data.joint_pos[:, self.right_leg_ids]
        self.left_arm_dof_pos = self.robot.data.joint_pos[:, self.left_arm_ids + self.left_wrist_ids]
        # self.left_wrist_dof_pos = self.robot.data.joint_pos[:, self.left_wrist_ids]
        self.right_arm_dof_pos = self.robot.data.joint_pos[:, self.right_arm_ids + self.right_wrist_ids]
        # self.right_wrist_dof_pos = self.robot.data.joint_pos[:, self.right_wrist_ids]
        
        self.waist_dof_vel = self.robot.data.joint_vel[:, self.waist_ids]
        self.left_leg_dof_vel = self.robot.data.joint_vel[:, self.left_leg_ids]
        self.right_leg_dof_vel = self.robot.data.joint_vel[:, self.right_leg_ids]
        self.left_arm_dof_vel = self.robot.data.joint_vel[:, self.left_arm_ids + self.left_wrist_ids]
        # self.left_wrist_dof_vel = self.robot.data.joint_vel[:, self.left_wrist_ids]
        self.right_arm_dof_vel = self.robot.data.joint_vel[:, self.right_arm_ids + self.right_wrist_ids]
        # self.right_wrist_dof_vel = self.robot.data.joint_vel[:, self.right_wrist_ids]
        
        return torch.cat(
            (   

                self.right_arm_dof_pos,
                self.left_arm_dof_pos,
                self.waist_dof_pos,
                self.right_leg_dof_pos,
                self.left_leg_dof_pos,

                self.right_arm_dof_vel,
                self.left_arm_dof_vel,
                self.waist_dof_vel,
                self.right_leg_dof_vel,
                self.left_leg_dof_vel,
                
                left_hand_pos,
                right_hand_pos,
                left_foot_pos,
                right_foot_pos,
            ),
            dim=-1,
        )
        

    @staticmethod
    def seed(seed: int = -1) -> int:
        try:
            import omni.replicator.core as rep  # type: ignore

            rep.set_global_seed(seed)
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)

    def _calculate_gait_para(self) -> None:
        """
        Update gait phase parameters based on simulation time and offset.
        """
        t = self.episode_length_buf * self.step_dt / self.gait_cycle
        self.gait_phase[:, 0] = (t + self.phase_offset[:, 0]) % 1.0
        self.gait_phase[:, 1] = (t + self.phase_offset[:, 1]) % 1.0
