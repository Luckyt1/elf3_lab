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

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from isaaclab.app import AppLauncher

from legged_lab.utils import task_registry
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")

parser.add_argument("--export-only", action="store_true", help="Export the checkpoint and exit.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Start camera rendering
if "sensor" in args_cli.task:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.envs.xmz.motion import DISPLAY_JOINTS, LEG, WAIST
from legged_lab.utils.cli_args import update_rsl_rl_cfg


@torch.no_grad()
def export_elf3_policy(runner, env, agent_cfg, checkpoint, output):
    # Match the BXI fixed-arm model's waist, left leg, and right leg order.
    joint_names = DISPLAY_JOINTS[: len(WAIST) + 2 * len(LEG)]
    count = len(joint_names)
    robot_joints = env.robot.joint_names
    observed_ids = env.observed_joint_ids
    if observed_ids is None or observed_ids != env.policy_action_indices:
        raise ValueError("ELF3 export requires fixed-arm observations and actions")
    observed_joints = [robot_joints[i] for i in observed_ids]
    if len(observed_joints) != count or set(observed_joints) != set(joint_names):
        raise ValueError("ELF3 training and deployment joint sets differ")

    actor = copy.deepcopy(runner.alg.policy.actor).cpu().eval()
    history = env.cfg.robot.actor_obs_history_length
    frame_size = 9 + 3 * count
    if history != 10 or actor[0].in_features != history * frame_size:
        raise ValueError("ELF3 deployment requires 540 observations")
    if not isinstance(runner.obs_normalizer, torch.nn.Identity):
        raise ValueError("ELF3 deployment requires unnormalized observations")
    per_frame = list(range(9)) + [
        9 + block * count + joint_names.index(name)
        for block in range(3) for name in observed_joints
    ]
    input_ids = torch.tensor([frame * frame_size + i for frame in range(history) for i in per_frame])
    robot_ids = [robot_joints.index(name) for name in joint_names]
    if actor[-1].out_features == len(robot_joints):
        output_ids = robot_ids
    elif actor[-1].out_features == count:
        output_ids = [observed_joints.index(name) for name in joint_names]
    else:
        raise ValueError("Unexpected ELF3 actor output width")

    actor[0].weight.copy_(actor[0].weight[:, input_ids.argsort()])
    last = actor[-1]
    actor[-1] = torch.nn.Linear(last.in_features, count, bias=last.bias is not None, dtype=last.weight.dtype)
    actor[-1].weight.copy_(last.weight[output_ids])
    if last.bias is not None:
        actor[-1].bias.copy_(last.bias[output_ids])

    defaults = env.robot.data.default_joint_pos[0, robot_ids].cpu()
    scales = env.action_scale[robot_ids].cpu()
    scale = float(scales[0])
    if not torch.all(scales == scale) or not 0.0 < scale < float("inf"):
        raise ValueError("ELF3 deployment requires one positive waist/leg action scale")
    limits = env.robot.data.soft_joint_pos_limits[0, robot_ids].cpu()
    lower = torch.maximum(limits[:, 0], defaults - env.clip_actions * scales)
    upper = torch.minimum(limits[:, 1], defaults + env.clip_actions * scales)
    motion = Path(agent_cfg.amp_motion_files[0])
    metadata = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "amp_dataset": f"{motion.parents[2].name}/{motion.parent.name}",
        "control_dt_s": str(env.step_dt),
        "joint_names": ",".join(joint_names),
        "action_scale": str(scale),
        "joint_position_limits": json.dumps(torch.stack((lower, upper)).tolist()),
        "default_joint_pos": json.dumps(defaults.tolist()),
    }

    import onnx

    with TemporaryDirectory(dir=output.parent) as export_dir:
        temporary = Path(export_dir) / output.name
        example = torch.zeros(1, history * frame_size, dtype=actor[0].weight.dtype)
        torch.onnx.export(
            actor, (example,), temporary, input_names=["obs"], output_names=["actions"],
            opset_version=13, dynamo=False,
        )
        graph = onnx.load(temporary)
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, temporary)
        temporary.replace(output)
    print(f"[INFO] Exported ELF3 deployment ONNX: {output}", flush=True)


def play():
    runner: OnPolicyRunner
    env_cfg: BaseEnvCfg  # noqa:F405

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.events.push_robot = None
    env_cfg.scene.max_episode_length_s = 40.0
    env_cfg.scene.num_envs = 50
    env_cfg.scene.env_spacing = 2.5
    env_cfg.commands.rel_standing_envs = 0.0
    # env_cfg.commands.ranges.lin_vel_x = (1.0, 1.0)
    # env_cfg.commands.ranges.lin_vel_x = (-1.0, 1.0)
    # env_cfg.commands.ranges.lin_vel_x = (-0.5, 0.5)
    env_cfg.commands.ranges.lin_vel_x = (-0.5, 1.0)
    # env_cfg.commands.ranges.lin_vel_x = (-0.5, 2.3)
    # env_cfg.commands.ranges.lin_vel_x = (-0.5, 3.0)
    # env_cfg.commands.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.ranges.lin_vel_y = (0.0, 0.0)
    if env_class_name == "walk_elf3_modelhand":
        env_cfg.low_speed_forward_fraction = 0.0
        env_cfg.pure_lateral_fraction = 0.0
    # env_cfg.commands.ranges.lin_vel_y = (-0.5, 0.5)
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    env_cfg.scene.terrain_generator = None
    env_cfg.scene.terrain_type = "plane"

    if env_cfg.scene.terrain_generator is not None:
        env_cfg.scene.terrain_generator.num_rows = 5
        env_cfg.scene.terrain_generator.num_cols = 5
        env_cfg.scene.terrain_generator.curriculum = False
        env_cfg.scene.terrain_generator.difficulty_range = (0.4, 0.4)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)

    if env_class_name == "walk_xmz":
        cli_args.restore_xmz_observation_layout(env_cfg, resume_path)

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)

    runner_class: OnPolicyRunner | AmpOnPolicyRunner = eval(agent_cfg.runner_class_name)
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    if env_class_name == "walk_elf3_modelhand":
        export_elf3_policy(runner, env, agent_cfg, resume_path, Path(export_model_dir) / "policy.onnx")
    else:
        export_policy_as_onnx(
            runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
        )

    if args_cli.export_only:
        return

    if not args_cli.headless:
        from legged_lab.utils.keyboard import Keyboard

        keyboard = Keyboard(env)  # noqa:F841

    obs, _ = env.get_observations()

    while simulation_app.is_running():

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)


if __name__ == "__main__":
    play()
    if args_cli.export_only:
        # The files are closed. Avoid the Isaac Sim shutdown hang on the training host.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    simulation_app.close()
