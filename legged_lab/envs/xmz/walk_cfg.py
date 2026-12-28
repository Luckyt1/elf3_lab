"""Run the TienKung AMP walker on the ELF4 XMZ V2.1 articulation."""

from isaaclab.envs.mdp import randomize_rigid_body_com
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from legged_lab.assets.elf4_xmz import MODEL, make_xmz_cfg
from legged_lab.envs.elf3.walk_cfg import Elf3WalkAgentCfg, Elf3WalkFlatEnvCfg

from .motion import ARM, FIXED_ARM_EXPERT, GENERATED
from .walk_env import randomize_torso_com_for_arm_reach, reset_joints_with_fixed_arms


@configclass
class XmzWalkCfg(Elf3WalkFlatEnvCfg):
    xmz_model: bool = True
    policy_waist_legs_only: bool = True
    observe_arm_joints: bool = False
    amp_include_arms: bool = False

    def __post_init__(self):
        self.scene.robot = make_xmz_cfg()
        self.scene.robot.actuators["body"].armature = dict.fromkeys(MODEL["joint_control"], 0.03)
        self.sim.dt = MODEL["physics_dt"]
        self.sim.decimation = MODEL["decimation"]
        waist_leg_prefixes = ("waist_", "l_hip_", "r_hip_", "l_knee_", "r_knee_", "l_ankle_", "r_ankle_")
        self.robot.action_scale = {
            name: 0.25 if name.startswith(waist_leg_prefixes) else 0.0
            for name in MODEL["action_scale"]
        }
        self.robot.feet_body_names = ["l_ankle_x_link", "r_ankle_x_link"]
        self.normalization.clip_actions = 100.0
        self.reward.feet_too_near.params["threshold"] = 0.19
        self.reward.feet_y_distance.params["target_distance"] = 0.22651
        for term in (self.reward.gait_feet_frc_perio, self.reward.gait_feet_frc_perio_penalize,
                     self.reward.gait_feet_spd_perio, self.reward.stand_still):
            term.params["command_conditioned"] = True
        self.commands.heading_command = False
        self.commands.rel_heading_envs = 0.0
        self.commands.debug_vis = False
        self.commands.ranges.lin_vel_x = (-0.55, 1.0)
        self.commands.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.ranges.ang_vel_z = (-1.05, 1.05)
        self.domain_rand.events.torso_link_com = EventTermCfg(
            func=randomize_torso_com_for_arm_reach,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
                # Whole-robot X/Z CoM shifts in metres measured in MuJoCo with the same stance.
                "elbow_shift_xz": (-0.01796, -0.00557),
                "reach_shift_xz": (0.05586, 0.05384),
                "lateral_range": (-0.02, 0.02),
            },
        )
        arm_com_range = dict.fromkeys(("x", "y", "z"), (-0.01, 0.01))
        arm_links = [f"{side}_{joint}_link" for side in ("l", "r") for joint in ARM]
        # Separate events draw independent offsets for each link.
        for link in arm_links:
            setattr(self.domain_rand.events, f"{link}_com", EventTermCfg(
                func=randomize_rigid_body_com,
                mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=[link]), "com_range": arm_com_range.copy()},
            ))
        self.domain_rand.events.reset_robot_joints.func = reset_joints_with_fixed_arms
        self.domain_rand.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        self.domain_rand.events.push_robot.params["velocity_range"] = {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}
        self.amp_motion_files_display = sorted(str(path) for path in (GENERATED / "display").glob("*.txt"))


@configclass
class XmzWalkAgentCfg(Elf3WalkAgentCfg):
    experiment_name = "walk_xmz"

    def __post_init__(self):
        self.amp_motion_files = sorted(str(path) for path in FIXED_ARM_EXPERT.glob("*.txt"))
        if not self.amp_motion_files:
            raise ValueError("Generate XMZ fixed-arm expert clips with legged_lab/envs/xmz/motion.py --fixed-arms")
