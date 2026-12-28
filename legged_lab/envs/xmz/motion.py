"""Convert project-local XMZ NPZ clips into the TienKung AMP and display layouts."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[3]
DATA = PROJECT / "data"
GENERATED = DATA / "xmz_amp"
FIXED_ARM_EXPERT = GENERATED / "expert_fixed_arms"
ELF3_GENERATED = DATA / "elf3_modelhand_amp"
URDF = PROJECT / "bxi_XMZ_elf4_urdf_V2.1_20261126" / "bxi_XMZ_elf4_urdf/urdf/bxi_XMZ_elf4_urdf.urdf"
ROOT_BODY = "torso_link"
END_EFFECTORS = ["l_wrist_z_link", "r_wrist_z_link", "l_ankle_x_link", "r_ankle_x_link"]
WAIST = ["waist_y_joint", "waist_x_joint", "waist_z_joint"]
LEG = ["hip_y", "hip_x", "hip_z", "knee_y", "ankle_y", "ankle_x"]
ARM = ["shoulder_y", "shoulder_x", "shoulder_z", "elbow_y", "wrist_x", "wrist_y", "wrist_z"]


def side_joints(side, joints):
    return [f"{side}_{name}_joint" for name in joints]


DISPLAY_JOINTS = WAIST + [joint for group in (LEG, ARM) for side in ("l", "r") for joint in side_joints(side, group)]


def read_urdf(path=URDF):
    return {
        joint.find("child").get("link"): joint
        for joint in ET.parse(path).getroot().findall("joint")
    }


def local_end_effectors(joints, positions, names):
    result = []
    frames = len(positions)
    for body in END_EFFECTORS:
        points = np.zeros((frames, 3))
        while body != ROOT_BODY:
            joint = joints[body]
            origin = joint.find("origin")
            if joint.get("type") != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                angle = positions[:, names.index(joint.get("name"))]
                points = Rotation.from_rotvec(angle[:, None] * axis / np.linalg.norm(axis)).apply(points)
            points = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(points)
            points += np.fromstring(origin.get("xyz"), sep=" ")
            body = joint.find("parent").get("link")
        result.append(points)
    return np.concatenate(result, axis=1)


def save_frames(path, frames, seconds, *, weight=1.0):
    if frames.ndim != 2 or frames.shape[1] != 70 or not np.isfinite(frames).all():
        raise ValueError(f"{path}: expected finite (N, 70) frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"FrameDuration": seconds, "MotionWeight": weight, "Frames": frames.tolist()},
                               separators=(",", ":")) + "\n")


def fixed_arm_expert():
    sources = sorted((GENERATED / "expert").glob("*.txt"))
    if not sources:
        raise ValueError(f"Expected AMP expert clips under {GENERATED / 'expert'}")
    model_path = PROJECT / "legged_lab/assets/elf4_xmz/config.json"
    default_pose = json.loads(model_path.read_text())["default_joint_pos"]
    arm_names = side_joints("l", ARM) + side_joints("r", ARM)
    arm_ids = np.array([DISPLAY_JOINTS.index(name) for name in arm_names])
    arm_pose = [default_pose[name] for name in arm_names]
    joint_count = len(DISPLAY_JOINTS)
    wrist_columns = slice(2 * joint_count, 2 * joint_count + 6)
    joints = read_urdf()
    total_frames = 0
    for source in sources:
        clip = json.loads(source.read_text())
        frames = np.array(clip["Frames"], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 70 or len(frames) < 2:
            raise ValueError(f"{source}: expected at least two AMP frames with 70 features")
        frames[:, arm_ids] = arm_pose
        frames[:, joint_count + arm_ids] = 0.0
        frames[:, wrist_columns] = local_end_effectors(joints, frames[:, :joint_count], DISPLAY_JOINTS)[:, :6]
        save_frames(FIXED_ARM_EXPERT / source.name, frames, clip["FrameDuration"], weight=clip["MotionWeight"])
        total_frames += len(frames)
    print(f"Converted {len(sources)} fixed-arm AMP expert clips, {total_frames} frames in {FIXED_ARM_EXPERT}")


def elf3_modelhand_expert():
    urdf = PROJECT / "legged_lab/assets/elf3_modelhand/urdf/elf3_dof31_head1_modelhand.urdf"
    joints = read_urdf(urdf)
    limits = {joint.get("name"): joint.find("limit") for joint in joints.values()}
    lower = [float(limits[name].get("lower")) for name in DISPLAY_JOINTS]
    upper = [float(limits[name].get("upper")) for name in DISPLAY_JOINTS]
    sources = sorted(FIXED_ARM_EXPERT.glob("*.txt"))
    if not sources:
        raise ValueError(f"Expected fixed-arm expert clips under {FIXED_ARM_EXPERT}")
    joint_count = len(DISPLAY_JOINTS)
    total_frames = 0
    for source in sources:
        clip = json.loads(source.read_text())
        frames = np.asarray(clip["Frames"], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 70 or len(frames) < 2:
            raise ValueError(f"{source}: expected at least two AMP frames with 70 features")
        positions = frames[:, :joint_count]
        np.clip(positions, lower, upper, out=positions)
        frames[:, 2 * joint_count:] = local_end_effectors(joints, positions, DISPLAY_JOINTS)
        save_frames(ELF3_GENERATED / source.name, frames, clip["FrameDuration"], weight=clip["MotionWeight"])
        total_frames += len(positions)
    print(f"Converted {len(sources)} ELF3 AMP expert clips, {total_frames} frames in {ELF3_GENERATED}")


def main():
    sources = sorted(DATA.glob("amp_elf4_xmz_*/amp_elf4_xmz_*/WalkandRun/*.npz")) + sorted(DATA.glob("*.npz"))
    if not sources or len({file.stem for file in sources}) != len(sources):
        raise ValueError(f"Expected distinct XMZ motion clips under {DATA}")
    joints = read_urdf()
    total_frames = 0
    for source in sources:
        with np.load(source, allow_pickle=False) as clip:
            names = clip["joint_names"].tolist()
            body_names = clip["body_names"].tolist()
            fps = float(clip["fps"].item())
            positions, velocities = clip["joint_pos"], clip["joint_vel"]
            if (clip["robot_id"].item() != "elf4_xmz" or fps != 50 or len(names) != 29 or
                    set(names) != set(DISPLAY_JOINTS) or len(positions) < 2 or
                    positions.shape != (len(positions), 29) or velocities.shape != positions.shape):
                raise ValueError(f"{source}: incompatible XMZ motion")
            indices = [names.index(name) for name in DISPLAY_JOINTS]
            endpoints = local_end_effectors(joints, positions, names)
            expert = np.column_stack((positions[:, indices], velocities[:, indices], endpoints))
            root = body_names.index(ROOT_BODY)
            quat = clip["body_quat_w"][:, root]
            euler = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("XYZ")
            visual = np.column_stack((clip["body_pos_w"][:, root], euler, positions[:, indices],
                                      clip["body_lin_vel_w"][:, root], clip["body_ang_vel_w"][:, root],
                                      velocities[:, indices]))
        relative = source.with_suffix(".txt").name
        save_frames(GENERATED / "expert" / relative, expert, 1 / fps)
        save_frames(GENERATED / "display" / relative, visual, 1 / fps)
        total_frames += len(positions)
    print(f"Converted {len(sources)} XMZ clips at 50 Hz, {total_frames} frames from {DATA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed-arms", action="store_true", help="Build fixed-arm AMP clips from the converted experts.")
    mode.add_argument("--elf3-modelhand", action="store_true", help="Recompute fixed-arm expert endpoints for ELF3.")
    args = parser.parse_args()
    if args.elf3_modelhand:
        elf3_modelhand_expert()
    elif args.fixed_arms:
        fixed_arm_expert()
    else:
        main()
