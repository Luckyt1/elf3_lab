"""Floating-base GL-165, imported from URDF by Isaac Lab 2.1."""

import re
from hashlib import sha256
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.sim.utils import clone
from pxr import Usd, UsdPhysics

from legged_lab.assets.collision import disable_body_collisions as disable_gl165_body_collisions

from .model import ARM_BODY_NAMES, DEFAULT_PHYSICS, JOINT_GROUPS, NESTED_COLLISION_PAIRS


SHIN_BODY_NAMES = ("lsmallleg_y_link", "rsmallleg_y_link")


@clone
def spawn_gl165(prim_path, cfg, translation=None, orientation=None, *, disabled_collision_bodies=()):
    """Configure colliders and mounting-pair exclusions before cloning."""
    # Reuse the converted USD. Collision overrides live in the scene.
    urdf_cfg = cfg.replace(func=spawn_gl165) if disabled_collision_bodies else cfg
    prim = sim_utils.spawn_from_urdf(prim_path, urdf_cfg, translation, orientation)
    bodies = {p.GetName(): p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = ET.parse(cfg.asset_path).getroot().findall("joint")
    pairs = [(j.find("parent").get("link"), j.find("child").get("link")) for j in joints]
    for first, second in pairs + NESTED_COLLISION_PAIRS:
        if first not in bodies or second not in bodies:
            raise ValueError(f"Missing collision body: {first}, {second}")
        UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel().AddTarget(bodies[second].GetPath())
    disable_gl165_body_collisions(bodies, disabled_collision_bodies)
    return prim


def spawn_gl165_no_arm_collisions(prim_path, cfg, translation=None, orientation=None):
    return spawn_gl165(prim_path, cfg, translation, orientation, disabled_collision_bodies=ARM_BODY_NAMES)


def spawn_gl165_no_shin_collisions(prim_path, cfg, translation=None, orientation=None):
    return spawn_gl165(prim_path, cfg, translation, orientation, disabled_collision_bodies=SHIN_BODY_NAMES)


def spawn_gl165_no_arm_or_shin_collisions(prim_path, cfg, translation=None, orientation=None):
    return spawn_gl165(prim_path, cfg, translation, orientation,
                       disabled_collision_bodies=ARM_BODY_NAMES + SHIN_BODY_NAMES)


def make_gl165_cfg(physics=DEFAULT_PHYSICS, *, arm_collisions_enabled=True,
                  shin_collisions_enabled=True) -> ArticulationCfg:
    # Called only when creating this task, so other tasks need no GL-165 files.
    if not physics.urdf.is_file():
        raise FileNotFoundError(physics.urdf)
    if "source_urdf_copy" in physics.parameters:
        raw_urdf = physics.directory / physics.parameters["source_urdf_copy"]
        if sha256(raw_urdf.read_bytes()).hexdigest() != physics.parameters["source_urdf_sha256"]:
            raise ValueError("The GL-165 URDF under data/ differs from the prepared physics profile.")
    joints = {
        j.get("name"): j.find("limit")
        for j in ET.parse(physics.urdf).getroot().findall("joint")
        if j.get("type") == "revolute"
    }
    nominal = physics.default_joint_pos
    if joints.keys() != nominal.keys():
        raise ValueError("GL-165 XML-derived URDF does not match the configured 29 active joints.")
    actuators = {}
    for group, (pattern, kp, kd, _) in JOINT_GROUPS.items():
        names = [name for name in joints if re.fullmatch(pattern, name)]
        actuators[group] = ImplicitActuatorCfg(
            joint_names_expr=names,
            stiffness=kp,
            damping=kd,
            armature={name: physics.parameters["joint_parameters"][name]["armature_kg_m2"] for name in names},
            effort_limit_sim={name: float(joints[name].get("effort")) for name in names},
            velocity_limit_sim={name: float(joints[name].get("velocity")) for name in names},
        )
    spawn = {
        (True, True): spawn_gl165,
        (False, True): spawn_gl165_no_arm_collisions,
        (True, False): spawn_gl165_no_shin_collisions,
        (False, False): spawn_gl165_no_arm_or_shin_collisions,
    }[arm_collisions_enabled, shin_collisions_enabled]
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            func=spawn,
            asset_path=str(physics.urdf),
            usd_dir=str(physics.directory / "usd"),
            usd_file_name="gl_165.usd",
            fix_base=False,
            root_link_name="base_link",
            # Keep the fixed head's individual masses, geometry and contact bodies.
            merge_fixed_joints=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
            activate_contact_sensors=True,
            collider_type="convex_hull",
            # Retain self-contact except the explicit mechanical mounting pairs.
            self_collision=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, physics.parameters["stand_height_m"] + .003),
            joint_pos=nominal,
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators=actuators,
    )
