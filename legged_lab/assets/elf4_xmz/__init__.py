"""ELF4 XMZ V2.1 articulation and manufacturer-specific controller values."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Usd, UsdPhysics

from legged_lab.assets.collision import disable_body_collisions

PROJECT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(__file__).resolve().parent
URDF = PROJECT / "bxi_XMZ_elf4_urdf_V2.1_20261126" / "bxi_XMZ_elf4_urdf/urdf/bxi_XMZ_elf4_urdf.urdf"
MODEL = json.loads((MODEL_DIR / "config.json").read_text())
MOUNTING_PAIRS = json.loads((MODEL_DIR / "standing_geometry.json").read_text())["collision_exclusions"]


@configclass
class XmzUrdfCfg(sim_utils.UrdfFileCfg):
    mounting_pairs: list = []


@clone
def spawn_xmz(prim_path, cfg, translation=None, orientation=None, *, disabled_collision_bodies=(), **kwargs):
    prim = sim_utils.spawn_from_urdf(prim_path, cfg, translation, orientation, **kwargs)
    bodies = {body.GetName(): body for body in Usd.PrimRange(prim) if body.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = ET.parse(cfg.asset_path).getroot().findall("joint")
    adjacent = [(joint.find("parent").get("link"), joint.find("child").get("link"))
                for joint in joints if not (cfg.merge_fixed_joints and joint.get("type") == "fixed")]
    for first, second in adjacent + cfg.mounting_pairs:
        UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel().AddTarget(bodies[second].GetPath())
    disable_body_collisions(bodies, disabled_collision_bodies)
    return prim


def make_xmz_cfg():
    control = MODEL["joint_control"]
    return ArticulationCfg(
        spawn=XmzUrdfCfg(
            func=spawn_xmz,
            mounting_pairs=MOUNTING_PAIRS,
            asset_path=str(URDF),
            usd_dir=str(PROJECT / "logs" / "xmz_asset_cache"),
            usd_file_name="elf4_xmz_v21.usd",
            root_link_name="torso_link",
            fix_base=False,
            merge_fixed_joints=False,
            self_collision=True,
            activate_contact_sensors=True,
            collider_type="convex_hull",
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(MODEL["root_pos"]), joint_pos=MODEL["default_joint_pos"].copy(), joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators={"body": ImplicitActuatorCfg(
            joint_names_expr=list(control),
            stiffness={name: params["stiffness"] for name, params in control.items()},
            damping={name: params["damping"] for name, params in control.items()},
            armature={name: params["armature"] for name, params in control.items()},
            effort_limit_sim={name: params["effort_limit"] for name, params in control.items()},
            velocity_limit_sim={name: params["velocity_limit"] for name, params in control.items()},
        )},
    )
