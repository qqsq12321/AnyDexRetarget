#!/usr/bin/env python3
"""Generate standalone MuJoCo models from the repository-local Revo3 URDFs.

Adapted from ``assets/gaia_hand20/generate_mjcf.py``.  Differences for Revo3:

* Links may carry several visual meshes (e.g. aluminium shell + silicone pad);
  every visual is emitted with the colour of its URDF material.
* Sibling chains are emitted in alphabetical order of their child link, which
  is the order Pinocchio uses for the retarget qpos.  MuJoCo joint and
  actuator order therefore equals the retarget output order, so no qpos
  mapping is needed in ``example/output/sim/mujoco_output.py``.
* Massless fixed links (pads, taxels, fingertip frames) become geometry-only
  child bodies.

Usage:
    python assets/revo3_hand/generate_mjcf.py [--side right|left|both]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

MIN_INERTIA = 1e-7
NUM_ACTIVE_JOINTS = 21
DEFAULT_RGBA = "0.72 0.74 0.78 1"


def _vec(element: ET.Element | None, key: str, default: str) -> str:
    return default if element is None else element.get(key, default)


def _urdf_rpy_to_mjcf_quat(rpy: str) -> str:
    """Convert URDF fixed-axis roll/pitch/yaw to a MuJoCo wxyz quaternion."""
    roll, pitch, yaw = (float(value) for value in rpy.split())
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    quat = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )
    return " ".join(f"{value:.12g}" for value in quat)


def _is_zero_rpy(rpy: str) -> bool:
    return all(abs(float(v)) < 1e-12 for v in rpy.split())


def _is_zero_xyz(xyz: str) -> bool:
    return all(abs(float(v)) < 1e-12 for v in xyz.split())


def _safe_diaginertia(link: ET.Element) -> tuple[str, str]:
    inertial = link.find("inertial")
    if inertial is None:
        return "0.001", f"{MIN_INERTIA} {MIN_INERTIA} {MIN_INERTIA}"
    mass = max(float(inertial.find("mass").get("value", "0.001")), 1e-5)
    inertia = inertial.find("inertia")
    diagonal = [MIN_INERTIA] * 3
    if inertia is not None:
        diagonal = [max(float(inertia.get(name, "0")), MIN_INERTIA)
                    for name in ("ixx", "iyy", "izz")]
        # MuJoCo requires each principal moment not to exceed the sum of the
        # other two; rounded CAD values can marginally violate this.
        largest = max(range(3), key=diagonal.__getitem__)
        others = sum(diagonal) - diagonal[largest]
        diagonal[largest] = min(diagonal[largest], max(others * 0.999, MIN_INERTIA))
    return f"{mass:.12g}", " ".join(f"{value:.12g}" for value in diagonal)


def generate(side: str, root_dir: Path) -> Path:
    urdf_path = root_dir / f"revo3_{side}.urdf"
    urdf = ET.parse(urdf_path).getroot()
    links = {link.get("name"): link for link in urdf.findall("link")}
    joints = urdf.findall("joint")
    materials = {
        mat.get("name"): mat.find("color").get("rgba")
        for mat in urdf.findall("material")
        if mat.find("color") is not None
    }

    children: dict[str, list[ET.Element]] = {}
    for joint in joints:
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    for joint_list in children.values():
        joint_list.sort(key=lambda j: j.find("child").get("link"))

    base_link = f"{side}_hand_base_link"
    if base_link not in links:
        raise ValueError(f"Missing {base_link} in {urdf_path}")

    mj = ET.Element("mujoco", {"model": f"revo3_{side}"})
    ET.SubElement(mj, "compiler", {
        "angle": "radian", "meshdir": ".", "autolimits": "true",
        "inertiafromgeom": "false",
    })
    ET.SubElement(mj, "option", {
        "timestep": "0.002", "gravity": "0 0 0", "integrator": "implicitfast",
    })
    ET.SubElement(mj, "statistic", {"center": "0 0 0.1", "extent": "0.25"})
    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "1280"})
    ET.SubElement(visual, "quality", {"shadowsize": "4096"})

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", {"damping": "0.08", "armature": "0.0001", "limited": "true"})
    ET.SubElement(default, "geom", {
        "type": "mesh", "contype": "0", "conaffinity": "0", "group": "1", "density": "0",
    })
    ET.SubElement(default, "position", {"kp": "8", "kv": "0.3", "ctrllimited": "true"})

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", {
        "type": "skybox", "builtin": "gradient",
        "rgb1": "0.3 0.5 0.7", "rgb2": "0 0 0", "width": "512", "height": "3072",
    })
    ET.SubElement(asset, "texture", {
        "type": "2d", "name": "groundplane", "builtin": "checker", "mark": "edge",
        "rgb1": "0.2 0.3 0.4", "rgb2": "0.1 0.2 0.3", "markrgb": "0.8 0.8 0.8",
        "width": "300", "height": "300",
    })
    ET.SubElement(asset, "material", {
        "name": "groundplane", "texture": "groundplane",
        "texuniform": "true", "texrepeat": "5 5", "reflectance": "0.2",
    })

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "0 0 1.5", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(worldbody, "light", {"pos": "0.5 0.5 1", "dir": "-0.5 -0.5 -1"})
    ET.SubElement(worldbody, "geom", {
        "name": "floor", "pos": "0 0 -0.001", "size": "0 0 0.05",
        "type": "plane", "material": "groundplane",
    })

    active_joints: list[ET.Element] = []

    def emit_body(link_name: str, parent_xml: ET.Element, incoming_joint: ET.Element | None) -> None:
        attrs = {"name": link_name}
        if incoming_joint is not None:
            origin = incoming_joint.find("origin")
            xyz = _vec(origin, "xyz", "0 0 0")
            rpy = _vec(origin, "rpy", "0 0 0")
            if not _is_zero_xyz(xyz):
                attrs["pos"] = xyz
            if not _is_zero_rpy(rpy):
                attrs["quat"] = _urdf_rpy_to_mjcf_quat(rpy)
        body = ET.SubElement(parent_xml, "body", attrs)
        link = links[link_name]

        is_moving = incoming_joint is not None and incoming_joint.get("type") != "fixed"
        if is_moving or incoming_joint is None:
            inertial = link.find("inertial")
            inertial_origin = None if inertial is None else inertial.find("origin")
            mass, diaginertia = _safe_diaginertia(link)
            ET.SubElement(body, "inertial", {
                "pos": _vec(inertial_origin, "xyz", "0 0 0"),
                "mass": mass, "diaginertia": diaginertia,
            })
        if is_moving:
            limit = incoming_joint.find("limit")
            ET.SubElement(body, "joint", {
                "name": incoming_joint.get("name"),
                "type": "hinge",
                "axis": _vec(incoming_joint.find("axis"), "xyz", "0 0 1"),
                "range": f"{limit.get('lower')} {limit.get('upper')}",
            })
            active_joints.append(incoming_joint)

        for idx, vis in enumerate(link.findall("visual")):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            mesh_name = f"{link_name}_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mesh_name, "file": mesh.get("filename")})
            mat = vis.find("material")
            rgba = DEFAULT_RGBA if mat is None else materials.get(mat.get("name"), DEFAULT_RGBA)
            geom_attrs = {"name": f"{link_name}_visual_{idx}", "mesh": mesh_name, "rgba": rgba}
            vis_origin = vis.find("origin")
            xyz = _vec(vis_origin, "xyz", "0 0 0")
            rpy = _vec(vis_origin, "rpy", "0 0 0")
            if not _is_zero_xyz(xyz):
                geom_attrs["pos"] = xyz
            if not _is_zero_rpy(rpy):
                geom_attrs["quat"] = _urdf_rpy_to_mjcf_quat(rpy)
            ET.SubElement(body, "geom", geom_attrs)

        for joint in children.get(link_name, []):
            emit_body(joint.find("child").get("link"), body, joint)

    emit_body(base_link, worldbody, None)

    if len(active_joints) != NUM_ACTIVE_JOINTS:
        raise ValueError(f"Expected {NUM_ACTIVE_JOINTS} revolute joints, found {len(active_joints)}")

    actuator = ET.SubElement(mj, "actuator")
    for joint in active_joints:
        limit = joint.find("limit")
        ET.SubElement(actuator, "position", {
            "name": f"{joint.get('name')}_actuator",
            "joint": joint.get("name"),
            "ctrlrange": f"{limit.get('lower')} {limit.get('upper')}",
        })

    output = root_dir / f"revo3_{side}_mujoco.xml"
    tree = ET.ElementTree(mj)
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=("right", "left", "both"), default="both")
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parent
    sides = ("right", "left") if args.side == "both" else (args.side,)
    for side in sides:
        print(generate(side, root_dir))


if __name__ == "__main__":
    main()
