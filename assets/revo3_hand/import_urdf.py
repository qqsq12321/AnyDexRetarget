"""Import the Revo3 URDFs and visual meshes from BrainCoTech/brainco-description.

Usage (from the repository root):
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/BrainCoTech/brainco-description /tmp/brainco-description
    git -C /tmp/brainco-description sparse-checkout set revo3_system
    python assets/revo3_hand/import_urdf.py /tmp/brainco-description/revo3_system assets/revo3_hand
    python assets/revo3_hand/generate_mjcf.py
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

src_root = Path(sys.argv[1]).resolve()
dst_root = Path(sys.argv[2]).resolve()

for side in ("right", "left"):
    src_urdf = src_root / "urdf" / f"revo3_{side}.urdf"
    tree = ET.parse(src_urdf)
    root = tree.getroot()
    copied = 0
    for link in root.findall("link"):
        for col in link.findall("collision"):
            link.remove(col)
        for vis in list(link.findall("visual")):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            if fn.lower().endswith(".dae"):
                link.remove(vis)  # palm LED screen: COLLADA, unsupported by MuJoCo
                continue
            src_mesh = (src_urdf.parent / fn).resolve()
            dst_mesh = dst_root / "meshes" / side / src_mesh.name
            dst_mesh.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_mesh, dst_mesh)
            mesh.set("filename", f"meshes/{side}/{src_mesh.name}")
            copied += 1
    # Drop the texture-only material that pointed at the removed screen texture.
    for mat in root.iter("material"):
        tex = mat.find("texture")
        if tex is not None:
            mat.remove(tex)
    # Retargeting fingertip frames: 3 mm inside the distal end of each DIP
    # mesh, centred in the finger cross-section.  The left URDF mirrors y.
    sy = 1.0 if side == "right" else -1.0
    tips = {
        "thumb": (-0.0019, sy * 0.0312, 0.0),
        "index": (-0.0011, sy * 0.0017, 0.0272),
        "middle": (-0.0011, sy * 0.0006, 0.0272),
        "ring": (-0.0011, sy * -0.0003, 0.0272),
        "little": (-0.0011, sy * -0.0014, 0.0272),
    }
    for finger, xyz in tips.items():
        name = f"{side}_{finger}_retarget_tip"
        ET.SubElement(root, "link", {"name": name})
        joint = ET.SubElement(root, "joint", {"name": f"{name}_joint", "type": "fixed"})
        ET.SubElement(joint, "origin", {"xyz": " ".join(f"{v:g}" for v in xyz), "rpy": "0 0 0"})
        ET.SubElement(joint, "parent", {"link": f"{side}_{finger}_DIP_link"})
        ET.SubElement(joint, "child", {"link": name})
    ET.indent(tree, space="  ")
    out = dst_root / f"revo3_{side}.urdf"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    print(f"{side}: wrote {out.name}, {copied} visual meshes")
