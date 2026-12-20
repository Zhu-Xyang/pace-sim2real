"""Prepare T800 Pro sweep assets from a local model and the SDK stand gains."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "assets_robot/t800pro"
DEFAULT_SOURCE = OUTPUT / "original"
DEFAULT_STAND = OUTPUT / "pd_stand.yaml"
# Numeric SDK indices include a gap for the seven left-hand joints.
BODY = (*range(12), *range(13, 18), *range(27, 32))
WRISTS = (18, 19, 32, 33)


def remove_palms_and_fingers(model):
    """22-DoF only. Keep both wrist frames fixed and preserve wrist pitch inertia.

    The SDK represents the palm as the wrist-roll body. It does not split out
    the bare mounting plate. Approximate it as a fixed frame with no payload.
    """
    for side in ("L", "R"):
        palm = f"LINK_WRIST_ROLL_{side}"
        root = model.find(f"link[@name='{palm}']")
        wrist = model.find(f"joint/child[@link='{palm}']/..")
        if root is None or wrist is None or wrist.get("type") != "fixed":
            raise ValueError(f"Expected fixed wrist frame {palm}")
        fingers = []
        pending = [palm]
        while pending:
            parent = pending.pop()
            for joint in model.findall(f"joint/parent[@link='{parent}']/.."):
                child = joint.find("child").get("link")
                if joint.get("type") != "fixed" or not child.startswith(("LINK_THUMB_", "LINK_INDEX_", "LINK_MIDDLE_")):
                    raise ValueError(f"Unexpected hand descendant {child}")
                fingers.append((joint, model.find(f"link[@name='{child}']")))
                pending.append(child)
        if len(fingers) != 7:
            raise ValueError(f"Expected seven finger joints under {palm}")
        for joint, link in fingers:
            model.remove(joint)
            model.remove(link)
        for node in list(root):
            if node.tag in ("visual", "collision", "inertial"):
                root.remove(node)


def prepare(source=DEFAULT_SOURCE, stand_file=DEFAULT_STAND, output=OUTPUT):
    robot = ET.parse(source / "urdf/serial_t800pro.urdf").getroot()
    moving = [j for j in robot.findall("joint") if j.get("type") != "fixed"]
    if (robot.get("name") != "t800pro" or len(moving) != 43
            or sorted(j.get("name")[:4] for j in moving) != [f"J{i:02d}_" for i in range(43)]
            or any(j.get("type") != "revolute" for j in moving)):
        raise ValueError("Expected the SDK serial T800 Pro with J00..J42")
    names = sorted(j.get("name") for j in moving)
    links = ET.parse(source / "xml/serial_links.xml")
    armature = {j.get("name"): float(j.get("armature")) for j in links.iter("joint")}
    stand = yaml.safe_load(stand_file.read_text())
    # Body groups in SDK order: legs L/R, torso, arm L, hand L, arm R, hand R, head.
    pd = {}
    for group, start, count in ((0, 0, 6), (1, 6, 6), (3, 13, 7), (5, 27, 7)):
        for i, kp, kd in zip(range(start, start + count), stand["stiffness"][group],
                             stand["damping"][group], strict=True):
            pd[names[i]] = {"kp": float(kp), "kd": float(kd)}
    motors = {names[i]: {"armature": armature[names[i]], **pd[names[i]]} for i in (*BODY, *WRISTS)}

    # The SDK URDF's DAE paths are relative to the robot directory. Use its
    # co-located MJCF OBJ geometry (same link frame, metres) for Isaac and trimesh.
    # Some OBJ files reference missing Blender material libraries.
    meshes = output / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    copied = set()
    digest = hashlib.sha256()
    for mesh in robot.iter("mesh"):
        filename = Path(mesh.attrib["filename"]).with_suffix(".obj").name
        mesh.set("filename", "../meshes/" + filename)
        if filename in copied:
            continue
        content = (source / "meshes" / filename).read_bytes()
        if b"\nv " not in content or b"\nf " not in content:
            raise ValueError(f"Invalid mesh or Git LFS pointer: {filename}")
        geometry = b"".join(line for line in content.splitlines(True)
                            if not line.startswith((b"mtllib ", b"usemtl ")))
        (meshes / filename).write_bytes(geometry)
        digest.update(geometry)
        copied.add(filename)

    (output / "urdf").mkdir(exist_ok=True)
    for indices in (BODY, (*BODY, *WRISTS)):
        model = deepcopy(robot)
        active = {names[i] for i in indices}
        for joint in model.findall("joint"):
            if joint.get("name") not in active:
                joint.set("type", "fixed")
        # Include mesh changes in Isaac Lab's URDF cache key.
        model.append(ET.Comment("meshes sha256 " + digest.hexdigest()))
        target = output / "urdf" / f"serial_t800pro_pace_{len(indices)}dof.urdf"
        ET.ElementTree(model).write(target, encoding="utf-8", xml_declaration=True)
        mass = sum(float(m.get("value")) for m in model.findall("link/inertial/mass"))
        print(f"{target}: {len(active)} DoF, {mass:.7f} kg, {len(copied)} meshes")
        if indices == BODY:
            remove_palms_and_fingers(model)
            bare = target.with_name("serial_t800pro_pace_22dof_no_hands.urdf")
            ET.ElementTree(model).write(bare, encoding="utf-8", xml_declaration=True)
            bare_mass = sum(float(m.get("value")) for m in model.findall("link/inertial/mass"))
            print(f"{bare}: {len(active)} DoF, {bare_mass:.7f} kg, removed {(mass-bare_mass)/2:.7f} kg/side")
    (output / "motors.json").write_text(json.dumps(motors, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Directory with urdf, xml and meshes")
    parser.add_argument("--stand", type=Path, default=DEFAULT_STAND, help="T800 Pro pd_stand/robot.yaml")
    args = parser.parse_args()
    prepare(args.source, args.stand)
