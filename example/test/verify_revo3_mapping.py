#!/usr/bin/env python3
"""Verify the Revo3 assets, Pinocchio/MuJoCo ordering, FK and all configs.

Run from the repository root with the simulation environment activated:
    python example/test/verify_revo3_mapping.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "example"))

from anydexretarget import Retargeter
from output.real.drivers_revo3 import Revo3Error, Revo3Output, revo3_positions
from output.sim.mujoco_output import (
    ROBOT_HAND_CONFIGS,
    map_retarget_qpos,
    retarget_to_mujoco_target,
)

ASSETS = PROJECT_ROOT / "assets/revo3_hand"


def hand_keypoints(side: str, flexion: float) -> np.ndarray:
    """Produce a non-degenerate synthetic MediaPipe-format open/curl pose."""
    points = np.zeros((21, 3), dtype=np.float64)
    points[1:5] = [
        [0.0, 0.027, 0.028], [0.008, 0.043, 0.047],
        [0.016 + 0.015 * flexion, 0.051, 0.068 - 0.01 * flexion],
        [0.022 + 0.025 * flexion, 0.053, 0.085 - 0.03 * flexion],
    ]
    for start, y, z, lengths in (
        (5, 0.028, 0.065, (0.035, 0.024, 0.018)),
        (9, 0.008, 0.070, (0.039, 0.026, 0.019)),
        (13, -0.012, 0.066, (0.036, 0.025, 0.018)),
        (17, -0.031, 0.058, (0.028, 0.020, 0.016)),
    ):
        points[start] = [0.0, y, z]
        for segment, length in enumerate(lengths, 1):
            angle = flexion * (0.7 + 0.5 * segment)
            points[start + segment] = points[start + segment - 1] + [
                length * np.sin(angle), 0.0, length * np.cos(angle),
            ]
    if side == "left":
        points[:, 1] *= -1
    return points


def _joint_names(model) -> list[str]:
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        for joint_id in range(model.njnt)
    ]


def verify_side(side: str) -> None:
    hand_cfg = ROBOT_HAND_CONFIGS["revo3_hand"]
    config = PROJECT_ROOT / "example/config/adaptive/mediapipe/mediapipe_revo3_hand.yaml"
    optimizer = Retargeter.from_yaml(str(config), side).optimizer
    robot = optimizer.robot

    assert optimizer.num_joints == 21 and optimizer.num_opt_vars == 21
    assert not optimizer.has_mimic
    assert optimizer.neutral_qpos is not None and optimizer.neutral_qpos.shape == (21,)
    names = list(robot.dof_joint_names)
    assert len(names) == 21 and len(set(names)) == 21
    assert all(name.startswith(f"{side}_") for name in names)

    urdf = ASSETS / f"revo3_{side}.urdf"
    for mesh in ET.parse(urdf).findall(".//mesh"):
        path = Path(mesh.get("filename"))
        assert not path.is_absolute() and (urdf.parent / path).is_file(), path
    for name in optimizer.task_link_names + optimizer.link1_names + optimizer.link3_names + optimizer.link4_names:
        robot.get_link_index(name)

    mjcf = Path(hand_cfg["model_path"](side))
    for mesh in ET.parse(mjcf).findall("asset/mesh"):
        path = Path(mesh.get("file"))
        assert not path.is_absolute() and (mjcf.parent / path).is_file(), path

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    assert model.nq == model.nu == 21
    # The MJCF is generated in Pinocchio qpos order, so ctrl index == qpos index.
    assert _joint_names(model) == names
    assert [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(model.nu)] == [f"{n}_actuator" for n in names]

    # Identity qpos mapping: one-hot pulse must land on the same joint.
    for channel in range(21):
        pulse = np.zeros(21)
        pulse[channel] = 0.25
        np.testing.assert_allclose(map_retarget_qpos(pulse, hand_cfg, names), pulse)

    # FK agreement over neutral, single-joint and random poses.
    poses = [optimizer.neutral_qpos.copy()]
    rng = np.random.default_rng(6)
    for _ in range(6):
        poses.append(rng.uniform(optimizer.opt_lower_bounds, optimizer.opt_upper_bounds))
    link_names = [link.get("name") for link in ET.parse(urdf).findall("link")]
    max_position_error = max_rotation_error = 0.0
    for pose in poses:
        robot.compute_forward_kinematics(pose)
        data.qpos[:] = pose
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        for name in link_names:
            pin_pose = robot.get_link_pose(robot.get_link_index(name))
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert body_id >= 0, name
            position_error = np.linalg.norm(pin_pose[:3, 3] - data.xpos[body_id])
            rotation = pin_pose[:3, :3].T @ data.xmat[body_id].reshape(3, 3)
            rotation_error = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
            max_position_error = max(max_position_error, position_error)
            max_rotation_error = max(max_rotation_error, rotation_error)
    assert max_position_error < 1e-6, max_position_error
    assert max_rotation_error < 1e-5, max_rotation_error
    print(f"[{side}] assets, 21 joints, ordering and FK passed "
          f"(position={max_position_error:.3e} m, rotation={max_rotation_error:.3e} rad)")


def verify_configs() -> None:
    configs = sorted((PROJECT_ROOT / "example/config").glob("*/*/*_revo3_hand.yaml"))
    kinds = ("adaptive", "vector", "dexpilot")
    inputs = ("avp", "mediapipe", "noitom", "pico4", "pico_fah", "pico_umetrack", "quest3", "tachin")
    expected = {PROJECT_ROOT / f"example/config/{kind}/{source}/{source}_revo3_hand.yaml"
                for kind in kinds for source in inputs}
    assert set(configs) == expected, ("Missing configs", expected - set(configs),
                                     "Unexpected configs", set(configs) - expected)
    hand_cfg = ROBOT_HAND_CONFIGS["revo3_hand"]
    for side in ("right", "left"):
        for config in configs:
            retargeter = Retargeter.from_yaml(str(config), side)
            optimizer = retargeter.optimizer
            outputs = []
            for flexion in (0.0, 0.5, 1.0):
                keypoints = hand_keypoints(side, flexion)
                qpos = retargeter.retarget(keypoints)
                assert qpos.shape == (21,) and np.all(np.isfinite(qpos))
                assert np.all(qpos >= optimizer.opt_lower_bounds - 1e-6)
                assert np.all(qpos <= optimizer.opt_upper_bounds + 1e-6)
                outputs.append(qpos)
                target = retarget_to_mujoco_target(
                    {f"{side}_fingers": keypoints}, side, retargeter, hand_cfg, 21,
                )
                assert target.shape == (21,) and np.all(np.isfinite(target))
            assert np.linalg.norm(outputs[-1] - outputs[0]) > 0.01, config
        print(f"[{side}] all {len(configs)} configs solved open/curl inputs")


def verify_real_mapping() -> None:
    """URDF/Pinocchio joints -> bc-revo3-sdk logical joints (rad -> deg)."""
    expected_sdk = {
        "little_MPR": 0, "little_MCP": 1, "little_PIP": 2, "little_DIP": 3,
        "ring_MPR": 4, "ring_MCP": 5, "ring_PIP": 6, "ring_DIP": 7,
        "middle_MPR": 8, "middle_MCP": 9, "middle_PIP": 10, "middle_DIP": 11,
        "index_MPR": 12, "index_MCP": 13, "index_PIP": 14, "index_DIP": 15,
        "thumb_MCP": 16, "thumb_PIP": 17, "thumb_DIP": 18,
        "thumb_CMP": 19, "thumb_CMR": 20,
    }
    for side in ("right", "left"):
        config = PROJECT_ROOT / "example/config/adaptive/mediapipe/mediapipe_revo3_hand.yaml"
        optimizer = Retargeter.from_yaml(str(config), side).optimizer
        names = list(optimizer.robot.dof_joint_names)
        qpos = np.linspace(-0.3, 0.6, 21)
        degrees = revo3_positions(qpos, names)
        for name, value in zip(names, qpos):
            suffix = name.removeprefix(f"{side}_").removesuffix("_joint")
            assert abs(degrees[expected_sdk[suffix]] - np.degrees(value)) < 1e-9, name
        output = Revo3Output(side, dry_run=True)
        output.send(qpos, names)
        assert output._target_deg == degrees
        output.close()
    for bad_q, bad_names in (
        (np.zeros(20), ["x"] * 20),
        (np.full(21, np.nan), ["x"] * 21),
        (np.zeros(21), ["unknown_joint"] * 21),
    ):
        try:
            revo3_positions(bad_q, bad_names)
        except Revo3Error:
            pass
        else:
            raise AssertionError("invalid Revo3 target was accepted")
    print("Revo3 real-hand mapping passed")


def main() -> None:
    for side in ("right", "left"):
        verify_side(side)
    verify_configs()
    verify_real_mapping()
    print("Revo3 verification PASSED")


if __name__ == "__main__":
    main()
