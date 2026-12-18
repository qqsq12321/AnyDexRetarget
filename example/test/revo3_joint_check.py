"""Revo3 per-joint direction check against the retargeting model.

For each SDK joint J0..J20 this tool moves ONLY that joint by a small angle,
holds, and returns, while printing what the URDF model predicts (fingertip
moves toward the palm / thumb side, ...).  Compare the real hand with the
prediction to confirm joint mapping and sign before running teleoperation.

Read-only unless --run is given:

    python test/revo3_joint_check.py --hand left --port /dev/ttyUSB0            # print plan + state only
    python test/revo3_joint_check.py --hand left --port /dev/ttyUSB0 --run      # move joints one by one
    python test/revo3_joint_check.py --hand left --port /dev/ttyUSB0 --run --joints 12,13,16
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, EXAMPLE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from output.real.drivers_revo3 import (  # noqa: E402
    DEFAULT_SLAVE_ID,
    REVO3_SDK_JOINT_SUFFIXES,
    _load_sdk,
    _side_name,
)

SDK_NAMES = [
    "little Abd", "little MCP", "little PIP", "little DIP",
    "ring Abd", "ring MCP", "ring PIP", "ring DIP",
    "middle Abd", "middle MCP", "middle PIP", "middle DIP",
    "index Abd", "index MCP", "index PIP", "index DIP",
    "thumb CMC Flex", "thumb MCP", "thumb IP", "thumb CMC Abd", "thumb CMC Rotation",
]


def predicted_motion(side: str, sdk_joint: int, delta_deg: float) -> str:
    """Describe the fingertip motion the URDF predicts for one joint step."""
    model = pin.buildModelFromUrdf(str(PROJECT_ROOT / "assets" / "revo3_hand" / f"revo3_{side}.urdf"))
    data = model.createData()
    suffix = REVO3_SDK_JOINT_SUFFIXES[sdk_joint]
    finger = suffix.split("_")[0]
    tip = model.getFrameId(f"{side}_{finger}_retarget_tip")
    thumb_tip = model.getFrameId(f"{side}_thumb_retarget_tip")

    q0 = pin.neutral(model)
    pin.framesForwardKinematics(model, data, q0)
    p0 = data.oMf[tip].translation.copy()
    thumb_y = data.oMf[thumb_tip].translation[1]
    q1 = q0.copy()
    q1[model.idx_qs[model.getJointId(f"{side}_{suffix}")]] = np.radians(delta_deg)
    pin.framesForwardKinematics(model, data, q1)
    d = (data.oMf[tip].translation - p0) * 1000.0  # mm, hand base frame

    # Base frame: +z along the fingers, +x toward the palm side (flexion),
    # +y toward the thumb for the right hand and away from it for the left.
    toward_thumb = d[1] * np.sign(thumb_y)
    parts = []
    if abs(d[0]) > 2:
        parts.append(f"{'toward palm' if d[0] > 0 else 'toward back of hand'} {abs(d[0]):.0f} mm")
    if abs(toward_thumb) > 2:
        parts.append(f"{'toward thumb side' if toward_thumb > 0 else 'toward little-finger side'} {abs(toward_thumb):.0f} mm")
    if abs(d[2]) > 2:
        parts.append(f"{'toward fingertips' if d[2] > 0 else 'toward wrist'} {abs(d[2]):.0f} mm")
    return f"{finger} tip moves " + (", ".join(parts) if parts else "< 2 mm")


async def run(args) -> None:
    sdk = _load_sdk()
    manager = sdk.Manager()
    hand = None
    try:
        slave_id = args.slave_id if args.slave_id is not None else DEFAULT_SLAVE_ID[args.hand]
        hand = await manager.connect_auto(port=args.port, slave_id=slave_id)
        side = _side_name(hand.device_info.hand_side)
        print(f"Connected: {side} hand, slave_id={hand.slave_id}, sn={hand.device_info.serial_number}")
        if side != args.hand:
            raise RuntimeError(f"Device is a {side} hand but --hand {args.hand} was given")
        config = await hand.config.snapshot()
        lo = np.asarray(config.joint_min_position_deg)
        hi = np.asarray(config.joint_max_position_deg)
        health = await hand.health.snapshot()
        faults = [j for j, c in enumerate(health.motor_fault_codes) if c & 0x37]
        if faults or health.faulted_motor_count or health.error_code:
            raise RuntimeError(f"Health check failed: faults={faults}, error_code={health.error_code}")
        start = np.asarray((await hand.state.snapshot()).positions_deg, dtype=float)
        print("Start positions (deg):", np.round(start, 1).tolist())

        joints = range(21) if args.joints is None else args.joints
        for j in joints:
            # Step away from the nearer limit so the move always fits in range.
            delta = args.angle if start[j] + args.angle <= hi[j] else -args.angle
            target = float(np.clip(start[j] + delta, lo[j], hi[j]))
            prediction = predicted_motion(args.hand, j, target - start[j])
            print(f"\nJ{j:<2d} {SDK_NAMES[j]:<20s} {start[j]:+6.1f} -> {target:+6.1f} deg | model: {prediction}")
            if not args.run:
                continue
            if args.step:
                input("    press Enter to move this joint ...")
            motion = await hand.motion.move_joint(j, target, duration=args.duration)
            await motion.wait(timeout=args.duration + 5.0)
            reached = (await hand.state.snapshot()).positions_deg[j]
            print(f"    reached {reached:+6.1f} deg; holding {args.hold:.1f} s - compare with the model prediction")
            await asyncio.sleep(args.hold)
            motion = await hand.motion.move_joint(j, float(start[j]), duration=args.duration)
            await motion.wait(timeout=args.duration + 5.0)
        if not args.run:
            print("\nRead-only: pass --run to move the joints.")
    finally:
        if hand is not None:
            await hand.close()
        await manager.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand", required=True, choices=["left", "right"])
    parser.add_argument("--port", default=None, help="Serial port, e.g. /dev/ttyUSB0 (default: auto)")
    parser.add_argument("--slave-id", type=lambda x: int(x, 0), default=None,
                        help="Slave id (default: 126 left, 127 right)")
    parser.add_argument("--joints", type=lambda s: [int(v) for v in s.split(",")], default=None,
                        help="Comma-separated SDK joint indices (default: all 21)")
    parser.add_argument("--angle", type=float, default=15.0, help="Step size in degrees (default: 15)")
    parser.add_argument("--duration", type=float, default=1.0, help="Seconds per move (default: 1.0)")
    parser.add_argument("--hold", type=float, default=1.5, help="Seconds to hold each step (default: 1.5)")
    parser.add_argument("--step", action="store_true", help="Wait for Enter before each joint")
    parser.add_argument("--run", action="store_true", help="Actually move the hardware")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
