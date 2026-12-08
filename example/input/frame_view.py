"""MuJoCo viewer for recorded hand joints in the camera or the room frame.

The teleop inputs (``pico_fah``, ``pico_umetrack``) deliberately subtract the wrist before
retargeting, so they cannot show where a hand *is*; this reads the raw recordings instead and
draws every joint where it actually was, either in the left-camera frame or in the headset's
OpenXR local (room) frame.

    python example/input/frame_view.py --source fah --session ~/yisheng/FAH/data/pico_sessions/<name> --frame world
    python example/input/frame_view.py --source pico --file <session>/pico_hands.jsonl --frame world
    python example/input/frame_view.py --source fah --session <name> --render world.mp4 --seconds 10

Sources
    fah   ``predictions.jsonl`` (21 joints, left-camera metres). A room view needs the session
          directory, which carries the camera extrinsic (``calibration_session.json``) and the
          per-frame head pose (``pico_hands_processed.jsonl``).
    pico  ``pico_hands.jsonl`` from the camera Probe (26 OpenXR joints already in the room
          frame, with ``view_in_local`` beside them).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

FAH_BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
             (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))
# OpenXR hand joints: palm, wrist, then thumb..pinky metacarpal/proximal/distal/tip
XR_BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (8, 9), (9, 10),
            (1, 11), (11, 12), (12, 13), (13, 14), (14, 15), (1, 16), (16, 17), (17, 18), (18, 19),
            (19, 20), (1, 21), (21, 22), (22, 23), (23, 24), (24, 25))
# camera frame (x right, y down, z forward) -> MuJoCo z-up; room frame (x right, y up, z back) -> same
CAMERA_TO_WORLD = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
ROOM_TO_WORLD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
SKIN = "0.93 0.72 0.60 1"


def quat_matrix(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_z(direction):
    d = np.asarray(direction, np.float64)
    c = float(d[2] / np.linalg.norm(d))
    if c > 1 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if c < -1 + 1e-9:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross([0.0, 0.0, 1.0], d)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(c)
    return np.concatenate(([np.cos(angle / 2)], axis * np.sin(angle / 2)))


def model_xml(joints, bones, floor_z):
    """No physics: one mocap sphere per joint and one mocap capsule per bone, on a blue checker floor."""
    bodies = [f'<body name="j{i}" mocap="true"><geom type="sphere" size=".0065" rgba="{SKIN}"/></body>'
              for i in range(joints)]
    bodies += [f'<body name="b{i}" mocap="true"><geom name="g{i}" type="capsule" size=".0045 .5" '
               f'rgba="{SKIN}"/></body>' for i in range(len(bones))]
    return ('<mujoco model="hand_frames"><compiler angle="degree"/>'
            '<asset><texture name="skybox" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" '
            'width="512" height="3072"/><texture name="checker" type="2d" builtin="checker" '
            'rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="300" height="300"/>'
            '<material name="checker" texture="checker" texrepeat="8 8" texuniform="false"/></asset>'
            '<visual><global offwidth="1280" offheight="720"/><headlight ambient=".5 .5 .5"/></visual>'
            '<worldbody><light pos="1 2 3" dir="-1 -2 -3" diffuse=".7 .7 .7"/>'
            f'<geom name="floor" type="plane" size="8 8 .1" pos="0 0 {floor_z}" material="checker"/>'
            + "".join(bodies) + "</worldbody></mujoco>")


class Hands:
    """Up to two hands (``[left, right]``) of one frame, drawn as spheres and capsules."""

    def __init__(self, bones, window=True, floor_z=-0.8):
        import mujoco

        self._mj, self.bones = mujoco, bones
        self.joints = len(bones[0]) and max(max(b) for b in bones) + 1
        self.model = mujoco.MjModel.from_xml_string(model_xml(self.joints, bones, floor_z))
        self.data = mujoco.MjData(self.model)
        self.data.mocap_pos[:] = (0, 0, 100)
        mocap = lambda name: int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)])
        geom = lambda name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        self._jbody = [[mocap(f"j{i}") for i in range(self.joints)]]
        self._bbody = [[mocap(f"b{i}") for i in range(len(bones))]]
        self._bgeom = [[geom(f"g{i}") for i in range(len(bones))]]
        self.viewer = None
        if window:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.azimuth, self.viewer.cam.elevation, self.viewer.cam.distance = 145.0, -18.0, 0.55
            self._looked = False

    def update(self, points):
        """points: one (N,3) array in MuJoCo world coordinates, or None for no hand."""
        if points is None:
            self.data.mocap_pos[self._jbody[0]] = (0, 0, 100)
            for b in range(len(self.bones)):
                self.data.mocap_pos[self._bbody[0][b]] = (0, 0, 100)
                self.model.geom_size[self._bgeom[0][b]][:2] = (0.0045, 1e-6)
        else:
            self.data.mocap_pos[self._jbody[0]] = points
            for b, (i, j) in enumerate(self.bones):
                a, c = points[i], points[j]
                length = float(np.linalg.norm(c - a))
                self.data.mocap_pos[self._bbody[0][b]] = (a + c) / 2
                if length > 1e-6:
                    self.data.mocap_quat[self._bbody[0][b]] = quat_z(c - a)
                self.model.geom_size[self._bgeom[0][b]][:2] = (0.0045, max(length / 2, 1e-6))
        self._mj.mj_kinematics(self.model, self.data)
        if self.viewer is None:
            return True
        if points is not None and not self._looked:
            self.viewer.cam.lookat[:] = points.mean(0)
            self._looked = True
        self.viewer.sync()
        return bool(self.viewer.is_running())

    def close(self):
        if self.viewer is not None:
            viewer, self.viewer = self.viewer, None
            viewer.close()
            time.sleep(0.3)


# ── loaders: each yields {"t": seconds, "points": (N,3) left-camera, "room": (N,3) or None} ──────────

def _fah_camera(session: Path):
    """Left camera pose in the device frame, from the session's calibration (static for the whole run)."""
    directory = session if session.is_dir() else session.parent
    path = directory / "calibration_session.json"
    if path.is_file():
        cameras = json.loads(path.read_text()).get("sdk_metadata", {}).get("cameras", [])
    else:  # a live pico-camera run writes stream_metadata.json instead
        metadata = directory / "stream_metadata.json"
        if not metadata.is_file():
            raise SystemExit(f"no calibration in {directory}: the room frame needs the camera extrinsic")
        cameras = (json.loads(metadata.read_text()).get("calibration") or {}).get("cameras", [])
    left = next((c for c in cameras if c.get("eye") == "left"), None)
    if left is None:
        raise SystemExit(f"no left camera in {path}")
    return quat_matrix(left["orientation_xyzw"]), np.asarray(left["position_m"], np.float64)


def load_fah(session: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    if session.is_dir():
        candidates = [session / "predictions.jsonl"] + sorted(session.glob("*/predictions.jsonl"))
        predictions = next((path for path in candidates if path.is_file()), candidates[0])
    else:
        predictions = session
    session_dir = predictions.parent.parent if predictions.parent.name.endswith("_offline") else predictions.parent
    rows = [json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
    calibration = session_dir / "calibration_session.json"
    camera = None
    if calibration.is_file():
        cameras = json.loads(calibration.read_text()).get("sdk_metadata", {}).get("cameras", [])
        left = next((c for c in cameras if c.get("eye") == "left"), None)
        if left:
            camera = (quat_matrix(left["orientation_xyzw"]), np.asarray(left["position_m"], np.float64))
    heads = {}
    for name in ("pico_hands_processed.jsonl", "pico_hands.jsonl"):
        path = session_dir / name
        if path.is_file():
            for line in path.read_text().splitlines():
                record = json.loads(line) if line.strip() else None
                view = (record or {}).get("view_in_local") or {}
                if view.get("position_m") and view.get("orientation_xyzw"):
                    heads[record["capture_timestamp_ns"]] = np.array(list(view["position_m"]) + list(view["orientation_xyzw"]))
            break
    stamps = np.array(sorted(heads))
    frames = []
    for row in rows:
        hands = row.get("hands") or []
        if not hands:
            frames.append(dict(t=row["capture_timestamp_ns"] * 1e-9, points=None, room=None))
            continue
        points = np.asarray(max(hands, key=lambda h: float(h.get("score") or 0))["joints3d"], np.float64)
        room = None
        if camera is not None and len(stamps):
            rotation, position = camera
            pose = heads[int(stamps[int(np.argmin(np.abs(stamps - row["capture_timestamp_ns"])))])]
            room = (points @ rotation.T + position) @ quat_matrix(pose[3:]).T + pose[:3]
        frames.append(dict(t=row["capture_timestamp_ns"] * 1e-9, points=points, room=room))
    return frames, list(FAH_BONES)


def load_pico(path: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    frames = []
    for line in Path(path).read_text().splitlines():
        record = json.loads(line) if line.strip() else None
        if not record:
            continue
        view = record.get("view_in_local") or {}
        room = None
        hand = (record.get("hands") or {})
        side = next((hand[k] for k in ("right", "left") if hand.get(k) and hand[k].get("is_active")), None)
        if side:
            room = np.asarray([j["position_m"] for j in side["joints"]], np.float64)
        frames.append(dict(t=record["capture_timestamp_ns"] * 1e-9, points=None, room=room,
                           head=view.get("position_m")))
    return frames, list(XR_BONES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("fah", "pico"), required=True)
    parser.add_argument("--session", type=Path, help="fah: session directory (or its predictions.jsonl)")
    parser.add_argument("--file", type=Path, help="pico: pico_hands.jsonl")
    parser.add_argument("--frame", choices=("camera", "world"), default="world",
                        help="camera: left-camera frame; world: the headset's OpenXR local frame")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds of source; 0: whole clip")
    parser.add_argument("--render", type=Path, help="write an MP4 instead of opening a window")
    parser.add_argument("--single", type=Path, help="write one offscreen PNG (first frame with a hand) and exit")
    parser.add_argument("--follow", action="store_true",
                        help="fah only: tail a live session's predictions.jsonl and draw frames as they arrive")
    args = parser.parse_args()

    if args.source == "fah":
        if args.session is None:
            parser.error("--source fah needs --session")
        frames, bones = load_fah(args.session)
    else:
        if args.file is None:
            parser.error("--source pico needs --file")
        frames, bones = load_pico(args.file)
    if not frames:
        raise SystemExit("no frames in the recording")

    if args.follow:  # a live stream carries its pose per frame; there is nothing to pre-validate
        to_world = ROOM_TO_WORLD if args.frame == "world" else CAMERA_TO_WORLD
    elif args.frame == "world":
        if args.source == "pico":
            to_world = ROOM_TO_WORLD
        elif frames[0]["room"] is not None:
            to_world = ROOM_TO_WORLD
        else:
            raise SystemExit("world view needs the session's camera extrinsic and head poses; "
                             "pass a session directory, or use --frame camera")
    else:
        if args.source == "pico":
            raise SystemExit("pico_hands.jsonl is recorded in the room frame; only --frame world is meaningful")
        to_world = CAMERA_TO_WORLD

    if args.follow:
        if args.source != "fah":
            parser.error("--follow needs --source fah")
        predictions = args.session / "predictions.jsonl" if args.session.is_dir() else args.session
        view = Hands(window=True, bones=bones, floor_z=-1.2)
        try:
            offset, seen, last = 0, 0, time.monotonic()
            print(f"following {predictions} ({args.frame} frame); close the window to stop", flush=True)
            while view.viewer is not None and view.viewer.is_running():
                if predictions.is_file():
                    with predictions.open("r") as stream:  # read the new bytes, keep any partial line for next time
                        stream.seek(offset)
                        chunk = stream.read()
                    complete = chunk.split("\n")[:-1]
                    offset += sum(len(line) + 1 for line in complete)
                    for line in complete:
                        if True:
                            record = json.loads(line) if line.strip() else None
                            if not record:
                                continue
                            pose = record.get("head_pose")
                            hands = record.get("hands") or []
                            points = (np.asarray(max(hands, key=lambda h: float(h.get("score") or 0))["joints3d"], np.float64)
                                      if hands else None)
                            if args.frame == "world":
                                if points is None or pose is None:
                                    points = None
                                else:
                                    rotation, position = _fah_camera(args.session)
                                    points = (points @ rotation.T + position) @ quat_matrix(np.asarray(pose)[3:]).T + np.asarray(pose)[:3]
                            if not view.update(None if points is None else points @ (ROOM_TO_WORLD if args.frame == "world" else CAMERA_TO_WORLD).T):
                                return 0
                            seen += 1
                            if seen % 120 == 0:
                                print(f"frames={seen}", flush=True)
                time.sleep(0.03)
        finally:
            view.close()
        return 0

    hands = Hands(window=args.render is None and args.single is None, bones=bones,
                  floor_z=-1.2 if args.frame == "world" else -0.8)
    writer = None
    try:
        if args.single is not None:
            import mujoco

            for record in frames:
                points = record["room"] if args.frame == "world" else record["points"]
                if points is not None:
                    hands.update(points @ to_world.T)
                    renderer = mujoco.Renderer(hands.model, 480, 640)
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = (points @ to_world.T).mean(0)
                    camera.distance, camera.azimuth, camera.elevation = 0.45, 145.0, -18.0
                    renderer.update_scene(hands.data, camera=camera)
                    import cv2

                    cv2.imwrite(str(args.single), renderer.render()[:, :, ::-1])
                    print(f"wrote {args.single}")
                    return 0
            raise SystemExit("no frame with a hand")
        rate = 1.0 / max(np.median(np.diff([f["t"] for f in frames])), 1e-3)
        elapsed = 0.0
        previous = frames[0]["t"]
        for index, record in enumerate(frames):
            points = record["room"] if args.frame == "world" else record["points"]
            if not hands.update(None if points is None else points @ to_world.T):
                print("window closed")
                break
            delay = max(record["t"] - previous, 0.0)
            previous = record["t"]
            elapsed += delay
            if elapsed >= args.seconds > 0:
                break
            if args.render is not None:
                import mujoco

                if writer is None:
                    import cv2

                    renderer = mujoco.Renderer(hands.model, 480, 640)
                    camera = mujoco.MjvCamera()
                    if points is not None:
                        camera.lookat[:] = (points @ to_world.T).mean(0)
                    camera.distance, camera.azimuth, camera.elevation = 0.45, 145.0, -18.0
                    writer = (renderer, camera, cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"),
                                                                rate, (640, 480)))
                renderer, camera, video = writer
                if points is not None:
                    camera.lookat[:] = (points @ to_world.T).mean(0)
                renderer.update_scene(hands.data, camera=camera)
                video.write(renderer.render()[:, :, ::-1])
            elif args.render is None:
                time.sleep(max(0.0, delay))
            if index % 120 == 0:
                print(f"frame={index} hand={'yes' if points is not None else 'no'} t={record['t']:.1f}s", flush=True)
    finally:
        if writer is not None:
            writer[2].release()
        hands.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
