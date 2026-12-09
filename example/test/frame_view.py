"""MuJoCo viewer for recorded hand joints in the camera or the room frame.

The teleop inputs (``pico_fah``, ``pico_umetrack``) deliberately subtract the wrist before
retargeting, so they cannot show where a hand *is*; this reads the raw recordings instead and
draws every joint where it actually was, either in the left-camera frame or in the headset's
OpenXR local (room) frame.

    # live: starts pico-camera live headless (recording the head pose) and follows it - one command, one window
    python example/test/frame_view.py --source fah --live --backbone l --frame world

    # recordings
    python example/test/frame_view.py --source fah --session ~/yisheng/FAH/data/pico_sessions/<name> --frame world
    python example/test/frame_view.py --source pico --file <session>/pico_hands.jsonl --frame world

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
import signal
import subprocess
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


def model_xml(joints, bones, floor_z, slots=2):
    """No physics: one mocap sphere per joint and one mocap capsule per bone, on a blue checker floor."""
    bodies = [f'<body name="j{h}_{i}" mocap="true"><geom type="sphere" size=".0065" rgba="{SKIN}"/></body>'
              for h in range(slots) for i in range(joints)]
    bodies += [f'<body name="b{h}_{i}" mocap="true"><geom name="g{h}_{i}" type="capsule" size=".0045 .5" '
               f'rgba="{SKIN}"/></body>' for h in range(slots) for i in range(len(bones))]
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
        self._jbody = [[mocap(f"j{h}_{i}") for i in range(self.joints)] for h in range(2)]
        self._bbody = [[mocap(f"b{h}_{i}") for i in range(len(bones))] for h in range(2)]
        self._bgeom = [[geom(f"g{h}_{i}") for i in range(len(bones))] for h in range(2)]
        self.viewer = None
        if window:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.azimuth, self.viewer.cam.elevation, self.viewer.cam.distance = 145.0, -18.0, 0.55
            self._looked = False

    def update(self, hands):
        """hands: one (N,3) array or a ``[left, right]`` list of arrays (None = no hand), in MuJoCo world coordinates."""
        if hands is None or isinstance(hands, np.ndarray):
            hands = [hands]
        hands = list(hands) + [None] * (2 - len(hands))
        for h, points in enumerate(hands[:2]):
            if points is None:
                self.data.mocap_pos[self._jbody[h]] = (0, 0, 100)
                for b in range(len(self.bones)):
                    self.data.mocap_pos[self._bbody[h][b]] = (0, 0, 100)
                    self.model.geom_size[self._bgeom[h][b]][:2] = (0.0045, 1e-6)
                continue
            self.data.mocap_pos[self._jbody[h]] = points
            for b, (i, j) in enumerate(self.bones):
                a, c = points[i], points[j]
                length = float(np.linalg.norm(c - a))
                self.data.mocap_pos[self._bbody[h][b]] = (a + c) / 2
                if length > 1e-6:
                    self.data.mocap_quat[self._bbody[h][b]] = quat_z(c - a)
                self.model.geom_size[self._bgeom[h][b]][:2] = (0.0045, max(length / 2, 1e-6))
        self._mj.mj_kinematics(self.model, self.data)
        if self.viewer is None:
            return True
        centre = next((points for points in hands[:2] if points is not None), None)
        if centre is not None and not self._looked:
            self.viewer.cam.lookat[:] = centre.mean(0)
            self._looked = True
        self.viewer.sync()
        return bool(self.viewer.is_running())

    def close(self):
        if self.viewer is not None:
            viewer, self.viewer = self.viewer, None
            viewer.close()
            time.sleep(0.3)


OUTPUT = Path(__file__).resolve().parent / "output"  # live recordings, next to this viewer


def _slots(hand: dict) -> np.ndarray:
    return np.asarray(hand["joints3d"], np.float64)


def _pair(hands: list) -> list:
    """Two slots, left first then right, so a hand keeps its place between frames."""
    slots = [None, None]
    for hand, points in hands:
        slot = 1 if hand.get("is_right") else 0
        slots[slot] = points
    return [p for p in slots if p is not None]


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
    try:  # a live run has stream_metadata.json, an offline recording calibration_session.json
        camera = _fah_camera(session_dir)
    except SystemExit:
        camera = None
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
        points = [_slots(hand) for hand in row.get("hands") or []]
        pose = np.asarray(row["head_pose"], np.float64) if row.get("head_pose") else None  # a live run records it
        if pose is None and len(stamps):
            pose = heads[int(stamps[int(np.argmin(np.abs(stamps - row["capture_timestamp_ns"])))])]
        room = None
        if pose is not None and camera is not None:
            rotation, position = camera
            room = [((p @ rotation.T + position) @ quat_matrix(pose[3:]).T + pose[:3]) for p in points]
        frames.append(dict(t=row["capture_timestamp_ns"] * 1e-9, points=points, room=room))
    return frames, list(FAH_BONES)


def load_pico(path: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    path = Path(path)
    if path.is_dir():  # a session directory: UmeTrack writes pico_hands.jsonl, the processed copy is a fallback
        path = next((candidate for candidate in (path / "pico_hands.jsonl", path / "pico_hands_processed.jsonl")
                     if candidate.is_file()), path / "pico_hands.jsonl")
    frames = []
    for line in path.read_text().splitlines():
        record = json.loads(line) if line.strip() else None
        if not record:
            continue
        view = record.get("view_in_local") or {}
        hands = record.get("hands") or {}
        room = []  # slot 0 left, slot 1 right, so a hand keeps its place between frames
        for side in ("left", "right"):
            hand = hands.get(side) or {}
            if hand.get("is_active") and hand.get("joints"):
                room.append(np.asarray([joint["position_m"] for joint in hand["joints"]], np.float64))
        frames.append(dict(t=record["capture_timestamp_ns"] * 1e-9, points=None, room=room or None,
                           head=view.get("position_m")))
    return frames, list(XR_BONES)


UME_BONES = FAH_BONES  # wrist, thumb, index, middle, ring, pinky: the same 21-point layout as FAH


def load_ume(path: Path) -> tuple[list[dict], list[tuple[int, int]]]:
    """UmeTrack: 21 landmarks per hand in the left camera frame, millimetres."""
    path = Path(path)
    if path.is_dir():
        path = path / "landmarks.jsonl"
    session_dir = path.parent
    try:
        camera = _fah_camera(session_dir)
    except SystemExit:
        camera = None
    heads = {}
    for name in ("pico_hands.jsonl", "pico_hands_processed.jsonl"):  # the head pose, recorded next to it
        source = session_dir / name
        if source.is_file():
            for line in source.read_text().splitlines():
                record = json.loads(line) if line.strip() else None
                view = (record or {}).get("view_in_local") or {}
                if view.get("position_m") and view.get("orientation_xyzw"):
                    heads[record["capture_timestamp_ns"]] = np.array(list(view["position_m"]) + list(view["orientation_xyzw"]))
            break
    stamps = np.array(sorted(heads))
    frames = []
    for line in path.read_text().splitlines():
        record = json.loads(line) if line.strip() else None
        if not record:
            continue
        hands = record.get("hands") or {}
        points = []
        for side in ("left", "right"):  # slot 0 left, slot 1 right
            hand = hands.get(side) or {}
            landmarks = (hand.get("keypoints_21") or {}).get("landmarks_xyz_mm") or hand.get("landmarks_xyz_mm")
            if landmarks:
                points.append(np.asarray(landmarks, np.float64) * 0.001)  # millimetres to metres
        stamp = record.get("timestamp_ns") or record.get("left_timestamp_ns")
        room = None
        if points and camera is not None and len(stamps):
            pose = heads[int(stamps[int(np.argmin(np.abs(stamps - stamp)))])]
            rotation, position = camera
            room = [((p @ rotation.T + position) @ quat_matrix(pose[3:]).T + pose[:3]) for p in points]
        frames.append(dict(t=stamp * 1e-9, points=points or None, room=room))
    return frames, list(UME_BONES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("fah", "pico", "ume"), required=True,
                        help="fah: monocular model output; pico: the headset's native 26-joint tracking; "
                             "ume: UmeTrack's landmarks.jsonl (21 landmarks, left camera frame, mm)")
    parser.add_argument("--session", type=Path,
                        help="fah: session directory (or its predictions.jsonl); "
                             "live: where to record (default: example/test/output/<timestamp>_<source>_live)")
    parser.add_argument("--file", type=Path,
                        help="pico: pico_hands.jsonl or its session directory; ume: landmarks.jsonl or its directory")
    parser.add_argument("--frame", choices=("camera", "world"), default="world",
                        help="camera: left-camera frame; world: the headset's OpenXR local frame")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds of source; 0: whole clip")
    parser.add_argument("--render", type=Path, help="write an MP4 instead of opening a window")
    parser.add_argument("--single", type=Path, help="write one offscreen PNG (first frame with a hand) and exit")
    parser.add_argument("--follow", action="store_true",
                        help="fah only: tail a live session's predictions.jsonl and draw frames as they arrive")
    parser.add_argument("--live", action="store_true",
                        help="start pico-camera live headless (with the head pose) and follow it; "
                             "fah follows the model output, pico follows the headset's own OpenXR joints")
    parser.add_argument("--fah-root", type=Path, default=Path.home() / "yisheng" / "FAH")
    parser.add_argument("--hand-root", type=Path, default=Path.home() / "yisheng" / "Hand",
                        help="ume --live: the Hand checkout whose stereo UmeTrack pipeline is started")
    parser.add_argument("--ume-port", type=int, default=8767,
                        help="ume --live: TCP port for the Hand pipeline (its default 8765 is often taken; "
                             "FAH live uses 8766)")
    parser.add_argument("--fah-python", type=Path, default=Path.home() / "anaconda3/envs/fah/bin/python")
    parser.add_argument("--backbone", default="l", choices=("s", "b", "l", "h"))
    args = parser.parse_args()

    if args.live:
        if args.session is None:  # keep it here: these are viewer sessions, not FAH output
            args.session = OUTPUT / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.source}_live"
        frames, bones = [], list(XR_BONES if args.source == "pico" else FAH_BONES)
    elif args.source == "fah":
        if args.session is None:
            parser.error("--source fah needs --session")
        frames, bones = load_fah(args.session)
    elif args.source == "pico":
        if args.file is None:
            parser.error("--source pico needs --file")
        frames, bones = load_pico(args.file)
    else:
        if args.file is None:
            parser.error("--source ume needs --file")
        frames, bones = load_ume(args.file)
    if not frames and not args.live:
        raise SystemExit("no frames in the recording")

    child = None
    if args.live:
        args.session.mkdir(parents=True, exist_ok=True)
        if args.source == "ume":  # the Hand checkout owns the stereo UmeTrack pipeline, not FAH
            launcher = args.hand_root / "tools" / "start_pico_dual_umetrack.sh"
            if not launcher.is_file():
                raise SystemExit(f"Hand launcher not found: {launcher}")
            command = ["bash", str(launcher), "3600", "headless"]
            # stereo_hand lives in <Hand>/src and is not installed into the interpreter the launcher resolves
            search = [str(args.hand_root / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]
            environment = {**os.environ, "PICO_LIVE_OUTPUT": str(args.session),
                           "PICO_LIVE_PORT": str(args.ume_port), "PYTHONPATH": os.pathsep.join(search)}
        else:
            launcher = args.fah_root / "pico_camera_tool" / "pico-camera"
            if not launcher.is_file():
                raise SystemExit(f"FAH launcher not found: {launcher}")
            # headless capture with the head pose: this process is the only window, one command starts everything
            command = [str(launcher), "live", "--no-window", "--head-pose", "--gesture", "keep",
                       "--backbone", args.backbone, "--output", str(args.session)]
            environment = {**os.environ, "PICO_CAMERA_PYTHON": str(args.fah_python)}
        print("starting:", " ".join(command), flush=True)
        child = subprocess.Popen(command, env=environment,
                                 start_new_session=True)  # a terminal Ctrl+C must reach only this viewer
        args.follow = True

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
        # fah follows the model output, pico follows the Probe's own OpenXR joints; both come from the same live run
        name = {"fah": "predictions.jsonl", "pico": "pico_hands.jsonl", "ume": "landmarks.jsonl"}[args.source]
        predictions = (args.session / name if args.session.is_dir() else args.session) if args.session else None
        view = Hands(window=True, bones=bones, floor_z=-1.2)
        try:
            offset, seen, last = 0, 0, time.monotonic()
            camera = None  # world frame: the extrinsic arrives with the live run's first frame
            print(f"following {predictions} ({args.frame} frame); close the window to stop", flush=True)
            while view.viewer is not None and view.viewer.is_running():
                if child is not None and child.poll() is not None:
                    print(f"live process exited with code {child.returncode}", flush=True)
                    return 1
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
                            if args.source == "ume":  # 21 landmarks in the left camera frame, millimetres
                                slots = [None, None]
                                comparison = record.get("pico_comparison") or {}
                                matrix = None
                                if args.frame == "world" and comparison.get("alignment_pose_valid"):
                                    m = np.asarray(comparison["camera_from_base_m"], np.float64)[:3]
                                    matrix = (m[:3, :3], m[:3, 3] / 1000.0)  # millimetres to metres
                                for side in ("left", "right"):
                                    hand = (record.get("hands") or {}).get(side) or {}
                                    landmarks = (hand.get("keypoints_21") or {}).get("landmarks_xyz_mm")
                                    if not landmarks:
                                        continue
                                    points = np.asarray(landmarks, np.float64) * 0.001
                                    if args.frame == "world":
                                        if matrix is None:  # the Hand alignment is unverified; skip rather than guess
                                            if seen == 0:
                                                print("world frame needs pico_comparison.camera_from_base_m; "
                                                      "drawing the left camera frame until it appears", flush=True)
                                            points = points @ CAMERA_TO_WORLD.T
                                            slots[1 if side == "right" else 0] = points
                                            continue
                                        rotation, position = matrix
                                        points = points @ rotation.T + position
                                    slots[1 if side == "right" else 0] = points @ to_world.T
                                if not view.update(slots):
                                    return 0
                                seen += 1
                                if seen % 120 == 0:
                                    print(f"frames={seen}", flush=True)
                                continue
                            if args.source == "pico":  # the headset's own 26 OpenXR joints, already in the room frame
                                slots = [None, None]
                                for side, hand in (record.get("hands") or {}).items():
                                    if hand.get("is_active") and hand.get("joints"):
                                        points = np.asarray([j["position_m"] for j in hand["joints"]], np.float64)
                                        slots[1 if side == "right" else 0] = points @ to_world.T
                                if not view.update(slots):
                                    return 0
                                seen += 1
                                if seen % 120 == 0:
                                    print(f"frames={seen}", flush=True)
                                continue
                            pose = record.get("head_pose")
                            slots = [None, None]  # slot 0 left, slot 1 right, so a hand keeps its place
                            for hand in record.get("hands") or []:
                                slot = 1 if hand.get("is_right") else 0
                                points = np.asarray(hand["joints3d"], np.float64)
                                if args.frame == "world":
                                    if pose is None:
                                        continue
                                    if camera is None:  # wait for stream_metadata.json instead of failing the run
                                        try:
                                            camera = _fah_camera(args.session)
                                        except SystemExit:
                                            continue
                                    rotation, position = camera
                                    points = ((points @ rotation.T + position)
                                              @ quat_matrix(np.asarray(pose[3:], np.float64)).T + np.asarray(pose[:3], np.float64))
                                slots[slot] = points @ (ROOM_TO_WORLD if args.frame == "world" else CAMERA_TO_WORLD).T
                            if not view.update(slots):
                                return 0
                            seen += 1
                            if seen % 120 == 0:
                                print(f"frames={seen}", flush=True)
                time.sleep(0.03)
        except KeyboardInterrupt:
            print("\nwindow closed", flush=True)
        finally:
            view.close()
            if child is not None:
                child.send_signal(signal.SIGINT)  # the live cleanup stops the camera and restores gestures
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
        return 0

    hands = Hands(window=args.render is None and args.single is None, bones=bones,
                  floor_z=-1.2 if args.frame == "world" else -0.8)
    writer = None
    try:
        if args.single is not None:
            import mujoco

            for record in frames:
                points = record["room"] if args.frame == "world" else record["points"]
                if points:
                    placed = [p @ to_world.T for p in points]
                    hands.update(placed)
                    renderer = mujoco.Renderer(hands.model, 480, 640)
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = np.concatenate(placed).mean(0)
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
            if not hands.update([p @ to_world.T for p in points] if points else None):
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
                    if points:
                        camera.lookat[:] = np.concatenate([p @ to_world.T for p in points]).mean(0)
                    camera.distance, camera.azimuth, camera.elevation = 0.45, 145.0, -18.0
                    writer = (renderer, camera, cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"),
                                                                rate, (640, 480)))
                renderer, camera, video = writer
                if points:
                    camera.lookat[:] = np.concatenate([p @ to_world.T for p in points]).mean(0)
                renderer.update_scene(hands.data, camera=camera)
                video.write(renderer.render()[:, :, ::-1])
            elif args.render is None:
                time.sleep(max(0.0, delay))
            if index % 120 == 0:
                print(f"frame={index} hands={len(points)} t={record['t']:.1f}s", flush=True)
    finally:
        if writer is not None:
            writer[2].release()
        hands.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
