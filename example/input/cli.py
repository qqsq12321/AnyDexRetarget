"""Shared command-line options for hand-tracking inputs.

Every teleop / debug / calibration script selects its input the same way:

    --input {avp,quest3,pico4,pico_umetrack,pico_fah,noitom,camera,realsense,video,replay}
    --file FILE                      # video / replay / pico_umetrack / pico_fah replay

plus one option group per device.  Scripts change a default with
``parser.set_defaults(...)`` instead of redefining the option.
"""

from __future__ import annotations

import argparse
import os

from .pico4 import (
    DEFAULT_DIRECT_PORT,
    DEFAULT_RELAY_HOST,
    DEFAULT_RELAY_PORT,
    DEFAULT_UDP_BROADCAST_PORT,
)
from .pico_fah import DEFAULT_DURATION_S as DEFAULT_FAH_DURATION_S, DEFAULT_FAH_PYTHON, DEFAULT_FAH_ROOT
from .pico_umetrack import DEFAULT_DURATION_S, DEFAULT_HAND_ROOT, DEFAULT_PORT as DEFAULT_UMETRACK_PORT
from .tachin import DEFAULT_DEVICE_SET as DEFAULT_TACHIN_DEVICE_SET, DEFAULT_TIMEOUT_S as DEFAULT_TACHIN_TIMEOUT_S
from .tachin import DEFAULT_URL as DEFAULT_TACHIN_URL

INPUT_CHOICES = ("avp", "quest3", "pico4", "pico_umetrack", "pico_fah", "noitom", "tachin", "camera", "realsense",
                 "video", "replay")

# Inputs that run an external tracker and report its exit through ``_finished``.
LAUNCHED_INPUTS = ("pico_umetrack", "pico_fah")

# Inputs whose tracker needs most of the GPU memory (FAH-S on an 8 GB card).
GPU_HEAVY_INPUTS = ("pico_fah",)


def prefer_software_viewer(input_type: str) -> None:
    """Keep the MuJoCo viewer off the GPU for GPU-heavy inputs.

    The NVIDIA GLX context of ``mujoco.viewer`` takes ~0.5 GB, enough for FAH-S
    to run out of memory on an 8 GB card.  Mesa renders the hand on the CPU at
    the viewer's usual rate.  Must run before ``launch_passive``; an explicit
    ``__GLX_VENDOR_LIBRARY_NAME`` is respected.
    """
    if input_type in GPU_HEAVY_INPUTS:
        os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "mesa")

DEFAULT_FILES = {"video": "data/right.mp4", "replay": "data/avp1.pkl"}

# Headset / glove inputs have their own configs; MediaPipe-based inputs share one.
_CONFIG_DIRS = {"avp": "avp", "quest3": "quest3", "pico4": "pico4", "pico_umetrack": "pico_umetrack",
                "pico_fah": "pico_fah", "noitom": "noitom", "tachin": "tachin"}


def config_dir_for(input_type: str) -> str:
    """Return the ``config/<optimizer>/<dir>/`` name used by an input."""
    return _CONFIG_DIRS.get(input_type, "mediapipe")


def input_file(args: argparse.Namespace) -> str:
    """Return ``--file``, falling back to the default for video / replay."""
    return args.file or DEFAULT_FILES.get(args.input, "")


def add_input_args(
    parser: argparse.ArgumentParser,
    default: str = "video",
    choices: tuple[str, ...] = INPUT_CHOICES,
    recording: bool = False,
) -> None:
    """Register ``--input`` / ``--file`` and the per-device option groups."""
    # Prefix matching would let a typo with a single candidate, such as
    # ``--noitom-local-i``, silently bind to ``--noitom-local-ip``.
    parser.allow_abbrev = False

    source = parser.add_argument_group("input")
    source.add_argument("--input", default=default, choices=choices,
                        help="Input source (default: %(default)s)")
    source.add_argument("--file", default=None, metavar="FILE",
                        help="File for video / replay input, a landmarks.jsonl to replay with "
                             "pico_umetrack, or a predictions.jsonl to replay with pico_fah (default: "
                             + ", ".join(f"{k}: {v}" for k, v in DEFAULT_FILES.items()) + ")")
    source.add_argument("--show-video", action="store_true",
                        help="Show RGB / landmark preview for camera-based inputs")

    avp = parser.add_argument_group("avp (Apple Vision Pro)")
    avp.add_argument("--avp-ip", default="192.168.50.127", metavar="IP",
                     help="Vision Pro IP (default: %(default)s)")

    quest3 = parser.add_argument_group("quest3 (Meta Quest 3 HTS)")
    quest3.add_argument("--quest3-port", type=int, default=9000, metavar="PORT",
                        help="Listener port (default: %(default)s)")
    quest3.add_argument("--quest3-protocol", default="udp", choices=["udp", "tcp"],
                        help="Transport protocol (default: %(default)s)")

    pico4 = parser.add_argument_group("pico4")
    pico4.add_argument("--pico4-mode", default="relay", choices=["relay", "direct"],
                       help="relay daemon or direct TCP server (default: %(default)s)")
    pico4.add_argument("--pico4-relay-host", default=DEFAULT_RELAY_HOST, metavar="HOST",
                       help="relay: daemon host (default: %(default)s)")
    pico4.add_argument("--pico4-relay-port", type=int, default=DEFAULT_RELAY_PORT, metavar="PORT",
                       help="relay: daemon port (default: %(default)s)")
    pico4.add_argument("--pico4-port", type=int, default=DEFAULT_DIRECT_PORT, metavar="PORT",
                       help="direct: TCP listen port (default: %(default)s)")
    pico4.add_argument("--pico4-broadcast-port", type=int, default=DEFAULT_UDP_BROADCAST_PORT, metavar="PORT",
                       help="direct: UDP broadcast port (default: %(default)s)")

    umetrack = parser.add_argument_group("pico_umetrack (PICO stereo cameras + UmeTrack, from the Hand repo)")
    umetrack.add_argument("--pico-umetrack-root", default=DEFAULT_HAND_ROOT, metavar="DIR",
                          help="Hand repository path (default: %(default)s)")
    umetrack.add_argument("--pico-umetrack-port", type=int, default=DEFAULT_UMETRACK_PORT, metavar="PORT",
                          help="Local port the headset streams to via adb reverse (default: %(default)s)")
    umetrack.add_argument("--pico-umetrack-duration", type=int, default=DEFAULT_DURATION_S, metavar="SEC",
                          help="Capture duration, 1..3600 s (default: %(default)s)")
    umetrack.add_argument("--pico-umetrack-headless", action="store_true",
                          help="Run the Hand launcher without its stereo preview window")

    fah = parser.add_argument_group("pico_fah (PICO left camera + FAH-S, from the FAH repo)")
    fah.add_argument("--pico-fah-root", default=DEFAULT_FAH_ROOT, metavar="DIR",
                     help="FAH repository path (default: %(default)s)")
    fah.add_argument("--pico-fah-python", default=DEFAULT_FAH_PYTHON, metavar="PYTHON",
                     help="Python of the FAH environment with torch / CUDA (default: %(default)s)")
    fah.add_argument("--pico-fah-duration", type=int, default=DEFAULT_FAH_DURATION_S, metavar="SEC",
                     help="Session duration, 1..3600 s (default: %(default)s)")
    fah.add_argument("--pico-fah-backbone", default="s", choices=["s", "b", "l", "h"],
                     help="FAH model: s = FAH-S (default, real time), l = FAH-L (more GPU memory, slower)")
    fah.add_argument("--pico-fah-gesture", default="keep", choices=["keep", "auto"],
                     help="keep: leave PICO system gestures unchanged; auto: switch them off via the "
                          "enterprise settings UI and restore on exit (default: %(default)s)")
    fah.add_argument("--pico-fah-install", action="store_true",
                     help="Reinstall the camera APK before starting")

    noitom = parser.add_argument_group("noitom (PNS-G gloves via Axis Studio)")
    noitom.add_argument("--noitom-local-ip", default="192.168.5.25", metavar="IP",
                        help="This machine's IP, must match the Axis Studio destination (default: %(default)s)")
    noitom.add_argument("--noitom-local-port", type=int, default=8000, metavar="PORT",
                        help="Local UDP port (default: %(default)s)")
    noitom.add_argument("--noitom-server-ip", default="192.168.5.33", metavar="IP",
                        help="Axis Studio (Windows) IP (default: %(default)s)")
    noitom.add_argument("--noitom-server-port", type=int, default=9000, metavar="PORT",
                        help="Axis Studio BVH broadcast port (default: %(default)s)")

    tachin = parser.add_argument_group("tachin (途见科技 Pro-E EMF glove via Tachin service + QnBot SDK)")
    tachin.add_argument("--tachin-url", default=DEFAULT_TACHIN_URL, metavar="URL",
                        help="Tachin service base URL (default: %(default)s)")
    tachin.add_argument("--tachin-device-set", default=DEFAULT_TACHIN_DEVICE_SET, metavar="ID",
                        help="Device pack id when subscribing to an existing session (default: %(default)s)")
    tachin.add_argument("--tachin-serial-port", default=None, metavar="PORT",
                        help="Glove data serial port, e.g. /dev/ttyACM0; configures Pro-E EMF and opens "
                             "a session released on exit (default: subscribe to an existing session)")
    tachin.add_argument("--tachin-sn", default="", metavar="SN",
                        help="Glove firmware serial number, retry fallback for --tachin-serial-port")
    tachin.add_argument("--tachin-sdk-root", default=None, metavar="DIR",
                        help="QnBot SDK builtin directory with include/ and lib/ "
                             "(default: auto-detect ~/.tachin-q/*/builtin)")
    tachin.add_argument("--tachin-calibration", default=None, metavar="FILE",
                        help="QnBot hand_system.yaml (default: SDK dynamic_openxr_hand_system.yaml)")
    tachin.add_argument("--tachin-timeout", type=float, default=DEFAULT_TACHIN_TIMEOUT_S, metavar="SEC",
                        help="Seconds without a raw EMF frame before failing (default: %(default)s)")

    playback = parser.add_argument_group("playback (video / replay)")
    playback.add_argument("--speed", type=float, default=1.0, metavar="X",
                          help="Playback speed (default: %(default)s)")
    playback.add_argument("--no-loop", action="store_true",
                          help="Stop at the end of the file instead of looping")

    if recording:
        record = parser.add_argument_group("recording")
        record.add_argument("--record", action="store_true",
                            help="Record input data to a pickle")
        record.add_argument("--record-file", default=None, metavar="FILE",
                            help="Recording output path (default: auto-generated)")


def open_input(args: argparse.Namespace, hand_side: str):
    """Create the input device selected by ``--input``.

    Backends are imported lazily: camera / video inputs need OpenCV and
    MediaPipe, which headset-only setups should not have to install.
    """
    if args.input == "avp":
        from .visionpro import VisionPro
        return VisionPro(ip=args.avp_ip)
    if args.input == "quest3":
        from .quest3 import Quest3
        return Quest3(port=args.quest3_port, protocol=args.quest3_protocol)
    if args.input == "pico4":
        from .pico4 import Pico4
        return Pico4(
            mode=args.pico4_mode,
            relay_host=args.pico4_relay_host,
            relay_port=args.pico4_relay_port,
            port=args.pico4_port,
            broadcast_port=args.pico4_broadcast_port,
        )
    if args.input == "pico_umetrack":
        from .pico_umetrack import PicoUmeTrack
        return PicoUmeTrack(
            hand_root=args.pico_umetrack_root,
            port=args.pico_umetrack_port,
            duration=args.pico_umetrack_duration,
            headless=args.pico_umetrack_headless,
            file=args.file,
            playback_speed=args.speed,
            loop=not args.no_loop,
        )
    if args.input == "pico_fah":
        from .pico_fah import PicoFah
        return PicoFah(
            fah_root=args.pico_fah_root,
            python=args.pico_fah_python,
            duration=args.pico_fah_duration,
            headless=not args.show_video,
            backbone=args.pico_fah_backbone,
            keep_gestures=args.pico_fah_gesture == "keep",
            install=args.pico_fah_install,
            file=args.file,
            playback_speed=args.speed,
            loop=not args.no_loop,
        )
    if args.input == "noitom":
        from .noitom import NoitomInput
        return NoitomInput(
            local_ip=args.noitom_local_ip,
            local_port=args.noitom_local_port,
            server_ip=args.noitom_server_ip,
            server_port=args.noitom_server_port,
        )
    if args.input == "tachin":
        from .tachin import TachinInput
        return TachinInput(
            hand_side=hand_side,
            base_url=args.tachin_url,
            device_set=args.tachin_device_set,
            serial_port=args.tachin_serial_port,
            sn=args.tachin_sn,
            sdk_root=args.tachin_sdk_root,
            calibration=args.tachin_calibration,
            timeout=args.tachin_timeout,
        )
    if args.input == "camera":
        from .camera import Camera
        return Camera(camera_id=0, show_preview=True)
    if args.input == "realsense":
        from .realsense import Realsense
        return Realsense(hand_side=hand_side, show_video=args.show_video)
    if args.input == "video":
        from .video import Video
        return Video(
            video_path=input_file(args),
            hand_side=hand_side,
            show_video=args.show_video,
            playback_speed=args.speed,
            loop=not args.no_loop,
        )
    if args.input == "replay":
        from .mediapipe_replay import MediaPipeReplay
        return MediaPipeReplay(
            record_path=input_file(args),
            playback_speed=args.speed,
            loop=not args.no_loop,
        )
    raise ValueError(f"Unknown input: {args.input}")
