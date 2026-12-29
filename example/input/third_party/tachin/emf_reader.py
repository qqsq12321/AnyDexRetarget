"""Read the five raw fingertip poses from the Tachin service v2 SSE stream."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys
from time import monotonic, sleep
from typing import Callable, Iterator
from urllib.parse import quote
from urllib.request import Request, urlopen


FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
EMF_EVENTS = {("emf_frame", "emf_raw"), ("emf_pose", "emf_pose")}
DEFAULT_URL = "http://127.0.0.1:5000"
CONFIG = "/api/config/device-pack-config"
SESSION = "/api/chart3d/customized_glove/session"
MODE = "customized_glove"


class EmfError(RuntimeError):
    pass


@dataclass(frozen=True)
class Fingertip:
    finger: str
    valid: bool
    position_m: tuple[float, float, float] | None
    quaternion_xyzw: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class EmfFrame:
    hand_side: str
    received_timestamp_ms: float
    valid_mask: int
    fingertips: tuple[Fingertip, ...]


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size):
    if not isinstance(value, list) or len(value) != size or not all(map(_finite_number, value)):
        raise EmfError(f"expected {size} finite vector components, got {value!r}")
    return tuple(value)


def parse_emf_event(event: dict, side: str) -> EmfFrame | None:
    """Ignore other channels; use raw sensor coordinates without a palm transform."""
    kind = event.get("eventType")
    if (kind, event.get("channel")) not in EMF_EVENTS:
        return None
    if event.get("protocolVersion") != 2 or event.get("handSide") != side:
        raise EmfError("unexpected EMF protocol version or hand side")

    try:
        payload = event["payload"]
        # Once the SDK is ready, the service may bundle the same raw samples with
        # derived poses. Do not use glovePose, displayPose, or skeletonPose.
        if kind == "emf_pose" and not payload.get("fingertips"):
            return None
        timestamp = payload["receivedTimestampMs"]
        mask = payload["validMask"]
        tips = []
        for name in FINGER_ORDER:
            finger = payload["fingertips"][name]
            valid = finger["valid"]
            if type(valid) is not bool:
                raise EmfError(f"{name}: expected a boolean valid flag")
            if not valid:
                tips.append(Fingertip(name, False, None, None))
                continue
            position = _vector(finger["position_m"], 3)
            rotation = _vector(finger["quaternion_xyzw"], 4)
            if not any(rotation):
                raise EmfError(f"{name}: valid flag set but quaternion is zero")
            tips.append(Fingertip(name, True, position, rotation))
    except (KeyError, TypeError) as exc:
        raise EmfError(f"incomplete raw EMF payload: {exc}") from exc
    if not _finite_number(timestamp) or type(mask) is not int or not 0 <= mask <= 31:
        raise EmfError("invalid EMF timestamp or five-finger validMask")
    return EmfFrame(side, timestamp, mask, tuple(tips))


def _request(base_url, path, method="GET", body=None, timeout=15):
    request = Request(
        base_url.rstrip("/") + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"} if body is not None else {},
        method=method,
    )
    with urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    if reply.get("code") != 200:
        raise EmfError(f"{method} {path}: {reply.get('message')} (code={reply.get('code')})")
    return reply.get("data")


def list_sessions(base_url: str) -> list[dict]:
    """Read the service's session list without opening or configuring hardware."""
    return _request(base_url, SESSION + "s")["sessions"]


def _configure_serial(base_url: str, device_set: str, side: str, port: str, sn: str):
    _request(base_url, "/api/uk-auth/status")
    _request(base_url, "/api/config/setDisplayMode", "POST", {"displayMode": MODE})
    data = _request(base_url, CONFIG, "POST", {
        "display_mode": MODE,
        "device_pack_id": device_set,
        "glove_version": "pro_e",
        side: {
            "active_connection_type": "Serial",
            "emf_enabled": True,
            "imu_enabled": False,
            "connections": {"serial": {
                "sensor_class": "Serial32", "port": port, "sn": sn, "baud_rate": 1843200,
            }},
        },
    })
    if not data["device"][side]["effective_emf_enabled"]:
        raise EmfError(f"the service did not enable EMF for {side}")


def open_serial_session(
    base_url: str,
    device_set: str,
    side: str,
    port: str,
    sn: str,
    attempts: int = 5,
    retry_delay_s: float = 1.0,
) -> str:
    """Configure Pro-E and retry session creation when the service has no session.

    The explicit data port is used directly: it opens in well under a second.
    Matching the firmware SN makes the service scan the glove's AT control port,
    which times out for several seconds and intermittently fails with
    "SN not found"; it is only retried as a fallback when the direct port fails.
    """
    if attempts < 1 or retry_delay_s < 0:
        raise ValueError("attempts must be positive and retry_delay_s must be non-negative")
    if list_sessions(base_url):
        raise EmfError("the service has an existing session; subscribe without --serial-port")

    _configure_serial(base_url, device_set, side, port, "")
    tried_sn = False

    body = {"devicePackId": device_set, "config": {"show_display": False}}
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            try:
                session = _request(base_url, SESSION, "POST", body, timeout=30)
            except EmfError as exc:
                if not sn or tried_sn:
                    raise
                print(
                    f"EMF session on {port} failed ({exc}); retrying with SN {sn}.",
                    file=sys.stderr,
                    flush=True,
                )
                _configure_serial(base_url, device_set, side, port, sn)
                tried_sn = True
                session = _request(base_url, SESSION, "POST", body, timeout=30)
            return str(session["sessionId"])
        except (EmfError, OSError, ValueError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            # A timed-out POST may have succeeded server-side. Never submit a
            # second POST if a session appeared, since that could duplicate it.
            try:
                active = list_sessions(base_url)
            except (EmfError, OSError, ValueError):
                active = None
            if active:
                raise EmfError(
                    "session creation failed but the service now reports an active session; "
                    "stopping retries to avoid creating a duplicate. Subscribe without --serial-port."
                ) from exc
            delay = retry_delay_s * min(2 ** (attempt - 1), 8)
            print(
                f"EMF session connection attempt {attempt}/{attempts} failed: {exc}; "
                f"retrying in {delay:g}s...",
                file=sys.stderr,
                flush=True,
            )
            sleep(delay)
    raise EmfError(f"could not create EMF session after {attempts} attempts: {last_error}") from last_error


def close_session(base_url: str, session_id: str) -> None:
    _request(base_url, f"{SESSION}/{quote(session_id, safe='')}?waitForRelease=true", "DELETE", timeout=40)


def iter_emf_frames(
    side: str,
    device_set: str = "0",
    base_url: str = DEFAULT_URL,
    timeout: float = 10,
    on_skeleton: Callable[[dict], None] | None = None,
) -> Iterator[EmfFrame]:
    """Subscribe to raw fingertip frames, optionally mirroring skeleton for display.

    ``on_skeleton`` is a display-only tap: its payload is never attached to the
    returned raw frame.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    url = f"{base_url.rstrip('/')}/api/v2/gloves/{quote(device_set, safe='')}/hands/{side}/stream"
    request = Request(url, headers={"Accept": "text/event-stream"})
    last_status = None
    deadline = monotonic() + timeout
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                reply = json.load(response)
                raise EmfError(f"{reply.get('message', reply)} (code={reply.get('code')})")
            for line in response:
                if monotonic() >= deadline:
                    raise TimeoutError
                # The service sends one UTF-8 JSON value per data line plus keepalive comments.
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:])
                kind = event.get("eventType")
                if on_skeleton is not None and kind == "emf_pose":
                    skeleton = event.get("payload", {}).get("skeletonPose")
                    if skeleton is not None:
                        on_skeleton(skeleton)
                if kind in ("stream_error", "module_status"):
                    status = event.get("payload", {})
                    last_status = status.get("message") or status
                    if kind == "stream_error" and status.get("fatal"):
                        raise EmfError(f"Tachin stream error: {last_status}")
                    continue
                frame = parse_emf_event(event, side)
                if frame is not None:
                    yield frame
                    deadline = monotonic() + timeout
    except TimeoutError as exc:
        detail = f"; last service status: {last_status}" if last_status else ""
        raise EmfError(f"no raw EMF for {timeout:g}s ({side}, device set {device_set}){detail}") from exc
    raise EmfError(f"Tachin SSE stream closed ({side}, device set {device_set})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", required=True, choices=("left", "right"))
    parser.add_argument("--device-set", default="0")
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--serial-port", help="configure a Pro-E session and release it on exit")
    parser.add_argument("--sn", default="", help="optional glove firmware SN (not the USB adapter SN)")
    parser.add_argument("--frames", type=int, default=0, help="stop after N frames; 0 means continuous")
    parser.add_argument("--timeout", type=float, default=10, help="seconds without an EMF frame")
    args = parser.parse_args()
    if args.frames < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--frames must be non-negative and --timeout must be positive and finite")
    if args.sn and not args.serial_port:
        parser.error("--sn requires --serial-port")

    owned = None
    result = 0
    try:
        if args.serial_port:
            owned = open_serial_session(args.base_url, args.device_set, args.side, args.serial_port, args.sn)
        with_frames = iter_emf_frames(args.side, owned or args.device_set, args.base_url, args.timeout)
        try:
            for count, frame in enumerate(with_frames, 1):
                print(json.dumps(asdict(frame)), flush=True)
                if args.frames and count >= args.frames:
                    break
        finally:
            with_frames.close()
    except KeyboardInterrupt:
        result = 130
    except (EmfError, OSError, ValueError) as exc:
        print(f"Tachin EMF: {exc}", file=sys.stderr)
        result = 1
    finally:
        if owned is not None:
            try:
                close_session(args.base_url, owned)
            except (EmfError, OSError, ValueError) as exc:
                print(f"Tachin EMF: could not release session {owned}: {exc}", file=sys.stderr)
                result = 1
    return result


if __name__ == "__main__":
    sys.exit(main())
