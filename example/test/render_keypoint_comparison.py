"""Render each input source's hand keypoints side by side on one capture.

Companion to ``render_source_comparison.py``, one step earlier in the pipeline:
this shows what each source reports, before retargeting.

Every tile draws the same thing: the 21 wrist-relative landmarks the retargeter
receives, orthographically projected at a fixed scale and viewpoint, so sizes and
poses are directly comparable.  pico4 reports in OpenXR ``local`` space and the
other two in the left-camera frame, so the skeletons are drawn wrist-relative
(the retargeter also estimates the wrist frame itself); a source whose hand is
rotated differently is showing a real difference in its reported orientation.

    python test/render_keypoint_comparison.py <session> --hand right \
        --output /tmp/keypoints.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, EXAMPLE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from anydexretarget.mediapipe import apply_mediapipe_transformations
from compare_input_sources import LOADERS, SOURCES, capture_timing
from input.landmark_utils import HAND_CONNECTIONS

FONT = cv2.FONT_HERSHEY_SIMPLEX
# One colour per finger chain, thumb..pinky, plus the palm links.
FINGER_COLOURS = ((80, 80, 255), (80, 200, 255), (80, 255, 120), (255, 200, 80), (255, 120, 220))
PALM_COLOUR = (170, 170, 170)
TIPS = (4, 8, 12, 16, 20)


def finger_of(index: int) -> int:
    """Finger chain a landmark belongs to; -1 for the wrist."""
    return -1 if index == 0 else (index - 1) // 4


def rotation(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Camera basis for an orthographic view of the wrist-relative points."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    forward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(forward, right)
    return np.stack([right, up])


def draw(points: np.ndarray, size: int, basis: np.ndarray, span_m: float,
         wrist_height: float = 0.85) -> np.ndarray:
    """Orthographic skeleton at a fixed scale: px per metre is the same every frame.

    The wrist sits at ``wrist_height`` down the tile rather than at its centre:
    in the canonical frame the fingers extend one way, so centring on the wrist
    would push them off the top edge.
    """
    image = np.zeros((size, size, 3), np.uint8)
    scale = size / span_m
    uv = (points @ basis.T) * scale
    uv[:, 1] *= -1  # screen y grows downward
    uv += np.array([size / 2, size * wrist_height])
    uv = uv.astype(int)
    for a, b in HAND_CONNECTIONS:
        chain = finger_of(b) if finger_of(a) != finger_of(b) else finger_of(a)
        colour = PALM_COLOUR if finger_of(a) != finger_of(b) and a != 0 else (
            FINGER_COLOURS[chain] if chain >= 0 else PALM_COLOUR)
        cv2.line(image, tuple(uv[a]), tuple(uv[b]), colour, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(uv):
        cv2.circle(image, (x, y), 5 if i in TIPS else 3,
                   FINGER_COLOURS[finger_of(i)] if finger_of(i) >= 0 else (255, 255, 255), -1, cv2.LINE_AA)
    return image


def label(image: np.ndarray, text: str, colour=(255, 255, 255)) -> np.ndarray:
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(image, text, (8, 19), FONT, 0.5, colour, 1, cv2.LINE_AA)
    return image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--hand", default="right", choices=["left", "right"])
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tile", type=int, default=480)
    p.add_argument("--span", type=float, default=0.30, help="metres across a tile (fixed scale)")
    p.add_argument("--wrist-height", type=float, default=0.85,
                   help="where the wrist sits down the tile, 0..1")
    p.add_argument("--azimuth", type=float, default=-90.0)
    p.add_argument("--elevation", type=float, default=-15.0)
    p.add_argument("--frames", type=int, nargs="+")
    p.add_argument("--stills", type=Path)
    p.add_argument("--raw", action="store_true",
                   help="draw the reported points as-is; by default they are rotated into the "
                        "canonical wrist frame the retargeter uses, so the three views line up")
    a = p.parse_args(argv)

    _, _, fps = capture_timing(a.session)
    frame_files = {json.loads(l)["frame_index"]: json.loads(l)["left"]
                   for l in (a.session / "frames/frames.jsonl").read_text().splitlines() if l.strip()}
    frames = {s: LOADERS[s](a.session) for s in a.sources}
    indices = sorted(set.intersection(*(set(f) for f in frames.values())))
    if not indices:
        raise ValueError("The sources share no frames")
    shown = list(a.frames) if a.frames else indices
    missing = [i for i in shown if i not in indices]
    if missing:
        raise ValueError(f"Frames not shared by all sources: {missing}")
    print(f"{len(indices)} shared frames at {fps:.1f} fps; drawing {len(shown)}", flush=True)

    basis = rotation(a.azimuth, a.elevation)
    writer = None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.stills:
        a.stills.mkdir(parents=True, exist_ok=True)
    for n, index in enumerate(shown):
        camera_frame = cv2.imread(str(a.session / "frames" / frame_files[index]))
        tiles = [label(cv2.resize(camera_frame, (a.tile, a.tile)), f"left camera  frame {index}")]
        for source in a.sources:
            points = frames[source].get(index, {}).get(a.hand)
            if points is None:
                tiles.append(label(np.zeros((a.tile, a.tile, 3), np.uint8),
                                   f"{source}  (no hand)", (120, 160, 255)))
                continue
            span_mm = np.linalg.norm(points[9]) * 1000.0  # wrist->middle MCP, the palm reference
            drawn = points if a.raw else apply_mediapipe_transformations(points, a.hand)
            tiles.append(label(draw(drawn, a.tile, basis, a.span, a.wrist_height),
                               f"{source}   palm {span_mm:.0f} mm"))
        grid = np.hstack(tiles)
        if writer is None:
            writer = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (grid.shape[1], grid.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open {a.output} for writing")
        writer.write(grid)
        if a.stills:
            cv2.imwrite(str(a.stills / f"frame_{index:06d}.png"), grid)
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(shown)}", flush=True)
    if writer is not None:
        writer.release()
    print(f"Wrote {a.output} ({len(shown)} frames, {a.hand} hand, {', '.join(a.sources)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
