"""Render the robot hand driven by each input source, side by side on one capture.

Companion to ``compare_input_sources.py``: same loaders, same per-source config,
but it writes a video whose tiles are the recorded camera frame and the robot
pose each source produces for that frame.  Frames a source did not track are
drawn at its last pose and labelled, which is what the teleop loop does.

    python test/render_source_comparison.py <session> --robot sharpa --hand right \
        --output /tmp/source_comparison.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, EXAMPLE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if os.environ.get("MUJOCO_GL") is None and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import cv2
import mujoco

from compare_input_sources import LOADERS, ROBOT_NAME_MAP, SOURCES, capture_timing, retarget_source
from output.sim import ROBOT_HAND_CONFIGS, map_retarget_qpos

FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(image: np.ndarray, text: str, colour=(255, 255, 255)) -> np.ndarray:
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(image, text, (8, 19), FONT, 0.5, colour, 1, cv2.LINE_AA)
    return image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--robot", default="sharpa", choices=list(ROBOT_NAME_MAP))
    p.add_argument("--hand", default="right", choices=["left", "right"])
    p.add_argument("--optimizer", default="adaptive", choices=["adaptive", "vector", "dexpilot"])
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tile", type=int, default=480, help="tile size in px")
    p.add_argument("--stride", type=int, default=1, help="render every Nth shared frame")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--frames", type=int, nargs="+", help="render only these frame indices")
    p.add_argument("--stills", type=Path, help="also write each rendered frame as a PNG here")
    p.add_argument("--cam-azimuth", type=float, default=135.0)
    p.add_argument("--cam-elevation", type=float, default=-20.0)
    p.add_argument("--cam-distance", type=float, default=0.28)
    a = p.parse_args(argv)

    robot_file = ROBOT_NAME_MAP[a.robot]
    hand_cfg = ROBOT_HAND_CONFIGS[robot_file]
    model = mujoco.MjModel.from_xml_path(hand_cfg["model_path"](a.hand))
    data = mujoco.MjData(model)
    # The MJCF fixes the offscreen buffer size; asking for more fails to build.
    tile = min(a.tile, int(model.vis.global_.offwidth), int(model.vis.global_.offheight))
    if tile != a.tile:
        print(f"  clamping tile {a.tile} -> {tile} (model offscreen buffer)", flush=True)
    renderer = mujoco.Renderer(model, tile, tile)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = a.cam_azimuth, a.cam_elevation, a.cam_distance
    mujoco.mj_forward(model, data)
    camera.lookat[:] = data.xpos[1:model.nbody].mean(axis=0) if model.nbody > 1 else (0, 0, 0)

    _, _, fps = capture_timing(a.session)
    frame_files = {json.loads(l)["frame_index"]: json.loads(l)["left"]
                   for l in (a.session / "frames/frames.jsonl").read_text().splitlines() if l.strip()}

    frames = {source: LOADERS[source](a.session) for source in a.sources}
    indices = sorted(set.intersection(*(set(f) for f in frames.values())))
    print(f"{len(indices)} shared frames at {fps:.1f} fps; retargeting {len(a.sources)} sources...", flush=True)
    results = {s: retarget_source(s, frames[s], indices, a.hand, robot_file, a.optimizer) for s in a.sources}

    if a.frames:
        missing = [i for i in a.frames if i not in indices]
        if missing:
            raise ValueError(f"Frames not shared by all sources: {missing}")
        shown = list(a.frames)
    else:
        shown = indices[::max(a.stride, 1)]
    if a.limit:
        shown = shown[:a.limit]
    positions = {s: None for s in a.sources}
    writer = None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.stills:
        a.stills.mkdir(parents=True, exist_ok=True)

    for n, index in enumerate(shown):
        tiles = []
        source_frame = cv2.imread(str(a.session / "frames" / frame_files[index]))
        tiles.append(label(cv2.resize(source_frame, (tile, tile)), f"left camera  frame {index}"))
        for source in a.sources:
            qpos = results[source]["qpos"][indices.index(index)]
            tracked = qpos is not None
            if tracked:
                positions[source] = map_retarget_qpos(qpos, hand_cfg, results[source]["joint_names"])
            tile_img = np.zeros((tile, tile, 3), np.uint8)
            if positions[source] is not None:
                values = np.asarray(positions[source], dtype=np.float64)
                data.qpos[:min(len(values), model.nq)] = values[:model.nq]
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                tile_img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            tiles.append(label(tile_img, f"{source}{'' if tracked else '  (no hand: holding)'}",
                               (255, 255, 255) if tracked else (120, 160, 255)))
        grid = np.hstack(tiles)
        if writer is None:
            writer = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / max(a.stride, 1), (grid.shape[1], grid.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open {a.output} for writing")
        writer.write(grid)
        if a.stills:
            cv2.imwrite(str(a.stills / f"frame_{index:06d}.png"), grid)
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(shown)}", flush=True)

    if writer is not None:
        writer.release()
    renderer.close()
    print(f"Wrote {a.output} ({len(shown)} frames, {a.hand} hand, {', '.join(a.sources)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
