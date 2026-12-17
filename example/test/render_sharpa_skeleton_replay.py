"""Render synchronized AVP1 source landmarks and Sharpa simulation to H.264."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle
import subprocess
import sys

if not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import mujoco
import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE))
sys.path.insert(0, str(EXAMPLE.parent))
from anydexretarget import Retargeter
from output.sim.mujoco_output import ROBOT_HAND_CONFIGS, map_retarget_qpos
from teleop_sim import _apply_camera_config


FPS = 30  # AVP1 has no usable timestamps.
WIDTH, HEIGHT = 320, 480
VIEWS = [(180, -20, "FRONT"), (90, -15, "THUMB SIDE"), (270, -15, "FINGER SIDE"), (180, 65, "TOP / PALM")]
BG = (12, 16, 24)
THUMB = (255, 181, 76)
FINGER = (104, 192, 225)
PALM = (103, 122, 145)
DIGITS = [(0, *range(i, i + 4)) for i in (1, 5, 9, 13, 17)]


def draw_source(image, points, camera):
    # Same perspective camera and metres-to-pixels as the MuJoCo pane.
    pos = points - camera.pos
    depth = pos @ camera.forward
    right = np.cross(camera.forward, camera.up)
    focal = HEIGHT * camera.frustum_near / (camera.frustum_top - camera.frustum_bottom)
    u = WIDTH / 2 + focal * (pos @ right) / depth
    v = HEIGHT / 2 - focal * (pos @ camera.up) / depth
    xy = np.rint(np.column_stack([u, v])).astype(int)
    if np.any(xy[:, 0] < 0) or np.any(xy[:, 0] >= WIDTH) or np.any(xy[:, 1] < 59) or np.any(xy[:, 1] >= HEIGHT - 47):
        raise ValueError(f'Source landmarks out of content area: {xy.min(axis=0)} to {xy.max(axis=0)}')
    segments = [(5, 9, PALM), (9, 13, PALM), (13, 17, PALM)]
    for i, digit in enumerate(DIGITS):
        for a, b in zip(digit, digit[1:]):
            segments.append((a, b, THUMB if i == 0 else PALM if a == 0 else FINGER))
    for a, b, color in sorted(segments, key=lambda e: (depth[e[0]] + depth[e[1]]), reverse=True):
        cv2.line(image, tuple(xy[a]), tuple(xy[b]), color, 4, cv2.LINE_AA)
    for j in np.argsort(-depth):
        center = tuple(xy[j])
        cv2.circle(image, center, 7, BG, -1, cv2.LINE_AA)
        cv2.circle(image, center, 5, THUMB if 1 <= j <= 4 else FINGER if j else PALM, -1, cv2.LINE_AA)


def label(img, title, foot):
    cv2.rectangle(img, (0, 0), (WIDTH - 1, 44), (23, 30, 43), -1)
    cv2.putText(img, title, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, .72, (237, 244, 252), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, HEIGHT - 41), (WIDTH - 1, HEIGHT - 1), (23, 30, 43), -1)
    cv2.putText(img, foot, (18, HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, .52, (209, 224, 239), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EXAMPLE / 'output/sharpa_avp1_source_vs_current_4views_h264.mp4')
    parser.add_argument('--max-frames', type=int, help='Render only the first N frames for a smoke test')
    parser.add_argument('--preview-frame', type=int, default=377, help='Save this one-based frame as a PNG')
    args = parser.parse_args()

    retargeter = Retargeter.from_yaml(str(EXAMPLE / 'config/adaptive/mediapipe/mediapipe_sharpa_hand.yaml'), 'right')
    retargeter.optimizer.set_timing_enabled(False)
    hand_cfg = ROBOT_HAND_CONFIGS['sharpa_hand']
    model = mujoco.MjModel.from_xml_path(hand_cfg['model_path']('right'))
    data = mujoco.MjData(model)
    data.ctrl[:] = model.actuator_ctrlrange.mean(axis=1)
    mujoco.mj_step(model, data, nstep=100)

    with (EXAMPLE / 'data/avp1.pkl').open('rb') as file:
        recording = pickle.load(file)
    if args.max_frames is not None:
        recording = recording[:args.max_frames]
    if not recording:
        parser.error('No frames to render')

    cameras = []
    for azimuth, elevation, _ in VIEWS:
        cam = mujoco.MjvCamera()
        _apply_camera_config(cam, retargeter.config.get('render', {}).get('camera', {}), azimuth=azimuth, elevation=elevation, distance=.43, lookat=[.015, 0., .088])
        cameras.append(cam)
    model.vis.global_.ipd = 0  # Center the camera used for the source projection.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix('.partial.mp4')
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH * 4}x{HEIGHT * 2}', '-r', str(FPS),
           '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
           '-threads', '4', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(partial)]
    try:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, entry in enumerate(recording):
                source = np.asarray(entry['right_fingers'], dtype=np.float64)
                if source.shape != (21, 3) or not np.isfinite(source).all() or np.allclose(source, 0):
                    raise ValueError(f'Invalid AVP1 right hand landmarks at frame {i + 1}')
                q, info = retargeter.retarget_verbose(source)
                data.ctrl[:] = map_retarget_qpos(q, hand_cfg, retargeter.optimizer.robot.dof_joint_names)
                dt_per_frame = FPS * model.opt.timestep
                substeps = round((i + 1) / dt_per_frame) - round(i / dt_per_frame)
                mujoco.mj_step(model, data, nstep=substeps)
                mujoco.mj_forward(model, data)
                view_cells = []
                for view_index, (view_camera, (_, _, view_name)) in enumerate(zip(cameras, VIEWS)):
                    renderer.update_scene(data, camera=view_camera)
                    sim_full = renderer.render()
                    # Each view cell is a synchronized source/robot pair.
                    sim = cv2.resize(sim_full, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                    skeleton = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
                    scene_camera = renderer.scene.camera[0]
                    # Scale the projection for the half-width source pane.
                    original_width = scene_camera.frustum_width
                    scene_camera.frustum_width = original_width * (WIDTH / HEIGHT)
                    try:
                        draw_source(skeleton, info['mediapipe_kp'], scene_camera)
                    finally:
                        scene_camera.frustum_width = original_width
                    label(skeleton, 'SOURCE / SKELETON', 'Orange: thumb  |  21 landmarks')
                    label(sim, 'SHARPA 01 SE', f'{view_name}  |  {i + 1:04d}/{len(recording)}  {i / FPS:05.1f}s')
                    cell = np.concatenate((skeleton, sim), axis=1)
                    cell[:, WIDTH - 1:WIDTH + 1] = (52, 65, 82)
                    view_cells.append(cell)
                frame = np.concatenate((np.concatenate(view_cells[:2], axis=1), np.concatenate(view_cells[2:], axis=1)), axis=0)
                if i + 1 == args.preview_frame:
                    cv2.imwrite(str(args.out.with_suffix('.png')), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                encoder.stdin.write(frame.tobytes())
                if (i + 1) % 500 == 0 or i + 1 == len(recording):
                    print(f'{i + 1}/{len(recording)}', flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('FFmpeg video encoding failed')
        partial.replace(args.out)
    finally:
        partial.unlink(missing_ok=True)
    print(args.out.resolve())


if __name__ == '__main__':
    main()
