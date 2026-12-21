"""Evaluate and view Sharpa thumb alternatives on synchronized AVP1 frames.

Run `--compute` to cache simulation poses (not video), then `--view` to open
MuJoCo. Each mode can also be calculated separately with `--modes`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
from queue import Empty, SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import mujoco as mj
import numpy as np
import yaml

EXAMPLE = Path(__file__).resolve().parents[1]
ROOT = EXAMPLE.parent
sys.path[:0] = [str(ROOT), str(EXAMPLE)]
from anydexretarget import Retargeter
from output.sim.mujoco_output import ROBOT_HAND_CONFIGS, map_retarget_qpos

FPS = 30
BASE_CONFIG = EXAMPLE / 'config/adaptive/pico4/pico4_sharpa_hand.yaml'
PINCH_CONFIG = BASE_CONFIG.with_name('pico4_sharpa_hand_thumb_pinch_trial.yaml')
AVP_CONFIG = EXAMPLE / 'config/adaptive/avp/avp_sharpa_hand_adaptive_thumb.yaml'
FULLHANDVEC_CONFIG = AVP_CONFIG.with_name('fullhandvec.yaml')
HAND = ROBOT_HAND_CONFIGS['sharpa_hand']
MODEL = HAND['model_path']('right')
MODES = ('off', 'pinch', 'tip', 'guided')
STOCK_CONFIGS = {
    # Upstream config_dir_for('replay') falls back to 'mediapipe'.
    'stock_replay': 'mediapipe/mediapipe_sharpa_hand.yaml',
    'stock_pico': 'pico4/pico4_sharpa_hand.yaml',
    'stock_avp': 'avp/avp_sharpa_hand.yaml',
}
STOCK_COMPARISON = ('stock_replay', 'stock_pico', 'preferred')
LABELS = {'off': 'NO THUMB TARGET', 'pinch': 'A  /  PINCH',
          'tip': 'B  /  TIP ONLY', 'guided': 'C  /  TIP + PROXIMAL',
          'preferred': 'B+  /  J1 BOOST + J2-/J3+',
          'adaptive_thumb': 'ADAPTIVE + THUMB  /  J1 BOOST, J2-, J3+',
          'fullhandvec': 'FULLHANDVEC  /  ALL FIVE DIGITS',
          'avp_adaptive_thumb': 'AVP ADAPTIVE + THUMB  /  J1 BOOST, J2-, J3+',
          'stock_avp': 'STOCK  /  AVP ADAPTIVE',
          'stock_replay': 'STOCK  /  REPLAY', 'stock_pico': 'STOCK  /  PICO'}
THUMB = (1., .62, .24, 1.)
FINGERS = (.35, .81, 1., 1.)
PALM = (.52, .64, .75, 1.)
EDGES = [(a, b, THUMB if start == 1 else PALM if a == 0 else FINGERS)
         for start in (1, 5, 9, 13, 17) for a, b in zip((0, *range(start, start+3)), range(start, start+4))]
EDGES += [(i, i+4, PALM) for i in (5, 9, 13)]


def build_mode(mode):
    if mode == 'fullhandvec':
        return Retargeter.from_yaml(str(FULLHANDVEC_CONFIG), 'right')
    if mode == 'avp_adaptive_thumb':
        return Retargeter.from_yaml(str(AVP_CONFIG), 'right')
    config = yaml.safe_load(BASE_CONFIG.read_text())
    if mode == 'off':
        return Retargeter.from_config(config, 'right')
    if mode == 'pinch':
        return Retargeter.from_yaml(str(PINCH_CONFIG), 'right')
    if mode == 'adaptive_thumb':
        return Retargeter.from_yaml(str(BASE_CONFIG.with_name('pico4_sharpa_hand_adaptive_thumb.yaml')), 'right')
    if mode == 'preferred':
        return Retargeter.from_yaml(str(BASE_CONFIG.with_name('pico4_sharpa_hand_thumb_tracking.yaml')), 'right')
    if mode == 'tip':
        from sharpa_thumb_tip_trial import build_retargeter
    elif mode == 'guided':
        from sharpa_thumb_guided_trial import build_retargeter
    else:
        raise ValueError(f'Unknown comparison mode: {mode}')
    return build_retargeter(config)


# Execute the pristine Retargeter in a separate interpreter. This avoids
# loading the editable installation or mixing upstream and modified modules.
_STOCK_RUNNER = r"""
from pathlib import Path
import pickle
import sys
import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root))
import anydexretarget
if not Path(anydexretarget.__file__).resolve().is_relative_to(root):
    raise RuntimeError('The stock package was not loaded from the upstream directory')

mode, config, recording, outfile = sys.argv[1:]
r = anydexretarget.Retargeter.from_yaml(config, 'right')
if hasattr(r.optimizer, 'set_timing_enabled'):
    r.optimizer.set_timing_enabled(False)
with open(recording, 'rb') as stream:
    frames = pickle.load(stream)
commands = []
for i, entry in enumerate(frames):
    commands.append(r.retarget(entry['right_fingers']))
    if (i + 1) % 500 == 0:
        print(f'{mode}: IK {i + 1}/{len(frames)}', flush=True)
np.savez(outfile, commands=commands, joints=r.optimizer.robot.dof_joint_names)
"""


def stock_commands(mode, upstream, recording, joint_names):
    config = upstream / 'example/config/adaptive' / STOCK_CONFIGS[mode]
    with TemporaryDirectory(prefix='sharpa-stock-') as scratch:
        archive = Path(scratch) / 'commands.npz'
        subprocess.run([sys.executable, '-c', _STOCK_RUNNER, mode, str(config),
                        str(recording.resolve()), str(archive)], cwd=upstream, check=True)
        with np.load(archive) as result:
            upstream_names = list(result['joints'])
            if len(upstream_names) != len(joint_names) or set(upstream_names) != set(joint_names):
                raise ValueError('Upstream and current Sharpa models expose different joints')
            return result['commands'][:, [upstream_names.index(name) for name in joint_names]]


def evaluate(mode, recording, cache, upstream=None):
    # Trust only the bundled local pickle. Its coordinates use metres.
    with recording.open('rb') as file:
        frames = np.asarray([entry['right_fingers'] for entry in pickle.load(file)], dtype=np.float64)
    if frames.ndim != 3 or frames.shape[1:] != (21, 3) or not np.isfinite(frames).all():
        raise ValueError('Invalid right-hand skeleton in the recording')
    if np.any(np.max(np.abs(frames), axis=(1, 2)) <= 1e-8):
        raise ValueError('A frame is missing its right hand')

    # All modes are scored against and shown with the same source frame.
    avp_comparison = mode in ('stock_avp', 'avp_adaptive_thumb', 'fullhandvec')
    reference = Retargeter.from_yaml(str(AVP_CONFIG if avp_comparison else BASE_CONFIG), 'right')
    from_stock = mode in STOCK_CONFIGS
    r = reference if from_stock else build_mode(mode)
    opt = r.optimizer
    if hasattr(opt, "set_timing_enabled"):
        opt.set_timing_enabled(False)
    model = mj.MjModel.from_xml_path(MODEL)
    data = mj.MjData(model)
    joint_names = opt.robot.dof_joint_names
    qpos_ids = [int(model.joint(name).qposadr[0]) for name in joint_names]
    thumb_indices = [joint_names.index(f'right_thumb_{name}') for name in ('CMC_FE', 'CMC_AA', 'MCP_FE')]
    step_ratio = 1 / (FPS * model.opt.timestep)
    link1 = getattr(opt, 'link1_indices', None)
    all_names = list(opt.computed_link_indices)
    all_offsets = opt.computed_link_offsets
    if link1 is None:
        link1 = list(range(len(all_names), len(all_names) + len(opt.link1_names)))
        all_names += [opt.robot.get_link_index(name) for name in opt.link1_names]
        all_offsets = np.vstack((all_offsets, np.zeros((len(link1), 3))))
    neutral_points = opt.robot.compute_points_batch(opt.neutral_qpos, all_names, all_offsets)
    wrist = opt.origin_indices[0]
    roots = neutral_points[np.asarray(link1)]
    forward = roots[1:].mean(axis=0) - neutral_points[wrist]
    forward /= np.linalg.norm(forward)
    lateral = roots[1] - roots[-1]
    lateral -= (lateral @ forward) * forward
    lateral /= np.linalg.norm(lateral)
    thumb_tip = opt.task_indices[0]
    thumb_base = link1[0]
    thumb_mcp = opt.link3_indices[0]
    common_opt = reference.optimizer
    commands = stock_commands(mode, upstream, recording, joint_names) if from_stock else None
    if commands is not None and (commands.shape != (len(frames), len(joint_names)) or not np.isfinite(commands).all()):
        raise ValueError(f'Invalid original retargeting commands for {mode}')
    assert len(qpos_ids) == model.nq

    from anydexretarget.retarget import apply_mediapipe_transformations

    poses, sources, errors, direct_errors, reaches, j1, gaps, four_errors, actual_tips, direct_targets = ([] for _ in range(10))
    for i, raw in enumerate(frames):
        qpos = commands[i] if commands is not None else r.retarget(raw)
        target_ctrl = map_retarget_qpos(qpos, HAND, joint_names)
        data.ctrl[:] = target_ctrl
        if i == 0:
            # Start all trials at their first commanded pose, with equivalent
            # settling, rather than counting an arbitrary halfway pose as tracking.
            data.qpos[qpos_ids] = qpos
            mj.mj_forward(model, data)
        nstep = round((i + 1) * step_ratio) - round(i * step_ratio)
        mj.mj_step(model, data, nstep=nstep)
        pts = opt.robot.compute_points_batch(data.qpos[qpos_ids], all_names, all_offsets)
        src = apply_mediapipe_transformations(raw, reference.hand_side)
        if reference.rotation_xyz:
            src = reference._apply_rotation(src)
        scaled_tips = common_opt._compute_adaptive_targets(src, None)[0] / 100.
        # A second reference uses only wrist and tip. This unscaled target is
        # held fixed across trials; it is not a claim about real calibration.
        direct_target = src[4] - src[0]
        actual = pts[thumb_tip] - pts[wrist]
        errors.append(1000 * np.linalg.norm(actual - scaled_tips[0]))
        direct_errors.append(1000 * np.linalg.norm(actual - direct_target))
        actual_tips.append(actual)
        direct_targets.append(direct_target)
        four_actual = pts[np.asarray(opt.task_indices[1:])] - pts[wrist]
        four_errors.append(1000 * np.mean(np.linalg.norm(four_actual - scaled_tips[1:], axis=1)))
        reaches.append(1000 * ((pts[thumb_mcp] - pts[thumb_base]) @ lateral))
        j1.append(np.rad2deg(qpos[thumb_indices]))
        gaps.append(1000 * np.min(np.linalg.norm(src[[8, 12, 16, 20]] - src[4], axis=1)))
        poses.append(data.qpos.copy())
        sources.append(src)
        if (i + 1) % 500 == 0:
            print(f'{mode}: {i+1}/{len(frames)}', flush=True)

    e, direct, gap, reach = map(np.asarray, (errors, direct_errors, gaps, reaches))
    near = gap < 20
    far = gap >= 40
    movement = np.diff(np.asarray(actual_tips), axis=0)
    target_movement = np.diff(np.asarray(direct_targets), axis=0)
    angles = np.asarray(j1)
    metrics = {
        'frames': len(frames),
        'segment_scaled_tip_rmse_mm': float(np.sqrt(np.mean(e**2))),
        'raw_wrist_tip_rmse_mm': float(np.sqrt(np.mean(direct**2))),
        'raw_wrist_tip_p90_mm': float(np.quantile(direct, .9)),
        'raw_wrist_tip_far_mean_mm': float(np.mean(direct[far])) if far.any() else None,
        'raw_wrist_tip_near_mean_mm': float(np.mean(direct[near])) if near.any() else None,
        'tip_motion_corr': float(np.corrcoef(movement.ravel(), target_movement.ravel())[0,1]) if movement.std() > 1e-9 else None,
        'tip_step_p95_mm': float(1000*np.quantile(np.linalg.norm(movement, axis=1), .95)),
        'mcp_lateral_median_mm': float(np.median(reach)),
        'mcp_lateral_p10_mm': float(np.quantile(reach, .1)),
        'j1_command_deg': [float(angles[:, 0].min()), float(angles[:, 0].max())],
        'j2_negative_frac': float(np.mean(angles[:, 1] < 0.0)),
        'j3_positive_frac': float(np.mean(angles[:, 2] > 0.0)),
        'j2_median_deg': float(np.median(angles[:, 1])),
        'j3_median_deg': float(np.median(angles[:, 2])),
        'four_tip_mean_mm': float(np.mean(four_errors)),
    }
    # Finish writing before marking the cache as ready for the GUI.
    tmp = cache / f'.{mode}.npz'
    np.savez_compressed(tmp, poses=poses, sources=sources, errors=direct, gaps=gap, reaches=reach,
                        j1=j1, metrics=json.dumps(metrics))
    tmp.replace(cache / f'{mode}.npz')
    print(f'{mode} {json.dumps(metrics)}', flush=True)
    return metrics


def show(cache, modes, start=1):
    import glfw
    from mujoco import viewer

    spec = mj.MjSpec()
    spec.modelname = 'Sharpa 01 SE | AVP1 Thumb Trials'
    offset = .224 * (np.arange(len(modes)+1) - len(modes)/2)
    for i, y in enumerate(offset[1:]):
        spec.attach(mj.MjSpec.from_file(MODEL), frame=spec.worldbody.add_frame(pos=[0., y, 0.]), prefix=f't{i}_')
    model = spec.compile()
    model.vis.global_.fovy = 40
    data = mj.MjData(model)
    single = mj.MjModel.from_xml_path(MODEL)
    addresses = []
    for k in range(len(modes)):
        addresses.append([int(model.joint(f't{k}_' + single.joint(i).name).qposadr[0]) for i in range(single.njnt)])
    idmat = np.eye(3).ravel()
    views = [(180, -17), (150, -15), (210, -15), (180, 57)]
    keys = SimpleQueue()
    loaded = {}
    cache_stamps = {}
    if start <= 0:
        raise ValueError('Start frame must be positive')
    selected = list(modes)
    can_show_off = modes[0] not in STOCK_CONFIGS and (cache / 'off.npz').is_file()
    load_modes = dict.fromkeys([*modes, 'off'] if can_show_off else modes)

    def g(scene, kind, size, pos, color):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, kind, size, pos, idmat, color)
        geom.category = mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
        return geom

    with viewer.launch_passive(model, data, key_callback=keys.put,
                               show_left_ui=False, show_right_ui=False) as gui:
        def camera(preset):
            gui.cam.azimuth, gui.cam.elevation = views[preset]
            gui.cam.distance = .54 + .13 * len(selected)
            gui.cam.lookat[:] = [0., .015, .083]

        with gui.lock():
            gui.opt.geomgroup[3] = 0
            camera(0)
        frame, paused = start - 1, False
        last = monotonic()
        next_scan = 0.
        print('Opened native MuJoCo comparison viewer', flush=True)
        while gui.is_running():
            tick = monotonic()
            if tick >= next_scan:
                for mode in load_modes:
                    file = cache / f'{mode}.npz'
                    if not file.exists():
                        continue
                    stamp = file.stat().st_mtime_ns
                    if cache_stamps.get(mode) != stamp:
                        with np.load(file) as arr:
                            loaded[mode] = {name: arr[name] for name in arr.files}
                        cache_stamps[mode] = stamp
                        print(f'Loaded {mode}: {len(loaded[mode]["sources"])} frames', flush=True)
                next_scan = tick + .6
            n = len(loaded[modes[0]]['sources']) if all(m in loaded for m in modes) else 0
            if n and any(len(loaded[m]['sources']) != n for m in modes):
                raise ValueError('The cached modes must use the same recording length')
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == glfw.KEY_P:
                    paused = not paused
                elif key == glfw.KEY_R:
                    frame, last = 0, tick
                elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
                    paused = True
                    if n:
                        frame = (frame + (1 if key == glfw.KEY_RIGHT else -1)) % n
                elif key in (glfw.KEY_DOWN, glfw.KEY_UP):
                    if n:
                        frame = (frame + (90 if key == glfw.KEY_UP else -90)) % n
                elif key == glfw.KEY_B and can_show_off and modes[0] != 'off':
                    selected[0] = 'off' if selected[0] != 'off' else modes[0]
                elif glfw.KEY_1 <= key <= glfw.KEY_4:
                    with gui.lock():
                        camera(key - glfw.KEY_1)
            steps = int((tick - last) * FPS)
            if paused or not n:
                last = tick
            elif steps:
                frame = (frame + steps) % n
                last += steps / FPS
            if n:
                frame %= n
            summary = []
            with gui.lock():
                for mode, addr in zip(selected, addresses):
                    trial = loaded.get(mode)
                    if n and trial is not None and frame < len(trial['poses']):
                        data.qpos[addr] = trial['poses'][frame]
                        summary.append(f'{trial["errors"][frame]:>4.0f} mm / ' + '/'.join(
                            f'{a:+.0f} deg' for a in np.atleast_1d(trial['j1'][frame])))
                    else:
                        data.qpos[addr] = 0.
                        summary.append('computing...')
                mj.mj_forward(model, data)
                scene = gui.user_scn
                scene.ngeom = 0
                if n:
                    pts = loaded[modes[0]]['sources'][frame] + [0., offset[0], 0.]
                    for a, b, color in EDGES:
                        geom = g(scene, mj.mjtGeom.mjGEOM_CAPSULE, [.0018, 0., 0.], pts[a], color)
                        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, .0018, pts[a], pts[b])
                    for i, p in enumerate(pts):
                        g(scene, mj.mjtGeom.mjGEOM_SPHERE, [.0033]*3, p, THUMB if 1 <= i <= 4 else FINGERS)
                for y, label in zip(offset, ['AVP1  /  SOURCE', *(LABELS[m] for m in selected)]):
                    g(scene, mj.mjtGeom.mjGEOM_LABEL, [0.]*3, [0., y, -.04], (1., 1., 1., 1.)).label = label
            gui.set_texts([
                (None, mj.mjtGridPos.mjGRID_TOPLEFT, 'AVP1 / RIGHT HAND\n' + '\n'.join(LABELS[m] for m in selected),
                 f'{frame+1:04d}/{n or "pending"} {"PAUSED" if paused else ""} | wrist-tip error / J1 J2 J3 commands\n' + '\n'.join(summary)),
                (None, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                 'P: pause   R: restart   Left/Right: frame   Up/Down: 3s   1-4: views   Drag/scroll: orbit/zoom'
                 + ('   B: compare no-target' if can_show_off else ''), None),
            ])
            gui.sync()
            sleep(max(0., 1 / FPS + tick - monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--compute', action='store_true')
    action.add_argument('--view', action='store_true')
    parser.add_argument('--modes', nargs='+', choices=(*MODES, 'preferred', 'adaptive_thumb', 'avp_adaptive_thumb', 'fullhandvec', *STOCK_CONFIGS))
    parser.add_argument('--upstream-dir', type=Path, help='Extracted pristine upstream repo, for stock IK')
    parser.add_argument('--recording', type=Path, default=EXAMPLE / 'data/avp1.pkl')
    parser.add_argument('--cache', type=Path, default=Path('/tmp/sharpa-thumb-avp1-trials'))
    parser.add_argument('--start', type=int, default=1, help='Initial one-based replay frame (with --view)')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.view:
        show(args.cache, args.modes or STOCK_COMPARISON, args.start)
    else:
        modes = args.modes or (STOCK_COMPARISON if args.upstream_dir else ('tip', 'preferred'))
        upstream = args.upstream_dir.resolve() if args.upstream_dir else None
        if set(modes) & STOCK_CONFIGS.keys() and (upstream is None or not (upstream / 'anydexretarget').is_dir()):
            parser.error('Pass --upstream-dir with an extracted original repo for stock modes')
        with ProcessPoolExecutor(max_workers=len(modes)) as pool:
            futures = [pool.submit(evaluate, m, args.recording, args.cache, upstream) for m in modes]
            for task in futures:
                task.result()


if __name__ == '__main__':
    main()
