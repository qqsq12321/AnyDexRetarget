"""Measure retargeting quality per input source on one shared capture.

Unlike ``compare_input_sources.py`` (which also reports tracking coverage and
hand-model stability), everything here is about what the retargeter did with the
input it was given: did the robot hand reach the pose the optimizer asked for,
and did the operator's gesture survive the transfer.

Per frame and per source:

  fingertip error     robot FK wrist->tip vector vs the optimizer's target, mm
  opposition transfer robot thumb-tip<->finger-tip distance vs the intended one, mm
  opposition success  of the frames whose input says the fingers touched,
                      the share where the robot also closed to the threshold
  flexion span        robot tip-to-wrist distance at the input's most closed /
                      most open frames: can the hand reach a fist and open again
  joint saturation    share of commands sitting on a joint limit (clipped motion)
  command jitter      per-second change of the commands actually sent
  solve time          per-frame retarget wall time

No ground truth is involved: every number compares the robot against the target
derived from that source's own input, which is what retargeting is responsible for.

    python test/retarget_quality.py <session> --robot sharpa --hand right
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, EXAMPLE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from anydexretarget import Retargeter
from compare_input_sources import LOADERS, ROBOT_NAME_MAP, SOURCES, capture_timing, config_dir


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_LANDMARKS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
M_TO_CM, CM_TO_MM = 100.0, 10.0
# Contact threshold on the human hand and on the robot hand.
TOUCH_MM = 25.0
LIMIT_TOL_RAD = np.radians(1.0)


def robot_tip_vectors(optimizer, qpos: np.ndarray) -> np.ndarray:
    """Robot wrist->fingertip vectors in cm, the same quantity the loss uses."""
    positions = optimizer.robot.compute_points_batch(
        qpos, optimizer.computed_link_indices, optimizer.computed_link_offsets) * M_TO_CM
    return positions[optimizer.task_indices] - positions[optimizer.origin_indices[0]]


def measure(source: str, frames: dict[int, dict], indices: list[int], hand: str,
            robot_file: str, optimizer_name: str) -> dict:
    config = (EXAMPLE_ROOT / f"config/{optimizer_name}/{config_dir(source)}"
              / f"{config_dir(source)}_{robot_file}.yaml")
    if not config.is_file():
        raise FileNotFoundError(f"Missing config for {source}: {config}")
    retargeter = Retargeter.from_yaml(str(config), hand)
    optimizer = retargeter.optimizer
    lower, upper = optimizer.opt_lower_bounds, optimizer.opt_upper_bounds

    rows = []
    for index in indices:
        points = frames.get(index, {}).get(hand)
        if points is None:
            rows.append(None)
            continue
        tic = time.perf_counter()
        qpos, verbose = retargeter.retarget_verbose(points)
        solve_ms = (time.perf_counter() - tic) * 1000.0
        keypoints = verbose["mediapipe_kp"]
        alphas = verbose.get("pinch_alphas")
        target_tips, _, _ = optimizer._compute_adaptive_targets(keypoints, alphas)
        robot_tips = robot_tip_vectors(optimizer, qpos)

        # Human contact distances from the raw input, before any scaling.
        human_mm = np.array([np.linalg.norm(points[TIP_LANDMARKS["thumb"]] - points[TIP_LANDMARKS[f]]) * 1000.0
                             for f in FINGERS[1:]])
        intended_mm = np.linalg.norm(target_tips[0] - target_tips[1:], axis=1) * CM_TO_MM
        robot_mm = np.linalg.norm(robot_tips[0] - robot_tips[1:], axis=1) * CM_TO_MM
        rows.append(dict(
            tip_err_mm=np.linalg.norm(robot_tips - target_tips, axis=1) * CM_TO_MM,
            human_touch_mm=human_mm, intended_touch_mm=intended_mm, robot_touch_mm=robot_mm,
            robot_tip_reach_mm=np.linalg.norm(robot_tips, axis=1) * CM_TO_MM,
            human_tip_reach_mm=np.array([np.linalg.norm(points[TIP_LANDMARKS[f]]) * 1000.0 for f in FINGERS]),
            saturated=((qpos <= lower + LIMIT_TOL_RAD) | (qpos >= upper - LIMIT_TOL_RAD)),
            qpos=np.asarray(qpos, dtype=np.float64), solve_ms=solve_ms,
        ))
    return dict(source=source, config=str(config.relative_to(EXAMPLE_ROOT)), rows=rows,
                joint_names=list(optimizer.robot.dof_joint_names),
                limits_deg=np.degrees(np.stack([lower, upper], axis=1)).tolist())


def summarize(result: dict, fps: float) -> dict:
    rows = [r for r in result["rows"] if r is not None]
    if not rows:
        raise ValueError(f"{result['source']} produced no retargeted frames")
    tip_err = np.stack([r["tip_err_mm"] for r in rows])
    human = np.stack([r["human_touch_mm"] for r in rows])
    intended = np.stack([r["intended_touch_mm"] for r in rows])
    robot = np.stack([r["robot_touch_mm"] for r in rows])
    reach = np.stack([r["robot_tip_reach_mm"] for r in rows])
    human_reach = np.stack([r["human_tip_reach_mm"] for r in rows])
    saturated = np.stack([r["saturated"] for r in rows])
    qpos = np.stack([r["qpos"] for r in rows])

    # Jitter only across frames that are consecutive in the capture.
    tracked = [r is not None for r in result["rows"]]
    steps = [np.abs(b["qpos"] - a["qpos"]) * fps
             for a, b, ta, tb in zip(result["rows"][:-1], result["rows"][1:], tracked[:-1], tracked[1:])
             if ta and tb]
    jitter = np.stack(steps) if steps else None

    touching = human < TOUCH_MM
    success = {f: (float((robot[:, i][touching[:, i]] < TOUCH_MM).mean()) if touching[:, i].any() else None)
               for i, f in enumerate(FINGERS[1:])}
    # Fist / open reference frames chosen from the input, not the robot.
    closed = human_reach.sum(axis=1).argmin()
    opened = human_reach.sum(axis=1).argmax()
    return dict(
        source=result["source"], config=result["config"],
        frames=len(result["rows"]), retargeted_frames=len(rows),
        tip_error_mm_mean=float(tip_err.mean()), tip_error_mm_p95=float(np.percentile(tip_err, 95)),
        tip_error_mm_per_finger={f: float(tip_err[:, i].mean()) for i, f in enumerate(FINGERS)},
        opposition_transfer_mm_mean=float(np.abs(robot - intended).mean()),
        opposition_transfer_mm_p95=float(np.percentile(np.abs(robot - intended), 95)),
        opposition_touch_frames={f: int(touching[:, i].sum()) for i, f in enumerate(FINGERS[1:])},
        opposition_success=success,
        robot_touch_mm_when_touching={f: (float(robot[:, i][touching[:, i]].mean())
                                          if touching[:, i].any() else None)
                                      for i, f in enumerate(FINGERS[1:])},
        fist_frame=int(closed), open_frame=int(opened),
        robot_reach_mm_fist={f: float(reach[closed, i]) for i, f in enumerate(FINGERS)},
        robot_reach_mm_open={f: float(reach[opened, i]) for i, f in enumerate(FINGERS)},
        flexion_span_mm={f: float(reach[opened, i] - reach[closed, i]) for i, f in enumerate(FINGERS)},
        joint_saturation=float(saturated.mean()),
        joint_saturation_per_joint=dict(zip(result["joint_names"], saturated.mean(axis=0).round(4).tolist())),
        command_jitter_deg_per_s=float(np.degrees(jitter.mean())) if jitter is not None else None,
        command_jitter_p95_deg_per_s=float(np.degrees(np.percentile(jitter, 95))) if jitter is not None else None,
        command_range_deg={n: float(np.degrees(qpos[:, i].max() - qpos[:, i].min()))
                           for i, n in enumerate(result["joint_names"])},
        solve_ms_p50=float(np.median([r["solve_ms"] for r in rows])),
        solve_ms_p95=float(np.percentile([r["solve_ms"] for r in rows], 95)),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--robot", default="sharpa", choices=list(ROBOT_NAME_MAP))
    p.add_argument("--hand", default="right", choices=["left", "right"])
    p.add_argument("--optimizer", default="adaptive", choices=["adaptive", "vector", "dexpilot"])
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)

    recorded, span, fps = capture_timing(a.session)
    frames = {s: LOADERS[s](a.session) for s in a.sources}
    indices = sorted(set.intersection(*(set(f) for f in frames.values())))
    if not indices:
        raise ValueError("The sources share no frames")
    print(f"{recorded} frames, {span:.1f} s, {fps:.1f} fps; {len(indices)} shared; "
          f"{a.hand} hand, {ROBOT_NAME_MAP[a.robot]}, {a.optimizer}", flush=True)

    summaries = []
    for source in a.sources:
        result = measure(source, frames[source], indices, a.hand, ROBOT_NAME_MAP[a.robot], a.optimizer)
        summaries.append(summarize(result, fps))
        s = summaries[-1]
        ok = [v for v in s["opposition_success"].values() if v is not None]
        print(f"  {source:<14} tip_err {s['tip_error_mm_mean']:5.1f} mm (p95 {s['tip_error_mm_p95']:5.1f})  "
              f"opp_transfer {s['opposition_transfer_mm_mean']:5.1f} mm  "
              f"opp_success {np.mean(ok) * 100 if ok else float('nan'):5.1f}%  "
              f"sat {s['joint_saturation'] * 100:4.1f}%  "
              f"jitter {s['command_jitter_deg_per_s']:5.1f} deg/s  "
              f"solve {s['solve_ms_p50']:5.1f} ms", flush=True)

    report = dict(session=str(a.session.resolve()), robot=ROBOT_NAME_MAP[a.robot], hand=a.hand,
                  optimizer=a.optimizer, recorded_frames=recorded, capture_seconds=span, capture_fps=fps,
                  shared_frames=len(indices), touch_threshold_mm=TOUCH_MM, sources=summaries,
                  notes=["Every number compares the robot against the target built from that source's "
                         "own input; no ground truth is involved.",
                         "Each source uses its own calibrated config, so differences include calibration.",
                         "opposition_success counts frames whose raw input says the fingertips were within "
                         f"{TOUCH_MM:g} mm, and asks whether the robot also closed within {TOUCH_MM:g} mm.",
                         "Jitter is measured on the filtered commands, after the Retargeter's low-pass."])
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {a.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
