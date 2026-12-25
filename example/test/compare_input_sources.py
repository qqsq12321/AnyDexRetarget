"""Compare hand-tracking input sources on one shared capture, through retargeting.

Three sources observe the same recorded PICO session and are retargeted to the
same robot hand, each through its own calibrated config:

  pico4          PICO system hand tracking (OpenXR 26 joints, recorded live)
  pico_umetrack  UmeTrack on the stereo frames (Hand repo, recorded live)
  pico_fah       FAH-S on the left frames (offline rerun, scripts/pico_offline_fah.py)

There is no ground truth here, so nothing below measures accuracy.  What it
does measure: how much of the capture each source tracks, how steady its hand
model and its retargeted joints are, how well the optimizer can fit it, and how
far the resulting robot commands sit from the other sources.

    python test/compare_input_sources.py <session> --robot sharpa --hand right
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
from input.cli import config_dir_for
from input.pico4 import JOINT_21_INDICES

SOURCES = ("pico4", "pico_umetrack", "pico_fah", "pico_fah_l")
ROBOT_NAME_MAP = {"sharpa": "sharpa_hand", "linker_l20": "linker_l20", "wuji": "wuji_hand",
                  "shadow": "shadow_hand", "inspire": "inspire_hand", "gaia": "gaia_hand20",
                  "revo3": "revo3_hand"}

# MediaPipe segment chains per finger: MCP->PIP->DIP->TIP, and wrist->MCP.
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def _wrist_relative(points: np.ndarray) -> np.ndarray | None:
    points = np.asarray(points, dtype=np.float32).reshape(21, 3)
    if not np.all(np.isfinite(points)):
        return None
    return points - points[0].copy()


def load_pico4(session: Path) -> dict[int, dict]:
    """PICO system hand tracking: OpenXR 26 joints in `local` space, metres."""
    frames = {json.loads(l)["timestamp_ns"]: json.loads(l)["frame_index"]
              for l in (session / "frames/frames.jsonl").read_text().splitlines() if l.strip()}
    out: dict[int, dict] = {}
    for line in (session / "pico_hands_processed.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        index = frames.get(record.get("capture_timestamp_ns"))
        if index is None:
            continue
        hands = {}
        for side, hand in (record.get("hands") or {}).items():
            joints = hand.get("joints")
            if not hand.get("is_active") or not isinstance(joints, list) or len(joints) != 26:
                continue
            try:
                full = np.array([j["position_m"] for j in joints], dtype=np.float32)
            except (KeyError, TypeError, ValueError):
                continue
            points = _wrist_relative(full[JOINT_21_INDICES])
            if points is not None:
                hands[side] = points
        out[index] = hands
    return out


def load_umetrack(session: Path) -> dict[int, dict]:
    """UmeTrack: 21 landmarks in the left-camera frame, millimetres."""
    out: dict[int, dict] = {}
    for line in (session / "landmarks.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        hands = {}
        for side, hand in (record.get("hands") or {}).items():
            keypoints = (hand or {}).get("keypoints_21") or {}
            values = keypoints.get("landmarks_xyz_mm")
            if values is None:
                continue
            try:
                points = _wrist_relative(np.asarray(values, dtype=np.float32) / 1000.0)
            except ValueError:
                continue
            if points is not None:
                hands[side] = points
        out[record["frame_index"]] = hands
    return out


def load_fah(session: Path, subdir: str = "fah_offline") -> dict[int, dict]:
    """FAH: 21 joints in the left-camera frame, metres; best score per side."""
    out: dict[int, dict] = {}
    path = session / subdir / "predictions.jsonl"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        best: dict[str, tuple[float, np.ndarray]] = {}
        for hand in record.get("hands") or []:
            points = _wrist_relative(hand["joints3d"])
            if points is None:
                continue
            side = "right" if hand.get("is_right") else "left"
            score = float(hand.get("score") or 0.0)
            if side not in best or score > best[side][0]:
                best[side] = (score, points)
        out[record["frame_index"]] = {s: v[1] for s, v in best.items()}
    return out


def load_fah_l(session: Path) -> dict[int, dict]:
    """FAH-L, from scripts/pico_offline_fah.py --backbone l."""
    return load_fah(session, "fah_l_offline")


LOADERS = {"pico4": load_pico4, "pico_umetrack": load_umetrack, "pico_fah": load_fah,
           "pico_fah_l": load_fah_l}

# pico_fah_l is offline-only and reuses the pico_fah calibration, so FAH-L and
# FAH-S differ by model alone.
CONFIG_DIRS = {"pico_fah_l": "pico_fah"}


def config_dir(source: str) -> str:
    return CONFIG_DIRS.get(source, config_dir_for(source))


def capture_timing(session: Path) -> tuple[int, float, float]:
    """(frames, seconds, fps) from the frame manifest.

    Read from frames.jsonl rather than sequence.json: a capture interrupted
    before its cleanup leaves sequence.json's counters at 0 and its timestamps
    null, while the manifest still describes every frame actually written.
    """
    stamps = [json.loads(l)["left_timestamp_ns"]
              for l in (session / "frames/frames.jsonl").read_text().splitlines() if l.strip()]
    if len(stamps) < 2:
        raise ValueError(f"Need at least two recorded frames in {session}")
    span = (max(stamps) - min(stamps)) / 1e9
    return len(stamps), span, (len(stamps) - 1) / span


def bone_lengths(points: np.ndarray) -> np.ndarray:
    """Wrist->MCP plus the three phalanges of each finger, in millimetres."""
    out = []
    for chain in FINGERS.values():
        previous = 0
        for index in chain:
            out.append(np.linalg.norm(points[index] - points[previous]) * 1000.0)
            previous = index
    return np.array(out)


def retarget_source(source: str, frames: dict[int, dict], indices: list[int], hand: str,
                     robot_file: str, optimizer: str) -> dict:
    """Retarget one source through its own config; the filter sees frames in order."""
    config = EXAMPLE_ROOT / f"config/{optimizer}/{config_dir(source)}/{config_dir(source)}_{robot_file}.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"Missing config for {source}: {config}")
    retargeter = Retargeter.from_yaml(str(config), hand)

    qpos, costs, bones, tracked, latencies = [], [], [], [], []
    for index in indices:
        points = frames.get(index, {}).get(hand)
        if points is None:
            tracked.append(False)
            qpos.append(None)
            continue
        tracked.append(True)
        bones.append(bone_lengths(points))
        tic = time.perf_counter()
        angles, verbose = retargeter.retarget_verbose(points)
        latencies.append((time.perf_counter() - tic) * 1000.0)
        qpos.append(np.asarray(angles, dtype=np.float64))
        cost = verbose.get("cost")
        if cost is not None:
            costs.append(float(cost))
    return dict(source=source, config=str(config.relative_to(EXAMPLE_ROOT)), qpos=qpos,
                tracked=np.array(tracked), costs=np.array(costs), bones=np.array(bones),
                retarget_ms=np.array(latencies),
                joint_names=list(retargeter.optimizer.robot.dof_joint_names))


def jitter(values: np.ndarray, tracked: np.ndarray, fps: float) -> dict:
    """Per-step change across consecutive tracked frames, as a speed."""
    pairs = [(a, b) for a, b, ok_a, ok_b in zip(values[:-1], values[1:], tracked[:-1], tracked[1:])
             if ok_a and ok_b]
    if not pairs:
        return dict(samples=0)
    steps = np.array([np.abs(b - a) for a, b in pairs]) * fps
    return dict(samples=len(pairs), mean=float(steps.mean()), p95=float(np.percentile(steps, 95)),
                per_joint_mean=steps.mean(axis=0).tolist())


def pairwise_differences(results: dict[str, dict], indices: list[int]) -> dict:
    """Joint-command differences on frames where both sources tracked the hand."""
    out = {}
    names = list(results)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            qa, qb = results[a]["qpos"], results[b]["qpos"]
            both = [(x, y) for x, y in zip(qa, qb) if x is not None and y is not None]
            if not both:
                out[f"{a}|{b}"] = dict(samples=0)
                continue
            diff = np.abs(np.array([x for x, _ in both]) - np.array([y for _, y in both]))
            out[f"{a}|{b}"] = dict(samples=len(both), mean_rad=float(diff.mean()),
                                   p95_rad=float(np.percentile(diff, 95)),
                                   mean_deg=float(np.degrees(diff.mean())),
                                   max_joint_mean_deg=float(np.degrees(diff.mean(axis=0)).max()))
    return out


def summarize(result: dict, indices: list[int], fps: float) -> dict:
    tracked = result["tracked"]
    bones, costs = result["bones"], result["costs"]
    angles = [q for q in result["qpos"] if q is not None]
    # Bone lengths come from one person's hand, so a source that rescales the
    # hand frame to frame is the unsteady one; spread is reported per segment.
    bone_spread = (bones.std(axis=0) / np.maximum(bones.mean(axis=0), 1e-6) * 100.0
                   if len(bones) > 1 else np.array([]))
    out = dict(
        source=result["source"], config=result["config"],
        frames=len(indices), tracked_frames=int(tracked.sum()),
        coverage=float(tracked.mean()) if len(tracked) else 0.0,
        longest_gap_frames=int(max((len(run) for run in "".join(
            "1" if t else "0" for t in tracked).split("1") if run), default=0)),
        # bones index 8 is wrist->middle MCP, the repo's reference palm size (92 mm).
        palm_mm=float(bones[:, 8].mean()) if len(bones) else None,
        palm_spread_pct=float(bones[:, 8].std() / bones[:, 8].mean() * 100.0) if len(bones) > 1 else None,
        bone_spread_per_finger_pct={name: float(bone_spread[i * 4:(i + 1) * 4].mean())
                                    for i, name in enumerate(FINGERS)} if bone_spread.size else None,
        bone_spread_mean_pct=float(bone_spread.mean()) if bone_spread.size else None,
        bone_spread_max_pct=float(bone_spread.max()) if bone_spread.size else None,
        retarget_cost_mean=float(costs.mean()) if costs.size else None,
        retarget_cost_p95=float(np.percentile(costs, 95)) if costs.size else None,
        retarget_ms_p50=float(np.median(result["retarget_ms"])) if result["retarget_ms"].size else None,
    )
    if angles:
        stacked = np.array(angles)
        step = jitter(result["qpos"], tracked, fps)
        out["joint_jitter_deg_per_s"] = float(np.degrees(step["mean"])) if step["samples"] else None
        out["joint_jitter_p95_deg_per_s"] = float(np.degrees(step["p95"])) if step["samples"] else None
        out["joint_range_deg_mean"] = float(np.degrees(stacked.max(0) - stacked.min(0)).mean())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="Hand-repo capture with frames/, landmarks.jsonl, "
                                              "pico_hands_processed.jsonl and fah_offline/")
    p.add_argument("--robot", default="sharpa", choices=list(ROBOT_NAME_MAP))
    p.add_argument("--hand", default="right", choices=["left", "right"])
    p.add_argument("--optimizer", default="adaptive", choices=["adaptive", "vector", "dexpilot"])
    p.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    p.add_argument("--output", type=Path, help="write the full result JSON here")
    a = p.parse_args(argv)

    recorded, span, fps = capture_timing(a.session)

    frames = {source: LOADERS[source](a.session) for source in a.sources}
    # Compare only where every source could have produced a result: pico4 and
    # UmeTrack were written live and cover a subset of the recorded frames.
    indices = sorted(set.intersection(*(set(f) for f in frames.values())))
    if not indices:
        raise ValueError("The sources share no frames")
    print(f"{recorded} recorded frames, {span:.1f} s, {fps:.1f} fps; "
          f"{len(indices)} shared by {', '.join(a.sources)}", flush=True)

    robot_file = ROBOT_NAME_MAP[a.robot]
    results, summaries = {}, []
    for source in a.sources:
        results[source] = retarget_source(source, frames[source], indices, a.hand, robot_file, a.optimizer)
        summaries.append(summarize(results[source], indices, fps))
        s = summaries[-1]
        print(f"  {source:<14} coverage {s['coverage'] * 100:5.1f}%  "
              f"palm {s['palm_mm'] or float('nan'):5.1f} mm  "
              f"bone spread {s['bone_spread_mean_pct'] or float('nan'):4.1f}%  "
              f"cost {s['retarget_cost_mean'] or float('nan'):7.3f}  "
              f"jitter {s.get('joint_jitter_deg_per_s') or float('nan'):6.1f} deg/s", flush=True)

    report = dict(
        session=str(a.session.resolve()), robot=robot_file, hand=a.hand, optimizer=a.optimizer,
        recorded_frames=sequence["recorded_pairs"], capture_seconds=span, capture_fps=fps,
        shared_frames=len(indices), sources=summaries,
        pairwise_joint_differences=pairwise_differences(results, indices),
        joint_names=results[a.sources[0]]["joint_names"],
        notes=["No ground truth: nothing here measures accuracy.",
               "Each source uses its own calibrated config, so differences include calibration.",
               "pico4 reports in OpenXR `local` space, the others in the left-camera frame; "
               "retargeting is wrist-relative and estimates the wrist frame, so a global rotation cancels.",
               "Jitter is the per-second change of the retargeted joint commands after the "
               "Retargeter's own low-pass filter."])
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {a.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
