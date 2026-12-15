"""Pick the hardest windows of a PICO capture and export them as standalone clips.

"Hard" is measured, not guessed.  Each frame is scored on four signals that make
hand tracking and retargeting fail:

  speed        mean fingertip speed (mm/s) - fast motion blurs and breaks the
               temporal refiner
  size         wrist->middle-MCP length as seen in the image (mm) - a small hand
               means it is far away and few pixels are available
  proximity    wrist-to-wrist distance between the two hands (mm) - hands close
               together occlude each other
  tracking     share of the four sources that report the hand at all

The score is the mean of the signals' per-frame percentiles, so no unit has to be
chosen by hand.  Windows are non-overlapping, at most one per capture region.

    python select_challenging_clips.py <session> --top 2 --seconds 8
    python select_challenging_clips.py <session> --top 2 --seconds 8 --export <out dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, EXAMPLE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TIPS = (4, 8, 12, 16, 20)
SOURCES = ("pico4", "pico_umetrack", "pico_fah", "pico_fah_l")


def load_absolute_wrists(session: Path) -> dict[int, dict]:
    """Wrist positions in the left-camera frame, metres: FAH keeps them in joints3d[0]."""
    out: dict[int, dict] = {}
    for line in (session / "fah_offline/predictions.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        hands = {}
        for hand in record.get("hands") or []:
            points = np.asarray(hand["joints3d"], dtype=np.float64).reshape(21, 3)
            if not np.all(np.isfinite(points)):
                continue
            side = "right" if hand.get("is_right") else "left"
            if side not in hands or float(hand.get("score") or 0) > hands[side][0]:
                hands[side] = (float(hand.get("score") or 0), points)
        out[record["frame_index"]] = {s: v[1] for s, v in hands.items()}
    return out


def source_presence(session: Path) -> dict[int, int]:
    """How many of the four sources report the right hand in each frame."""
    from compare_input_sources import LOADERS

    counts: dict[int, int] = {}
    for name in SOURCES:
        try:
            frames = LOADERS[name](session)
        except FileNotFoundError:
            continue
        for index, hands in frames.items():
            counts[index] = counts.get(index, 0) + (hands.get("right") is not None)
    return counts


def per_frame(session: Path, fps: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    hands = load_absolute_wrists(session)
    presence = source_presence(session)
    indices = sorted(hands)
    speed = np.full(len(indices), np.nan)
    size = np.full(len(indices), np.nan)
    proximity = np.full(len(indices), np.nan)
    tracking = np.full(len(indices), np.nan)
    previous = None
    for k, index in enumerate(indices):
        hand = hands[index]
        right, left = hand.get("right"), hand.get("left")
        # joints3d is in the camera frame, so the palm length is the wrist->middle-MCP
        # offset, not the distance from the camera origin.
        observed = right if right is not None else left
        size[k] = np.linalg.norm(observed[9] - observed[0]) * 1000.0
        if right is not None and left is not None:
            proximity[k] = np.linalg.norm(right[0] - left[0]) * 1000.0
        tracking[k] = presence.get(index, 0) / len(SOURCES)
        if right is not None:
            tips = right[list(TIPS)]
            if previous is not None:
                speed[k] = np.linalg.norm(tips - previous, axis=1).mean() * fps * 1000.0
            previous = tips
    return np.array(indices), dict(speed=speed, size=size, proximity=proximity, tracking=tracking)


def score(signals: dict[str, np.ndarray]) -> np.ndarray:
    """Rank each signal, lower-is-harder for size/proximity/tracking, then average."""
    parts = []
    speed = signals["speed"]
    if np.isfinite(speed).any():
        parts.append(np.nan_to_num(speed / max(np.nanmax(speed), 1e-9)))
    size = signals["size"]
    if np.isfinite(size).any():
        parts.append(1.0 - np.nan_to_num(size, nan=np.nanmax(size)) / np.nanmax(size))
    proximity = signals["proximity"]
    if np.isfinite(proximity).any():
        parts.append(1.0 - np.nan_to_num(proximity, nan=np.nanmax(proximity)) / max(np.nanmax(proximity), 1e-9))
    parts.append(1.0 - np.nan_to_num(signals["tracking"]))
    return np.mean(parts, axis=0)


def pick(indices: np.ndarray, hardware: np.ndarray, fps: float, top: int, seconds: float) -> list[tuple[int, int]]:
    length = max(int(round(seconds * fps)), 1)
    if length >= len(indices):
        return [(int(indices[0]), int(indices[-1]))]
    # Sliding-window mean, then greedily take the best non-overlapping windows.
    kernel = np.ones(length) / length
    smooth = np.convolve(hardware, kernel, mode="valid")
    chosen: list[tuple[int, int]] = []
    for start in np.argsort(-smooth):
        if len(chosen) >= top:
            break
        if any(abs(start - s) < length for s, _ in chosen):
            continue
        chosen.append((int(start), int(start + length - 1)))
    return sorted((int(indices[a]), int(indices[b])) for a, b in chosen)


def export(session: Path, clips: list[tuple[int, int]], out: Path, fps: float) -> list[dict]:
    """Write each window as a self-contained session the eval scripts can run on directly.

    Layout matches a Hand-repo capture, so ``retarget_quality.py <clip dir>`` works
    without conversion: frames/, fah_offline/, fah_l_offline/, landmarks.jsonl,
    pico_hands_processed.jsonl. The per-frame JPEGs are copied too, so the models can
    be re-run rather than only replayed.
    """
    frame_manifest = {json.loads(l)["frame_index"]: json.loads(l)
                      for l in (session / "frames/frames.jsonl").read_text().splitlines() if l.strip()}
    # pico4 records are keyed by capture timestamp rather than frame index.
    by_timestamp = {entry["timestamp_ns"]: index for index, entry in frame_manifest.items()}
    sources = {name: (session / path, session / path) for name, path in (
        ("fah_offline/predictions.jsonl", "fah_offline/predictions.jsonl"),
        ("fah_l_offline/predictions.jsonl", "fah_l_offline/predictions.jsonl"),
        ("landmarks.jsonl", "landmarks.jsonl"),
        ("pico_hands_processed.jsonl", "pico_hands_processed.jsonl"))}
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for n, (first, last) in enumerate(clips, 1):
        name = f"clip{n}_{first:04d}-{last:04d}"
        directory = out / name
        for sub in ("frames/left", "frames/right", "fah_offline", "fah_l_offline"):
            (directory / sub).mkdir(parents=True, exist_ok=True)
        # Per-frame images, under the same names the manifest already uses.
        for index in range(first, last + 1):
            entry = frame_manifest.get(index)
            if entry is None:
                continue
            for side in ("left", "right"):
                relative = entry.get(side)
                if not relative:
                    continue
                src = session / "frames" / relative
                dst = directory / "frames" / relative
                if src.is_file() and not dst.exists():
                    shutil.copy(src, dst)
        (directory / "frames/frames.jsonl").write_text("".join(
            json.dumps(frame_manifest[i]) + "\n" for i in range(first, last + 1) if i in frame_manifest))
        if (session / "frames/calibration.json").is_file():
            shutil.copy(session / "frames/calibration.json", directory / "frames/calibration.json")
        counts = {}
        for relative in sources:
            path = session / relative
            if not path.is_file():
                continue
            kept = []
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                index = record.get("frame_index")
                if index is None:
                    index = by_timestamp.get(record.get("capture_timestamp_ns"))
                if index is not None and first <= index <= last:
                    kept.append(line)
            (directory / relative).write_text("\n".join(kept) + ("\n" if kept else ""))
            counts[relative] = len(kept)
        # Playing copies for quick viewing and for tools that want a video.
        frames = max(last - first + 1, 1)
        left_dir, right_dir = session / "frames/left", session / "frames/right"
        if left_dir.is_dir():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.6f}",
                            "-start_number", str(first), "-i", str(left_dir / "%06d.jpg"),
                            "-frames:v", str(frames), "-c:v", "libx264", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(directory / "left.mp4")], check=False)
        if left_dir.is_dir() and right_dir.is_dir():
            subprocess.run(["ffmpeg", "-v", "error", "-y",
                            "-framerate", f"{fps:.6f}", "-start_number", str(first),
                            "-i", str(left_dir / "%06d.jpg"),
                            "-framerate", f"{fps:.6f}", "-start_number", str(first),
                            "-i", str(right_dir / "%06d.jpg"),
                            "-frames:v", str(frames), "-filter_complex", "hstack=inputs=2",
                            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(directory / "stereo.mp4")], check=False)
        meta = dict(clip=name, source_session=session.name, first_frame=first, last_frame=last,
                    frames=frames, fps=round(fps, 3), seconds=round(frames / fps, 2),
                    records=counts,
                    note="Self-contained capture: run the eval scripts on this directory directly.")
        (directory / "clip.json").write_text(json.dumps(meta, indent=2) + "\n")
        written.append(meta)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="capture dir with frames/, fah_offline/, landmarks.jsonl")
    p.add_argument("--top", type=int, default=2, help="how many windows to report")
    p.add_argument("--seconds", type=float, default=8.0, help="window length")
    p.add_argument("--export", type=Path, help="write the windows here as clips")
    p.add_argument("--list", action="store_true", help="only print the selected windows")
    a = p.parse_args(argv)

    sequence = a.session / "frames/sequence.json"
    if sequence.is_file():
        meta = json.loads(sequence.read_text())
        span = ((meta.get("last_capture_timestamp_ns") or 0) - (meta.get("first_capture_timestamp_ns") or 0)) / 1e9
    stamps = [json.loads(l)["left_timestamp_ns"]
              for l in (a.session / "frames/frames.jsonl").read_text().splitlines() if l.strip()]
    span = (max(stamps) - min(stamps)) / 1e9
    fps = (len(stamps) - 1) / span

    indices, signals = per_frame(a.session, fps)
    hardware = score(signals)
    clips = pick(indices, hardware, fps, a.top, a.seconds)
    print(f"{a.session.name}: {len(indices)} frames, {fps:.1f} fps, span {span:.1f} s", flush=True)
    for first, last in clips:
        window = slice(int(np.searchsorted(indices, first)), int(np.searchsorted(indices, last)) + 1)
        print(f"  {first:>4}-{last:<4} ({last - first + 1} frames, {(last - first + 1) / fps:.1f} s)"
              f"  speed p95 {np.nanpercentile(signals['speed'][window], 95):.0f} mm/s"
              f"  size {np.nanmin(signals['size'][window]):.0f} mm"
              f"  tracking {np.nanmean(signals['tracking'][window]) * 100:.0f}%"
              f"  difficulty {hardware[window].mean():.2f}", flush=True)
    if a.export and not a.list:
        written = export(a.session, clips, a.export, fps)
        (a.export / "clips.json").write_text(json.dumps(written, indent=2) + "\n")
        for entry in written:
            print(f"  wrote {entry['clip']}  {entry['records']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
