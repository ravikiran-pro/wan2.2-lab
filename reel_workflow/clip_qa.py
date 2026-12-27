"""Post-render clip QA checks (0-byte, streams, black/frozen frames, seam jump)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return {}
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        return {}
    data = json.loads(res.stdout or "{}")
    if not data.get("streams"):
        return {}
    st = data["streams"][0]
    fmt = data.get("format") or {}
    return {
        "codec": st.get("codec_name"),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "r_frame_rate": st.get("r_frame_rate") or "",
        "nb_frames": int(st.get("nb_frames") or 0),
        "duration_seconds": round(float(fmt.get("duration") or 0.0), 3),
    }


def _frame_stats(path: Path) -> dict[str, float]:
    """Measure average brightness, black ratio, and average frame-to-frame motion delta using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not path.is_file():
        return {}
    res = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            "scale=64:64,format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if res.returncode != 0 or not res.stdout:
        return {}
    frame_size = 64 * 64
    raw = res.stdout
    count = len(raw) // frame_size
    if count == 0:
        return {}
    means: list[float] = []
    deltas: list[float] = []
    prev: bytes | None = None
    for i in range(count):
        chunk = raw[i * frame_size : (i + 1) * frame_size]
        means.append(sum(chunk) / frame_size)
        if prev is not None:
            deltas.append(sum(abs(a - b) for a, b in zip(chunk, prev)) / frame_size)
        prev = chunk
    black_ratio = sum(1 for m in means if m < 8.0) / count
    avg_delta = (sum(deltas) / len(deltas)) if deltas else 0.0
    frozen_ratio = (sum(1 for d in deltas if d < 0.35) / len(deltas)) if deltas else 1.0
    return {
        "sampled_frames": float(count),
        "mean_luma": round(sum(means) / count, 2),
        "black_ratio": round(black_ratio, 3),
        "avg_motion_delta": round(avg_delta, 3),
        "frozen_pair_ratio": round(frozen_ratio, 3),
        "first_luma": round(means[0], 2),
        "last_luma": round(means[-1], 2),
    }


def inspect_clip(path: Path, expected_duration: float | None = None) -> dict[str, Any]:
    """Return structured QA verdict for a rendered MP4 clip."""
    issues: list[str] = []
    if not path.is_file():
        return {"path": str(path), "ok": False, "issues": ["Clip file does not exist."]}
    size_bytes = path.stat().st_size
    if size_bytes < 1024:
        return {"path": str(path), "ok": False, "bytes": size_bytes, "issues": ["Clip is empty/corrupt (<1 KB)."]}

    meta = _probe_video(path)
    if not meta:
        return {"path": str(path), "ok": False, "bytes": size_bytes, "issues": ["ffprobe found no valid video stream."]}

    stats = _frame_stats(path)
    if stats:
        if stats["black_ratio"] > 0.3:
            issues.append(f"High black-frame ratio ({stats['black_ratio']:.0%}).")
        if stats["avg_motion_delta"] < 0.45:
            issues.append(f"Clip appears nearly frozen (avg_motion_delta={stats['avg_motion_delta']}).")
        if stats["frozen_pair_ratio"] > 0.85:
            issues.append(f"Too many near-identical consecutive frames ({stats['frozen_pair_ratio']:.0%}).")

    if expected_duration and expected_duration > 0 and meta["duration_seconds"] > 0:
        if abs(meta["duration_seconds"] - expected_duration) > 1.0:
            issues.append(
                f"Duration mismatch: got {meta['duration_seconds']:.2f}s, expected ~{expected_duration:.2f}s."
            )

    return {
        "path": str(path),
        "bytes": size_bytes,
        "ok": not issues,
        "issues": issues,
        "meta": meta,
        "stats": stats,
    }


def seam_luma_delta(clip_a: Path, clip_b: Path) -> float | None:
    """Measure luminance jump between the end of clip_a and start of clip_b."""
    a = _frame_stats(clip_a)
    b = _frame_stats(clip_b)
    if not a or not b:
        return None
    return round(abs(a["last_luma"] - b["first_luma"]), 2)
