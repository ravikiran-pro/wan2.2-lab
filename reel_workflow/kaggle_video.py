from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from reel_workflow import audio_mix

logger = logging.getLogger("reel_workflow.kaggle_video")

ROOT = Path(__file__).resolve().parent.parent
NEGATIVE_PROMPT = (
    "blurry, distorted, low quality, watermark, text, logo, subtitles, "
    "static image, deformed, extra fingers"
)
MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
ACTIVE_STATUSES = {"preparing", "uploading", "pushing", "running", "downloading", "stitching"}
POLL_SECONDS = 20
MAX_WAIT_SECONDS = 60 * 60

_jobs_lock = threading.Lock()
_active_jobs: set[str] = set()


def _kaggle_bin() -> str | None:
    venv_bin = Path(sys.executable).parent / "kaggle"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which("kaggle")


def kaggle_username() -> str | None:
    env_user = (os.environ.get("KAGGLE_USERNAME") or "").strip()
    if env_user:
        return env_user
    cache = Path.home() / ".kaggle" / "access_token_cache.json"
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            username = str(data.get("username") or "").strip()
            if username:
                return username
        except (OSError, json.JSONDecodeError):
            pass
    return None


def kaggle_config() -> dict[str, Any]:
    username = kaggle_username()
    dataset = (os.environ.get("KAGGLE_VIDEO_DATASET") or "").strip()
    kernel = (os.environ.get("KAGGLE_VIDEO_KERNEL") or "").strip()
    if username:
        dataset = dataset or f"{username}/shorts-scene-pack"
        kernel = kernel or f"{username}/wan2-2-video-pipeline"
    return {
        "available": bool(_kaggle_bin() and username and kernel and dataset),
        "username": username or "",
        "dataset": dataset,
        "kernel": kernel,
        "kernel_url": f"https://www.kaggle.com/code/{kernel}" if kernel else "",
        "ffmpeg": bool(shutil.which("ffmpeg")),
    }


def _output_dir(slug: str) -> Path:
    return (ROOT / "output" / slug).resolve()


def _status_path(out_dir: Path) -> Path:
    return out_dir / "video_status.json"


def _write_status(out_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    payload = dict(payload)
    payload["updated_at"] = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    _status_path(out_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def read_video_status(slug: str) -> dict[str, Any]:
    cfg = kaggle_config()
    out_dir = _output_dir(slug)
    video_dir = out_dir / "video"
    stills_dir = out_dir / "stills"
    has_stills = stills_dir.is_dir() and any(stills_dir.glob("scene-*.png"))
    status_file = _status_path(out_dir)

    data: dict[str, Any] = {
        "status": "idle",
        "message": "Ready to generate video on Kaggle.",
        "mode": "i2v" if has_stills else "t2v",
        "has_stills": has_stills,
        "clips": [],
        "final_video": "",
        "error": "",
        "kernel": cfg["kernel"],
        "kernel_url": cfg["kernel_url"],
        "dataset": cfg["dataset"],
        "kaggle_available": cfg["available"],
        "active": False,
    }
    if status_file.is_file():
        try:
            saved = json.loads(status_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                data.update(saved)
        except (OSError, json.JSONDecodeError):
            pass

    if video_dir.is_dir():
        clips = sorted(p.name for p in video_dir.glob("scene_*.mp4") if p.is_file())
        if clips:
            data["clips"] = clips
        if (video_dir / "final.mp4").is_file():
            data["final_video"] = "final.mp4"

    with _jobs_lock:
        is_active = slug in _active_jobs
    data["active"] = is_active
    data["has_stills"] = has_stills
    data["kaggle_available"] = cfg["available"]
    if not is_active and data.get("status") in ACTIVE_STATUSES:
        data["status"] = "interrupted"
        data["message"] = "Previous video job was interrupted by a server restart."
    return data


def _frames_for_duration(duration_seconds: float, fps: int = 16, min_frames: int = 33, max_frames: int = 81) -> int:
    raw = round(max(1.0, float(duration_seconds)) * fps)
    clamped = min(max_frames, max(min_frames, raw))
    return ((clamped - 1) // 4) * 4 + 1


def build_kaggle_pack(out_dir: Path, mode: str = "i2v", dataset_ref: str = "") -> Path:
    package_path = out_dir / "package.json"
    scenes_path = out_dir / "scenes.json"
    if package_path.is_file():
        source = json.loads(package_path.read_text(encoding="utf-8"))
        raw_scenes = (source.get("scenes") or {}).get("scenes") or []
    elif scenes_path.is_file():
        source = json.loads(scenes_path.read_text(encoding="utf-8"))
        raw_scenes = source.get("scenes") or []
    else:
        raise FileNotFoundError("No scenes.json or package.json found for this workflow.")

    if not raw_scenes:
        raise ValueError("This workflow has no scenes to render.")

    pack_dir = out_dir / "kaggle_pack"
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    stills_dir = out_dir / "stills"
    scenes_out: list[dict[str, Any]] = []
    for index, scene in enumerate(raw_scenes, start=1):
        number = int(scene.get("number") or index)
        duration = float(scene.get("duration_seconds") or 4.0)
        prompt = str(scene.get("video_prompt") or scene.get("image_prompt") or scene.get("visual") or "").strip()
        if not prompt:
            continue
        still_name = f"scene-{number:02d}.png"
        still_file = stills_dir / still_name
        use_i2v = mode == "i2v" and still_file.is_file()
        row: dict[str, Any] = {
            "id": f"scene_{number:02d}",
            "mode": "i2v" if use_i2v else "t2v",
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "width": 480,
            "height": 832,
            "num_frames": _frames_for_duration(duration),
            "num_inference_steps": 20,
            "guidance_scale": 5.0,
            "fps": 16,
            "seed": 40 + number,
            "duration_seconds": duration,
        }
        if use_i2v:
            shutil.copy2(still_file, pack_dir / still_name)
            row["image"] = still_name
        scenes_out.append(row)

    if not scenes_out:
        raise ValueError("No renderable video prompts were found.")

    payload = {
        "model": MODEL_ID,
        "profile": {
            "name": "t4",
            "width": 480,
            "height": 832,
            "fps": 16,
            "num_inference_steps": 20,
            "guidance_scale": 5.0,
            "max_frames": 81,
            "note": "Kaggle T4 portrait profile for Wan2.2-TI2V-5B.",
        },
        "scenes": scenes_out,
    }
    (pack_dir / "scenes.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    meta = {
        "title": "Shorts scene pack",
        "id": dataset_ref or "shorts-scene-pack",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (pack_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return pack_dir


def _run_cmd(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _stitch_clips(video_dir: Path, clips: list[Path]) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not clips:
        return None
    final_path = video_dir / "final.mp4"
    list_file = video_dir / "concat.txt"
    lines = [f"file '{clip.name}'" for clip in clips]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        ffmpeg,
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(final_path),
    ]
    result = _run_cmd(cmd, timeout=300)
    if result.returncode != 0 or not final_path.is_file():
        logger.warning("ffmpeg stitch failed: %s", result.stderr[-500:])
        return None
    return final_path


def _parse_kernel_status(output: str) -> str:
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", output)
    return match.group(1) if match else output.strip()


def _video_worker(slug: str, mode: str) -> None:
    out_dir = _output_dir(slug)
    cfg = kaggle_config()
    kaggle = _kaggle_bin()
    dataset_ref = cfg["dataset"]
    kernel_ref = cfg["kernel"]
    started_at = time.time()
    base = {
        "mode": mode,
        "kernel": kernel_ref,
        "kernel_url": cfg["kernel_url"],
        "dataset": dataset_ref,
        "started_at": started_at,
        "error": "",
    }
    try:
        if not kaggle or not dataset_ref or not kernel_ref:
            raise RuntimeError("Kaggle CLI or username is not configured.")

        _write_status(out_dir, {**base, "status": "preparing", "message": "Building Kaggle scene pack…"})
        pack_dir = build_kaggle_pack(out_dir, mode=mode, dataset_ref=dataset_ref)

        _write_status(out_dir, {**base, "status": "uploading", "message": f"Uploading scene pack to {dataset_ref}…"})
        upload = _run_cmd(
            [kaggle, "datasets", "version", "-p", str(pack_dir), "-m", f"wan2.2-lab {slug}", "--dir-mode", "zip"],
            timeout=300,
        )
        if upload.returncode != 0:
            create = _run_cmd(
                [kaggle, "datasets", "create", "-p", str(pack_dir), "--dir-mode", "zip"],
                timeout=300,
            )
            if create.returncode != 0:
                detail = (upload.stderr or upload.stdout or create.stderr or create.stdout).strip()
                raise RuntimeError(f"Dataset upload failed: {detail[:300]}")

        time.sleep(8)

        _write_status(out_dir, {**base, "status": "pushing", "message": f"Pushing GPU job to {kernel_ref}…"})
        kernel_dir = out_dir / "kaggle_kernel"
        if kernel_dir.exists():
            shutil.rmtree(kernel_dir)
        kernel_dir.mkdir(parents=True, exist_ok=True)
        pull = _run_cmd([kaggle, "kernels", "pull", kernel_ref, "-p", str(kernel_dir), "-m"], timeout=120)
        if pull.returncode != 0:
            detail = (pull.stderr or pull.stdout).strip()
            raise RuntimeError(f"Failed to pull Kaggle kernel {kernel_ref}: {detail[:300]}")

        meta_path = kernel_dir / "kernel-metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sources = list(meta.get("dataset_sources") or [])
            if dataset_ref not in sources:
                sources.append(dataset_ref)
            meta["dataset_sources"] = sources
            meta["enable_gpu"] = True
            meta["enable_internet"] = True
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        push = _run_cmd([kaggle, "kernels", "push", "-p", str(kernel_dir)], timeout=180)
        if push.returncode != 0:
            detail = (push.stderr or push.stdout).strip()
            raise RuntimeError(f"Failed to start Kaggle kernel: {detail[:300]}")

        deadline = time.time() + MAX_WAIT_SECONDS
        last_state = "QUEUED"
        while time.time() < deadline:
            status_cmd = _run_cmd([kaggle, "kernels", "status", kernel_ref], timeout=60)
            raw = (status_cmd.stdout or status_cmd.stderr).strip()
            parsed = _parse_kernel_status(raw)
            if parsed:
                last_state = parsed
            elapsed = int(time.time() - started_at)
            _write_status(
                out_dir,
                {
                    **base,
                    "status": "running",
                    "kaggle_state": last_state,
                    "message": f"Kaggle GPU status: {last_state} ({elapsed // 60}m {elapsed % 60}s)",
                },
            )
            if last_state == "COMPLETE":
                break
            if last_state in {"ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"}:
                raise RuntimeError(f"Kaggle kernel ended with status: {last_state}")
            time.sleep(POLL_SECONDS)
        else:
            raise RuntimeError("Timed out waiting for Kaggle kernel to finish.")

        _write_status(out_dir, {**base, "status": "downloading", "message": "Downloading rendered MP4 clips…"})
        video_dir = out_dir / "video"
        if video_dir.exists():
            shutil.rmtree(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        dl = _run_cmd([kaggle, "kernels", "output", kernel_ref, "-p", str(video_dir)], timeout=600)
        if dl.returncode != 0:
            detail = (dl.stderr or dl.stdout).strip()
            raise RuntimeError(f"Failed to download Kaggle output: {detail[:300]}")

        clips = sorted(p for p in video_dir.glob("scene_*.mp4") if p.is_file())
        if not clips:
            raise RuntimeError("Kaggle finished, but no scene_*.mp4 clips were found in output.")

        _write_status(
            out_dir,
            {
                **base,
                "status": "stitching",
                "clips": [c.name for c in clips],
                "message": f"Assembling {len(clips)} clips with audio & captions…",
            },
        )
        assembled = audio_mix.assemble_final_video(out_dir, clips, width=480, height=832)
        final_name = assembled.get("final_video", "")
        _write_status(
            out_dir,
            {
                **base,
                "status": "complete",
                "clips": [c.name for c in clips],
                "final_video": final_name,
                "final_clean": assembled.get("final_clean", ""),
                "finished_at": time.time(),
                "message": (
                    f"Video ready ({len(clips)} clips assembled into final.mp4)."
                    if final_name
                    else f"Downloaded {len(clips)} clips (ffmpeg stitch skipped)."
                ),
            },
        )
    except Exception as exc:
        logger.exception("Kaggle video generation failed for %s", slug)
        _write_status(
            out_dir,
            {
                **base,
                "status": "error",
                "error": str(exc),
                "message": "Video generation failed.",
                "finished_at": time.time(),
            },
        )
    finally:
        with _jobs_lock:
            _active_jobs.discard(slug)


def start_kaggle_video(slug: str, mode: str = "i2v") -> tuple[int, dict[str, Any]]:
    cfg = kaggle_config()
    if not cfg["available"]:
        return 400, {"error": "Kaggle CLI or account username is not configured."}
    out_dir = _output_dir(slug)
    if not (out_dir / "package.json").is_file() and not (out_dir / "scenes.json").is_file():
        return 404, {"error": "Finish the workflow package before generating video."}
    clean_mode = "t2v" if mode == "t2v" else "i2v"
    with _jobs_lock:
        if _active_jobs:
            return 429, {"error": "Another Kaggle video job is already running. Wait for it to finish."}
        _active_jobs.add(slug)
    payload = _write_status(
        out_dir,
        {
            "status": "preparing",
            "mode": clean_mode,
            "kernel": cfg["kernel"],
            "kernel_url": cfg["kernel_url"],
            "dataset": cfg["dataset"],
            "started_at": time.time(),
            "error": "",
            "clips": [],
            "final_video": "",
            "message": "Starting Kaggle video generation…",
        },
    )
    threading.Thread(target=_video_worker, args=(slug, clean_mode), daemon=True).start()
    payload["active"] = True
    payload["kaggle_available"] = True
    payload["has_stills"] = (out_dir / "stills").is_dir() and any((out_dir / "stills").glob("scene-*.png"))
    return 200, payload
