from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from reel_workflow import audio_mix, kaggle_video

logger = logging.getLogger("reel_workflow.modal_video")

PROFILES: dict[str, dict[str, Any]] = {
    "h100_a14b_fast": {
        "label": "Modal H100 · Wan2.2-A14B (balanced 8-step LightX2V · ~$0.16–$0.28/5s · recommended)",
        "fn_name": "render_h100_a14b",
        "width": 704,
        "height": 1280,
        "fps": 16,
        "num_inference_steps": 8,
        "guidance_scale": 1.0,
        "guidance_scale_2": 1.0,
        "flow_shift": 12.0,
        "boundary_ratio": 0.875,
        "i2v_guidance_scale": 1.0,
        "i2v_guidance_scale_2": 1.0,
        "i2v_flow_shift": 5.0,
        "i2v_boundary_ratio": 0.900,
        "lora_tier": "balanced_8step",
        "max_frames": 81,
    },
    "h100_a14b_20step": {
        "label": "Modal H100 · Wan2.2-A14B (20-step no-LoRA · max natural motion)",
        "fn_name": "render_h100_a14b",
        "width": 704,
        "height": 1280,
        "fps": 16,
        "num_inference_steps": 20,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
        "flow_shift": 12.0,
        "boundary_ratio": 0.875,
        "i2v_guidance_scale": 3.5,
        "i2v_guidance_scale_2": 3.5,
        "i2v_flow_shift": 5.0,
        "i2v_boundary_ratio": 0.900,
        "lora_tier": "none",
        "max_frames": 81,
    },
    "a100_a14b": {
        "label": "Modal A100-80GB · Wan2.2-A14B (official 40-step gold · hero shots)",
        "fn_name": "render_a100_a14b",
        "width": 704,
        "height": 1280,
        "fps": 16,
        "num_inference_steps": 40,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
        "flow_shift": 12.0,
        "boundary_ratio": 0.875,
        "i2v_guidance_scale": 3.5,
        "i2v_guidance_scale_2": 3.5,
        "i2v_flow_shift": 5.0,
        "i2v_boundary_ratio": 0.900,
        "lora_tier": "none",
        "max_frames": 81,
    },
    "l4_5b": {
        "label": "Modal L4/A10 · Wan2.2-5B (legacy draft only)",
        "fn_name": "render_l4_5b",
        "width": 704,
        "height": 1280,
        "fps": 24,
        "num_inference_steps": 30,
        "guidance_scale": 5.0,
        "max_frames": 81,
    },
}

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (704, 1280),
    "16:9": (1280, 720),
}

DEFAULT_PROFILE = "h100_a14b_fast"


def modal_config() -> dict[str, Any]:
    app_name = (os.environ.get("MODAL_VIDEO_APP") or "shorts-wan-video").strip()
    image_app_name = (os.environ.get("MODAL_IMAGE_APP") or "shorts-image-gen").strip()
    has_sdk = False
    try:
        import modal  # noqa: F401

        has_sdk = True
    except ImportError:
        has_sdk = False
    has_env_auth = bool(
        (os.environ.get("MODAL_TOKEN_ID") or "").strip()
        and (os.environ.get("MODAL_TOKEN_SECRET") or "").strip()
    )
    has_toml = (Path.home() / ".modal.toml").is_file()
    return {
        "available": has_sdk and (has_env_auth or has_toml),
        "sdk_installed": has_sdk,
        "authenticated": has_env_auth or has_toml,
        "app_name": app_name,
        "image_app_name": image_app_name,
        "profiles": {key: val["label"] for key, val in PROFILES.items()},
    }


def _extract_last_frame_b64(video_path: Path) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return ""
    tmp = video_path.with_suffix(".last.jpg")
    res = subprocess.run(
        [ffmpeg, "-y", "-sseof", "-0.15", "-i", str(video_path), "-frames:v", "1", "-q:v", "2", str(tmp)],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0 or not tmp.is_file():
        return ""
    raw = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    return base64.b64encode(raw).decode("ascii")


def _load_raw_last_frame_b64(video_dir: Path, prev_number: int) -> str:
    """Prefer lossless pre-encode PNG saved directly from frames[-1]."""
    raw_png = video_dir / f"scene_{prev_number:02d}_last.png"
    if raw_png.is_file() and raw_png.stat().st_size > 100:
        return base64.b64encode(raw_png.read_bytes()).decode("ascii")
    return _extract_last_frame_b64(video_dir / f"scene_{prev_number:02d}.mp4")


def build_modal_scenes(
    out_dir: Path,
    mode: str = "i2v",
    profile: str = DEFAULT_PROFILE,
    chain: bool = False,
    only_scene: int | None = None,
    seed_offset: int = 0,
    aspect_ratio: str = "9:16",
) -> list[dict[str, Any]]:
    spec = dict(PROFILES.get(profile) or PROFILES[DEFAULT_PROFILE])
    if aspect_ratio in ASPECT_DIMENSIONS:
        spec["width"], spec["height"] = ASPECT_DIMENSIONS[aspect_ratio]
    package_path = out_dir / "package.json"
    scenes_path = out_dir / "scenes.json"
    if package_path.is_file():
        source = json.loads(package_path.read_text(encoding="utf-8"))
        raw_scenes = (source.get("scenes") or {}).get("scenes") or []
        bible_neg = str((source.get("creative_bible") or {}).get("negative_prompt") or "")
    elif scenes_path.is_file():
        source = json.loads(scenes_path.read_text(encoding="utf-8"))
        raw_scenes = source.get("scenes") or []
        bible_neg = ""
    else:
        raise FileNotFoundError("No scenes.json or package.json found for this workflow.")

    stills_dir = out_dir / "stills"
    video_dir = out_dir / "video"
    scenes_out: list[dict[str, Any]] = []
    for index, scene in enumerate(raw_scenes, start=1):
        number = int(scene.get("number") or index)
        if only_scene is not None and number != only_scene:
            continue
        # Prefer actual measured audio duration when VO has already been generated.
        audio_dur = float(scene.get("audio_duration_seconds") or 0.0)
        duration = audio_dur + 0.4 if audio_dur > 0 else float(scene.get("duration_seconds") or 4.0)
        if scene.get("planned_duration_seconds"):
            # Round up to a supported 4k+1 frame count so the edit can trim cleanly.
            duration = float(scene["planned_duration_seconds"]) + 3 / spec["fps"]
        prompt = str(scene.get("video_prompt") or scene.get("image_prompt") or scene.get("visual") or "").strip()
        if not prompt:
            continue
        neg_prompt = str(scene.get("negative_prompt") or bible_neg or kaggle_video.NEGATIVE_PROMPT).strip()
        still_file = stills_dir / f"scene-{number:02d}.png"
        end_still_file = stills_dir / f"scene-{number:02d}_end.png"
        scene_mode = str(scene.get("mode") or mode or "t2v").lower()
        use_i2v = scene_mode in {"i2v", "flf2v"} and still_file.is_file()
        use_flf = scene_mode == "flf2v" and use_i2v and end_still_file.is_file()
        effective_mode = "flf2v" if use_flf else ("i2v" if use_i2v else "t2v")
        is_i2v_family = effective_mode in {"i2v", "flf2v"} or bool(chain and (scene.get("continuity_from_prev") or index > 1))

        cfg = spec.get("i2v_guidance_scale", spec["guidance_scale"]) if is_i2v_family else spec["guidance_scale"]
        row: dict[str, Any] = {
            "id": f"scene_{number:02d}",
            "mode": effective_mode,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "width": spec["width"],
            "height": spec["height"],
            "num_frames": kaggle_video._frames_for_duration(
                duration,
                fps=spec["fps"],
                min_frames=33,
                max_frames=spec["max_frames"],
            ),
            "num_inference_steps": spec["num_inference_steps"],
            "guidance_scale": cfg,
            "fps": spec["fps"],
            "seed": 40 + number + seed_offset,
            "continuity_from_prev": bool((chain and (scene.get("continuity_from_prev") or index > 1)) or (scene.get("continuity_from_prev") and index > 1 and not still_file.is_file())),
        }
        if "guidance_scale_2" in spec:
            row["guidance_scale_2"] = spec.get("i2v_guidance_scale_2", spec["guidance_scale_2"]) if is_i2v_family else spec["guidance_scale_2"]
        if "flow_shift" in spec:
            row["flow_shift"] = spec.get("i2v_flow_shift", spec["flow_shift"]) if is_i2v_family else spec["flow_shift"]
        if "boundary_ratio" in spec:
            row["boundary_ratio"] = spec.get("i2v_boundary_ratio", spec["boundary_ratio"]) if is_i2v_family else spec["boundary_ratio"]
        if "lora_tier" in spec:
            row["lora_tier"] = spec["lora_tier"]

        if only_scene is not None and row["continuity_from_prev"] and number > 1:
            chained_b64 = _load_raw_last_frame_b64(video_dir, number - 1)
            if chained_b64:
                row["image_b64"] = chained_b64
                row["mode"] = "i2v"
                row["continuity_from_prev"] = False
                row["drop_first_frame"] = True
        elif use_i2v:
            row["image_b64"] = base64.b64encode(still_file.read_bytes()).decode("ascii")
            if use_flf:
                row["end_image_b64"] = base64.b64encode(end_still_file.read_bytes()).decode("ascii")
        scenes_out.append(row)

    if not scenes_out:
        raise ValueError("No matching renderable video prompts were found.")
    return scenes_out


def _stitch_and_finish(
    out_dir: Path,
    video_dir: Path,
    spec: dict[str, Any],
    *,
    clips: list[Path] | None = None,
    target_fps: int | None = None,
    ambience_kind: str = "auto",
) -> dict[str, str]:
    use_clips = clips if clips is not None else sorted(
        p for p in video_dir.glob("scene_*.mp4")
        if p.is_file() and "_cm" not in p.stem and "_vsr" not in p.stem and "_24fps" not in p.stem
    )
    if not use_clips:
        return {}
    out_w, out_h = spec["width"], spec["height"]
    probed = audio_mix._ffprobe_size(use_clips[0])
    if probed:
        out_w, out_h = probed
    pkg, raw_scenes = audio_mix._load_package_and_scenes(out_dir)
    drop_flags = [bool(sc.get("continuity_from_prev")) for sc in raw_scenes[: len(use_clips)]]
    return audio_mix.assemble_final_video(
        out_dir,
        use_clips,
        width=out_w,
        height=out_h,
        target_fps=target_fps,
        drop_first_frame_flags=drop_flags,
        ambience_kind=ambience_kind,
    )


def _post_finish_clips(
    out_dir: Path,
    video_dir: Path,
    raw_clips: list[Path],
    *,
    upscale: bool,
    rife: bool,
    colormatch: bool,
    base_status: dict[str, Any],
) -> list[Path]:
    """Run conditional ColorMatch, optional FlashVSR v1.1 2x upscale, and Practical-RIFE 24fps."""
    if not (upscale or rife or colormatch):
        return raw_clips
    import modal
    from reel_workflow.clip_qa import seam_luma_delta

    cm_fn = modal.Function.from_name("shorts-post-finish", "color_match_clip") if colormatch else None
    vsr_fn = modal.Function.from_name("shorts-post-finish", "upscale_flashvsr") if upscale else None
    rife_fn = modal.Function.from_name("shorts-post-finish", "interpolate_rife") if rife else None

    finished: list[Path] = []
    prev_raw: Path | None = None
    prev_last_png: Path | None = None
    total = len(raw_clips)
    for idx, raw_mp4 in enumerate(raw_clips, start=1):
        cid = raw_mp4.stem
        work_mp4 = raw_mp4
        if cm_fn is not None and prev_raw is not None and prev_last_png is not None and prev_last_png.is_file():
            delta = seam_luma_delta(prev_raw, raw_mp4)
            if delta is not None and delta > 4.0:
                kaggle_video._write_status(
                    out_dir,
                    {**base_status, "status": "post_finish", "message": f"Color-matching cut {cid} ({idx}/{total}, Δ={delta:.1f})…"},
                )
                cm_res = cm_fn.remote(
                    base64.b64encode(work_mp4.read_bytes()).decode("ascii"),
                    base64.b64encode(prev_last_png.read_bytes()).decode("ascii"),
                    strength=0.45,
                )
                cm_out = video_dir / f"{cid}_cm.mp4"
                cm_out.write_bytes(base64.b64decode(cm_res["mp4_b64"]))
                work_mp4 = cm_out
        if vsr_fn is not None:
            kaggle_video._write_status(
                out_dir,
                {**base_status, "status": "post_finish", "message": f"Upscaling {cid} ({idx}/{total}) via FlashVSR v1.1 (2×)…"},
            )
            vsr_res = vsr_fn.remote(base64.b64encode(work_mp4.read_bytes()).decode("ascii"), scale=2)
            vsr_out = video_dir / f"{cid}_vsr.mp4"
            vsr_out.write_bytes(base64.b64decode(vsr_res["mp4_b64"]))
            work_mp4 = vsr_out
        if rife_fn is not None:
            kaggle_video._write_status(
                out_dir,
                {**base_status, "status": "post_finish", "message": f"Interpolating {cid} ({idx}/{total}) to 24fps via Practical-RIFE…"},
            )
            rife_res = rife_fn.remote(base64.b64encode(work_mp4.read_bytes()).decode("ascii"), target_fps=24)
            out_24 = video_dir / f"{cid}_24fps.mp4"
            out_24.write_bytes(base64.b64decode(rife_res["mp4_b64"]))
            work_mp4 = out_24
        finished.append(work_mp4)
        prev_raw = raw_mp4
        prev_last_png = video_dir / f"{cid}_last.png"
    return finished


def _modal_worker(
    slug: str,
    mode: str,
    profile: str,
    chain: bool = False,
    only_scene: int | None = None,
    aspect_ratio: str = "9:16",
    upscale: bool = True,
    rife: bool = True,
    colormatch: bool = True,
    ambience: str = "auto",
) -> None:
    out_dir = kaggle_video._output_dir(slug)
    cfg = modal_config()
    spec = dict(PROFILES[profile])
    if aspect_ratio in ASPECT_DIMENSIONS:
        spec["width"], spec["height"] = ASPECT_DIMENSIONS[aspect_ratio]
    started_at = time.time()
    base = {
        "provider": "modal",
        "profile": profile,
        "mode": mode,
        "chain": chain,
        "aspect_ratio": aspect_ratio,
        "upscale": upscale,
        "rife": rife,
        "colormatch": colormatch,
        "ambience": ambience,
        "kernel": f"{cfg['app_name']}.{spec['fn_name']}",
        "kernel_url": "https://modal.com/apps",
        "dataset": "",
        "started_at": started_at,
        "error": "",
    }
    try:
        import modal

        seed_offset = int(time.time()) % 10000 if only_scene is not None else 0
        label = f"scene {only_scene}" if only_scene is not None else "all scenes"
        kaggle_video._write_status(
            out_dir,
            {**base, "status": "preparing", "message": f"Preparing {label} ({aspect_ratio}) for {spec['label']}…"},
        )
        scenes = build_modal_scenes(
            out_dir,
            mode=mode,
            profile=profile,
            chain=chain,
            only_scene=only_scene,
            seed_offset=seed_offset,
            aspect_ratio=aspect_ratio,
        )

        remote_fn = modal.Function.from_name(cfg["app_name"], spec["fn_name"])
        video_dir = out_dir / "video"
        if only_scene is None and video_dir.exists():
            shutil.rmtree(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        metrics_rows = []

        # Batch in groups of 6 keeping continuity_from_prev pairs together so partial progress is saved.
        chunks: list[list[dict[str, Any]]] = []
        for row in scenes:
            if chunks and (len(chunks[-1]) < 6 or row.get("continuity_from_prev")):
                chunks[-1].append(row)
            else:
                chunks.append([row])

        for c_num, chunk in enumerate(chunks, start=1):
            kaggle_video._write_status(
                out_dir,
                {
                    **base,
                    "status": "running",
                    "message": f"Rendering batch {c_num}/{len(chunks)} ({len(chunk)} scene(s), {aspect_ratio}) on {spec['label']}…",
                },
            )
            rendered = remote_fn.remote(chunk)
            if not rendered:
                raise RuntimeError("Modal returned no video clips.")
            for item in rendered:
                clip_id = str(item.get("id") or "")
                mp4_b64 = str(item.get("mp4_b64") or "")
                if not clip_id or not mp4_b64:
                    continue
                (video_dir / f"{clip_id}.mp4").write_bytes(base64.b64decode(mp4_b64))
                last_png_b64 = str(item.get("last_frame_png_b64") or "")
                if last_png_b64:
                    (video_dir / f"{clip_id}_last.png").write_bytes(base64.b64decode(last_png_b64))
                if item.get("metrics"):
                    metrics_rows.append({"id": clip_id, **item["metrics"]})
        if metrics_rows:
            (video_dir / "render_metrics.json").write_text(json.dumps(metrics_rows, indent=2) + "\n", encoding="utf-8")

        raw_clips = sorted(
            p for p in video_dir.glob("scene_*.mp4")
            if p.is_file() and "_cm" not in p.stem and "_vsr" not in p.stem and "_24fps" not in p.stem
        )
        if not raw_clips:
            raise RuntimeError("Modal returned empty clip payloads.")

        final_clips = _post_finish_clips(
            out_dir,
            video_dir,
            raw_clips,
            upscale=upscale,
            rife=rife,
            colormatch=colormatch,
            base_status=base,
        )

        kaggle_video._write_status(
            out_dir,
            {
                **base,
                "status": "stitching",
                "clips": [c.name for c in raw_clips],
                "message": f"Assembling {len(final_clips)} clip(s) with stereo audio & verbatim captions…",
            },
        )
        assembled = _stitch_and_finish(
            out_dir,
            video_dir,
            spec,
            clips=final_clips,
            target_fps=(24 if rife else spec.get("fps")),
            ambience_kind=ambience,
        )
        kaggle_video._write_status(
            out_dir,
            {
                **base,
                "status": "complete",
                "clips": [c.name for c in raw_clips],
                "final_video": assembled.get("final_video", ""),
                "final_clean": assembled.get("final_clean", ""),
                "finished_at": time.time(),
                "message": (
                    f"Video ready via Modal ({len(final_clips)} clips, {aspect_ratio}"
                    + (", FlashVSR 2×" if upscale else "")
                    + (", 24fps RIFE" if rife else "")
                    + ")."
                    if assembled.get("final_video")
                    else f"Saved {len(raw_clips)} clips from Modal (ffmpeg stitch skipped)."
                ),
            },
        )
    except Exception as exc:
        logger.exception("Modal video generation failed for %s", slug)
        kaggle_video._write_status(
            out_dir,
            {
                **base,
                "status": "error",
                "error": str(exc),
                "message": "Modal video generation failed.",
                "finished_at": time.time(),
            },
        )
    finally:
        with kaggle_video._jobs_lock:
            kaggle_video._active_jobs.discard(slug)


def start_modal_video(
    slug: str,
    mode: str = "t2v",
    profile: str = DEFAULT_PROFILE,
    chain: bool = False,
    only_scene: int | None = None,
    aspect_ratio: str = "9:16",
    upscale: bool = True,
    rife: bool = True,
    colormatch: bool = True,
    ambience: str = "auto",
) -> tuple[int, dict[str, Any]]:
    cfg = modal_config()
    if not cfg["available"]:
        return 400, {
            "error": "Modal is not authenticated yet. Run `.venv/bin/modal setup` and `.venv/bin/modal deploy modal_app/wan_video.py`."
        }
    out_dir = kaggle_video._output_dir(slug)
    if not (out_dir / "package.json").is_file() and not (out_dir / "scenes.json").is_file():
        return 404, {"error": "Finish the workflow package before generating video."}
    clean_mode = mode if mode in {"t2v", "i2v", "flf2v"} else "t2v"
    clean_profile = profile if profile in PROFILES else DEFAULT_PROFILE
    clean_aspect = aspect_ratio if aspect_ratio in ASPECT_DIMENSIONS else "9:16"
    with kaggle_video._jobs_lock:
        if kaggle_video._active_jobs:
            return 429, {"error": "Another video job is already running. Wait for it to finish."}
        kaggle_video._active_jobs.add(slug)
    spec = PROFILES[clean_profile]
    payload = kaggle_video._write_status(
        out_dir,
        {
            "provider": "modal",
            "profile": clean_profile,
            "chain": chain,
            "aspect_ratio": clean_aspect,
            "upscale": upscale,
            "rife": rife,
            "colormatch": colormatch,
            "ambience": ambience,
            "status": "preparing",
            "mode": clean_mode,
            "kernel": f"{cfg['app_name']}.{spec['fn_name']}",
            "kernel_url": "https://modal.com/apps",
            "dataset": "",
            "started_at": time.time(),
            "error": "",
            "clips": [],
            "final_video": "",
            "message": f"Starting {spec['label']} ({clean_aspect})…",
        },
    )
    threading.Thread(
        target=_modal_worker,
        args=(slug, clean_mode, clean_profile, chain, only_scene, clean_aspect, upscale, rife, colormatch, ambience),
        daemon=True,
    ).start()
    payload["active"] = True
    payload["kaggle_available"] = kaggle_video.kaggle_config()["available"]
    payload["modal_available"] = True
    payload["has_stills"] = (out_dir / "stills").is_dir() and any((out_dir / "stills").glob("scene-*.png"))
    return 200, payload


def _build_scene_anchor_b64(stills_dir: Path, entity_ids: list[str], person_ids: set[str]) -> str:
    """Pick a clean single-character portrait or vertical 2-character stack from stills/anchors/."""
    anchors_dir = stills_dir / "anchors"
    if not anchors_dir.is_dir():
        return ""
    matched: list[Path] = []
    for eid in entity_ids:
        if person_ids and eid not in person_ids:
            continue
        for ext in (".jpg", ".jpeg", ".png"):
            cand = anchors_dir / f"{eid}{ext}"
            if cand.is_file() and cand not in matched:
                matched.append(cand)
                break
    if not matched:
        return ""
    if len(matched) == 1:
        return base64.b64encode(matched[0].read_bytes()).decode("ascii")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return base64.b64encode(matched[0].read_bytes()).decode("ascii")
    use = matched[:3]
    inputs: list[str] = []
    filters: list[str] = []
    panel_h = 1280 // len(use)
    for i, path in enumerate(use):
        inputs.extend(["-i", str(path)])
        filters.append(f"[{i}:v]scale=720:{panel_h}:force_original_aspect_ratio=increase,crop=720:{panel_h}[v{i}]")
    stack_in = "".join(f"[v{i}]" for i in range(len(use)))
    fc = ";".join(filters) + f";{stack_in}vstack=inputs={len(use)}[out]"
    tmp = anchors_dir / f"_stack_{'_'.join(p.stem for p in use)}.jpg"
    res = subprocess.run(
        [ffmpeg, "-y", *inputs, "-filter_complex", fc, "-map", "[out]", "-q:v", "2", str(tmp)],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0 or not tmp.is_file():
        return base64.b64encode(matched[0].read_bytes()).decode("ascii")
    raw = tmp.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def generate_modal_keyframes(
    slug: str,
    only_scene: int | None = None,
    aspect_ratio: str = "9:16",
    i2v_only: bool = False,
) -> tuple[int, dict[str, Any]]:
    cfg = modal_config()
    if not cfg["available"]:
        return 400, {"error": "Modal is not authenticated yet."}
    out_dir = kaggle_video._output_dir(slug)
    pkg_path = out_dir / "package.json"
    if not pkg_path.is_file():
        return 404, {"error": "Finish the workflow package before generating keyframes."}
    try:
        import modal

        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        bible = pkg.get("creative_bible") or {}
        raw_scenes = (pkg.get("scenes") or {}).get("scenes") or []
        if not raw_scenes:
            return 400, {"error": "No scenes found."}

        kf_w, kf_h = ASPECT_DIMENSIONS.get(aspect_ratio, (704, 1280))
        frame_label = "Widescreen 16:9" if aspect_ratio == "16:9" else "Vertical 9:16"
        entities = bible.get("entities") or []
        person_ids = {str(e.get("id") or "") for e in entities if e.get("kind") == "person"}
        master_prompt = ""
        if entities:
            lead = entities[0]
            master_prompt = (
                f"{frame_label} cinematic reference portrait. {lead.get('locked_visual_tokens', '')}. "
                f"{bible.get('visual_style', '')}. {bible.get('color_palette', '')}. Neutral calm expression, clear lighting."
            )
        if pkg.get("planner") == "modal_fiction" and entities:
            cast = [f"{e.get('name')}: {e.get('locked_visual_tokens')}" for e in entities if e.get("kind") == "person"]
            if cast:
                master_prompt = ("Ensemble casting reference, each person shown once in a separate panel, "
                                 "faces and costume details clearly visible, plain background, no labels. "
                                 + ". ".join(cast) + ". " + bible.get("visual_style", ""))
        stills_dir = out_dir / "stills"
        stills_dir.mkdir(parents=True, exist_ok=True)
        master_path = stills_dir / "master_anchor.jpg"
        master_b64 = base64.b64encode(master_path.read_bytes()).decode("ascii") if master_path.is_file() else ""

        payload_scenes = []
        for idx, scene in enumerate(raw_scenes, start=1):
            num = int(scene.get("number") or idx)
            if only_scene is not None and num != only_scene:
                continue
            sc_mode = str(scene.get("mode") or "t2v").lower()
            if only_scene is None and i2v_only and sc_mode not in {"i2v", "flf2v"}:
                continue
            if only_scene is None and i2v_only and scene.get("continuity_from_prev"):
                continue
            scene_anchor = _build_scene_anchor_b64(stills_dir, list(scene.get("entity_ids") or []), person_ids)
            row: dict[str, Any] = {
                "id": f"scene-{num:02d}",
                "image_prompt": scene.get("image_prompt") or scene.get("visual") or "",
                "negative_prompt": scene.get("negative_prompt") or bible.get("negative_prompt") or "",
                "seed": (int(time.time()) % 10000 if only_scene is not None else 100) + num,
            }
            if scene_anchor:
                row["anchor_image_b64"] = scene_anchor
            payload_scenes.append(row)
        if not payload_scenes:
            if i2v_only and only_scene is None:
                return 200, {"ok": True, "updated": [], "has_master": master_path.is_file(), "errors": []}
            return 404, {"error": f"Scene {only_scene} not found."}

        remote_fn = modal.Function.from_name(cfg["image_app_name"], "generate_keyframes")
        if master_b64 or all(row.get("anchor_image_b64") for row in payload_scenes):
            batches = [payload_scenes[i : i + 6] for i in range(0, len(payload_scenes), 6)]
        else:
            batches = [payload_scenes]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        updated_ids: dict[str, str] = {}
        file_lock = threading.Lock()

        def _save_batch(result: dict[str, Any]) -> None:
            new_master = str(result.get("master_image_b64") or "")
            with file_lock:
                if new_master and not master_path.is_file():
                    master_path.write_bytes(base64.b64decode(new_master))
                for item in result.get("scenes") or []:
                    sid = str(item.get("id") or "")
                    raw = str(item.get("image_b64") or "")
                    if not sid or not raw:
                        continue
                    dest = stills_dir / f"{sid}.png"
                    dest.write_bytes(base64.b64decode(raw))
                    updated_ids[sid] = dest.name
                # Flush package/scenes after every completed batch so partial progress survives crashes.
                for idx, scene in enumerate(raw_scenes, start=1):
                    num = int(scene.get("number") or idx)
                    sid = f"scene-{num:02d}"
                    if sid in updated_ids:
                        scene["still_path"] = updated_ids[sid]
                pkg["scenes"] = {"scenes": raw_scenes, "total_seconds": (pkg.get("scenes") or {}).get("total_seconds", 0)}
                pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
                (out_dir / "scenes.json").write_text(json.dumps(pkg["scenes"], indent=2) + "\n", encoding="utf-8")

        def _run_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
            return remote_fn.remote(
                scenes=batch,
                master_prompt=master_prompt,
                master_image_b64=master_b64,
                negative_prompt=str(bible.get("negative_prompt") or ""),
                width=kf_w,
                height=kf_h,
            )

        batch_errors: list[str] = []
        with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
            futures = {pool.submit(_run_batch, b): b for b in batches}
            for fut in as_completed(futures):
                b = futures[fut]
                try:
                    _save_batch(fut.result())
                    logger.info("Saved keyframe batch %s", [x["id"] for x in b])
                except Exception as exc:
                    batch_errors.append(f"{[x['id'] for x in b]}: {exc}")
        if batch_errors and not updated_ids:
            raise RuntimeError("; ".join(batch_errors))
        return (200 if not batch_errors else 207), {
            "ok": not batch_errors,
            "updated": sorted(updated_ids.values()),
            "has_master": master_path.is_file(),
            "errors": batch_errors,
        }
    except Exception as exc:
        logger.exception("Modal keyframe generation failed for %s", slug)
        return 500, {"error": f"Keyframe generation failed: {exc}"}
