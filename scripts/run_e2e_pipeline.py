"""Full end-to-end Wan 2.2-A14B pipeline runner with versioned benchmarking & JSONL logging.

Uses the real LangGraph multi-agent workflow (brief, research, script, critic, scenes, scene_critic),
Modal GPU workers (shorts-image-gen, shorts-wan-video, shorts-post-finish, shorts-qwen-tts),
conditional ColorMatch, Practical-RIFE, optional FlashVSR v1.1, video-first Qwen3-TTS narration,
procedural ambient bed, resolution-aware ASS captions, and deterministic clip QA.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reel_workflow import audio_mix, modal_video
from reel_workflow.benchmark import (
    SKILL_VERSION,
    BenchmarkEntry,
    MeasuredMetrics,
    RunLogger,
    record_benchmark,
)
from reel_workflow.clip_qa import inspect_clip, seam_luma_delta
from reel_workflow.env import load_env
from reel_workflow.graph import graph
from reel_workflow.package import write_package
from reel_workflow.schemas import ShotRecord, Timeline

REGISTRY_PATH = ROOT / "output" / "benchmarks" / "registry.json"

PRESET_STORIES: dict[str, dict[str, Any]] = {
    "cyberpunk_20s": {
        "story_id": "cyberpunk_20s",
        "duration_seconds": 20,
        "topic": (
            "The Last Warm Light — an atmospheric 20-second vertical sci-fi short story in 4 consecutive 5-second shots. "
            "In a rain-drenched nocturnal market alley of towering glowing glass spires, a lone hooded courier carries a small amber lantern "
            "past steaming street stalls toward a quiet steel footbridge overlooking the sleeping city. "
            "Shot 1 (0-5s): Wide/medium tracking shot behind the hooded courier walking down wet neon-reflected asphalt as rain falls and steam drifts. "
            "Shot 2 (5-10s): Intimate close-up of a steaming noodle bowl and glowing warm lantern on a rain-spattered stall counter as chopsticks lift noodles gently. "
            "Shot 3 (10-15s): Medium close-up profile of the courier pausing beneath a glowing awning, rain beading on the dark hood as amber light reflects across tired calm eyes. "
            "Shot 4 (15-20s): Low-angle pull-back on a high rain-streaked steel footbridge as the courier gazes out over misty cyan and amber skyscrapers. "
            "Style: 35mm naturalistic nocturnal cinema, rich wet-surface reflections, subtle film grain, shallow depth of field, NO readable signage or text. "
            "Tone: poetic, reflective, intimate visual essay with sparse evocative narration."
        ),
        "style": "35mm naturalistic nocturnal sci-fi cinema, cool cyan rain and warm amber practical lights, shallow depth of field, subtle film grain",
        "lighting": "practical neon rim lighting, warm lantern bounce, overcast rainy night sky",
        "avoid": "readable text, logos, signage, subtitles, watermark, extra limbs, distorted hands",
        "voice_description": "Warm, calm, intimate cinematic male documentary narrator, low-mid register, unhurried poetic cadence, subtle emotional gravity.",
        "ambience_kind": "rain_night",
    },
    "romantic_60s": {
        "story_id": "romantic_60s",
        "duration_seconds": 60,
        "topic": (
            "Between Two Trains — a 1-minute (12 consecutive 5-second shots) subtle, naturalistic romantic vertical short film. "
            "Late dusk at a quiet rain-kissed European/coastal train station, a young woman in a camel wool coat and a young man in a dark charcoal jacket "
            "miss the last commuter train and share an unspoken quiet connection while waiting on the platform bench under warm tungsten station lamps. "
            "Keep dialogue minimal or pure evocative voiceover — show affection strictly through subtle glances, a shared paper cup of hot coffee, "
            "an umbrella tilted slightly over her shoulder, fingertips nearly brushing on the wooden bench, and a quiet knowing smile as headlights finally approach. "
            "No text or station signs readable. Consistent dusk-to-blue-hour warm-vs-cool lighting arc, 35mm film grain, tender understated European indie cinema."
        ),
        "style": "35mm understated indie romantic cinema, Kodak Portra muted warm skin tones against cool rainy blue-hour station, shallow depth of field, subtle grain",
        "lighting": "warm tungsten overhead platform lamps contrasting against cool dusk rain and blue-hour twilight",
        "avoid": "readable text, station signs, logos, watermarks, subtitles, distorted hands, extra fingers, overly glossy CGI skin",
        "voice_description": "Gentle, warm, slightly hushed female storyteller, natural intimate pacing, tender nostalgic emotion, subtle breath pauses.",
        "ambience_kind": "rain_warm_pad",
    },
}


def _generate_ambient_bed(dest: Path, duration_s: float, kind: str = "rain_night") -> Path | None:
    """Create a subtle, 100% original procedural ambient audio bed via ffmpeg (zero copyright risk)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_s) + 0.5)
    if kind == "rain_warm_pad":
        # Gentle filtered rain hiss + very soft low warm drone (A2 + E3 subtle fifth).
        filter_str = (
            f"anoisesrc=c=pink:r=48000:d={dur:.2f}:a=0.10,lowpass=f=1800,highpass=f=220[rain];"
            f"sine=f=110:r=48000:d={dur:.2f},volume=0.025[d1];"
            f"sine=f=164.81:r=48000:d={dur:.2f},volume=0.015[d2];"
            f"[rain][d1][d2]amix=inputs=3:normalize=0,afade=t=in:st=0:d=1.2,afade=t=out:st={max(0.0, dur-1.5):.2f}:d=1.5"
        )
    else:
        # Nocturnal rain ambience + subtle distant city hum.
        filter_str = (
            f"anoisesrc=c=pink:r=48000:d={dur:.2f}:a=0.12,lowpass=f=2200,highpass=f=250[rain];"
            f"sine=f=65.41:r=48000:d={dur:.2f},volume=0.028[hum];"
            f"[rain][hum]amix=inputs=2:normalize=0,afade=t=in:st=0:d=0.8,afade=t=out:st={max(0.0, dur-1.2):.2f}:d=1.2"
        )
    res = subprocess.run(
        [ffmpeg, "-y", "-f", "lavfi", "-i", filter_str, "-ar", "48000", "-ac", "2", str(dest)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 1000:
        return dest
    return None


def _run_agent_workflow(
    story_cfg: dict[str, Any],
    run_dir: Path,
    logger: RunLogger,
    reuse_plan_from: Path | None = None,
) -> dict[str, Any]:
    if reuse_plan_from and (reuse_plan_from / "package.json").is_file():
        pkg = json.loads((reuse_plan_from / "package.json").read_text(encoding="utf-8"))
        logger.log("agents_reused", {"from": str(reuse_plan_from), "scene_count": len((pkg.get("scenes") or {}).get("scenes") or [])})
        write_package(pkg, run_dir)
        return pkg

    payload = {
        "topic": story_cfg["topic"],
        "duration_seconds": int(story_cfg["duration_seconds"]),
        "style": story_cfg.get("style", ""),
        "lighting": story_cfg.get("lighting", ""),
        "avoid": story_cfg.get("avoid", ""),
        "planner": "grok",
        "offline": False,
        "generate_images": False,  # Keyframes handled by Modal Apache-2.0 worker when i2v shots exist.
        "output_dir": str(run_dir),
    }
    logger.log("agent_input", payload)
    final_state: dict[str, Any] = {}
    for event in graph.stream(payload):
        for node_name, update in event.items():
            if isinstance(update, dict):
                final_state.update(update)
                # Keep logs concise & readable yet complete.
                logger.log(f"node:{node_name}", {"update": update})
                print(f"[agents] completed {node_name} (status={final_state.get('status', '')})", flush=True)
    # Ensure voice_description & tts_provider are saved in creative_bible.audio.
    bible = final_state.get("creative_bible") or {}
    audio = bible.get("audio") or {}
    if story_cfg.get("voice_description"):
        audio["voice_description"] = story_cfg["voice_description"]
    audio["tts_provider"] = "qwen3_tts"
    bible["audio"] = audio
    final_state["creative_bible"] = bible
    write_package(final_state, run_dir)
    return final_state


def _maybe_generate_i2v_keyframes(
    state: dict[str, Any],
    run_dir: Path,
    logger: RunLogger,
) -> tuple[float, float]:
    """Generate Apache-2.0 Qwen-Image/Qwen-Image-Edit keyframes ONLY for shots needing i2v/flf2v."""
    raw_scenes = (state.get("scenes") or {}).get("scenes") or []
    i2v_scenes = [s for s in raw_scenes if str(s.get("mode") or "t2v").lower() in {"i2v", "flf2v"} and not s.get("continuity_from_prev")]
    if not i2v_scenes:
        return 0.0, 0.0
    stills_dir = run_dir / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    # Reuse existing approved stills if already present.
    missing = [s for s in i2v_scenes if not (stills_dir / f"scene-{int(s['number']):02d}.png").is_file()]
    if not missing:
        logger.log("keyframes_reused", {"count": len(i2v_scenes)})
        return 0.0, 0.0

    import modal

    bible = state.get("creative_bible") or {}
    entities = bible.get("entities") or []
    master_prompt = ""
    if entities:
        lead = entities[0]
        master_prompt = (
            f"Vertical 9:16 naturalistic cinematic reference portrait. {lead.get('locked_visual_tokens', '')}. "
            f"{bible.get('visual_style', '')}. {bible.get('color_palette', '')}. {bible.get('lighting_arc', '')}. "
            "Clear face visibility, neutral calm expression, film grain."
        )
    elif len(entities) >= 2:
        cast = [f"{e.get('name')}: {e.get('locked_visual_tokens')}" for e in entities if e.get("kind") == "person"]
        master_prompt = ". ".join(cast) + f". {bible.get('visual_style', '')}."
    if len(entities) >= 2:
        cast = [f"{e.get('name')}: {e.get('locked_visual_tokens')}" for e in entities if e.get("kind") == "person"]
        if cast:
            master_prompt = (
                "Ensemble casting portrait showing each character clearly in natural cinema lighting: "
                + ". ".join(cast)
                + f". {bible.get('visual_style', '')}. {bible.get('color_palette', '')}."
            )

    payload_scenes = [
        {
            "id": f"scene-{int(s['number']):02d}",
            "image_prompt": s.get("image_prompt") or s.get("visual") or "",
            "negative_prompt": s.get("negative_prompt") or bible.get("negative_prompt") or "",
            "seed": 100 + int(s["number"]),
        }
        for s in missing
    ]
    master_path = stills_dir / "master_anchor.jpg"
    master_b64 = base64.b64encode(master_path.read_bytes()).decode("ascii") if master_path.is_file() else ""

    t0 = time.monotonic()
    print(f"[keyframes] Generating {len(payload_scenes)} anchor keyframe(s) via Modal shorts-image-gen…", flush=True)
    fn = modal.Function.from_name("shorts-image-gen", "generate_keyframes")
    res = fn.remote(
        scenes=payload_scenes,
        master_prompt=master_prompt,
        master_image_b64=master_b64,
        negative_prompt=str(bible.get("negative_prompt") or ""),
        width=704,
        height=1280,
    )
    elapsed = round(time.monotonic() - t0, 2)
    est_cost = round(elapsed * 0.000747, 4)  # A100-80GB rate
    if res.get("master_image_b64") and not master_path.is_file():
        master_path.write_bytes(base64.b64decode(res["master_image_b64"]))
    for item in res.get("scenes") or []:
        (stills_dir / f"{item['id']}.png").write_bytes(base64.b64decode(item["image_b64"]))
    logger.log("keyframes_generated", {"count": len(res.get("scenes") or []), "elapsed_s": elapsed, "est_gpu_cost_usd": est_cost, "master_prompt": master_prompt})
    return elapsed, est_cost


def _assemble_with_ambience(
    run_dir: Path,
    clips: list[Path],
    ambience_kind: str,
    caption_style: str = "clean_sans",
    target_fps: int = 24,
    drop_first_frame_flags: list[bool] | None = None,
) -> dict[str, str]:
    """Assemble final video with Qwen3-TTS voiceover, procedural ducked ambience, and scaled ASS captions."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not clips:
        return {}
    probed = audio_mix._ffprobe_size(clips[0])
    width, height = probed if probed else (704, 1280)
    video_dir = run_dir / "video"
    audio_dir = run_dir / "audio"
    vo_path = audio_dir / "voiceover.wav"
    ass_path = audio_dir / "captions.ass"
    total_dur = sum(audio_mix._ffprobe_duration(c) for c in clips)

    silent_concat = video_dir / "_silent_master.mp4"
    audio_mix.concat_seamless_clips(
        clips,
        silent_concat,
        drop_first_frame_flags=drop_first_frame_flags,
        fps=target_fps,
    )

    amb_path = _generate_ambient_bed(audio_dir / "ambience.wav", total_dur, kind=ambience_kind)
    clean_out = video_dir / "final_clean.mp4"
    if vo_path.is_file() and amb_path and amb_path.is_file():
        cmd = [
            ffmpeg, "-y",
            "-i", str(silent_concat),
            "-i", str(vo_path),
            "-i", str(amb_path),
            "-filter_complex",
            (
                "[1:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,asplit=2[vo_sc][vo_mix];"
                "[2:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.22[bg];"
                "[bg][vo_sc]sidechaincompress=threshold=0.03:ratio=4:attack=50:release=350[ducked];"
                "[vo_mix][ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[aout]"
            ),
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart",
            str(clean_out),
        ]
    elif vo_path.is_file():
        cmd = [
            ffmpeg, "-y", "-i", str(silent_concat), "-i", str(vo_path),
            "-filter_complex", "[1:a]aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11,aformat=channel_layouts=stereo[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart",
            str(clean_out),
        ]
    else:
        shutil.copy2(silent_concat, clean_out)
        cmd = []
    if cmd:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if res.returncode != 0 or not clean_out.is_file():
            raise RuntimeError(f"Audio mux failed for {clean_out.name}: {res.stderr[-500:]}")

    final_out = video_dir / "final.mp4"
    if vo_path.is_file():
        if not ass_path.is_file():
            _, scenes = audio_mix._load_package_and_scenes(run_dir)
            audio_mix.write_ass_captions(audio_mix.transcribe_words(vo_path, scenes), ass_path, style=caption_style, width=width, height=height)
        escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", r"\:")
        burn = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(clean_out),
                "-vf", f"subtitles='{escaped_ass}'",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(final_out),
            ],
            capture_output=True, text=True, timeout=240, check=False,
        )
        if burn.returncode != 0 or not final_out.is_file():
            raise RuntimeError(f"Caption burn failed for {final_out.name}: {burn.stderr[-500:]}")
    else:
        shutil.copy2(clean_out, final_out)

    silent_concat.unlink(missing_ok=True)
    return {
        "final_video": str(final_out),
        "final_clean": str(clean_out),
        "voiceover": str(vo_path) if vo_path.is_file() else "",
        "ambience": str(amb_path) if amb_path and amb_path.is_file() else "",
        "captions": str(ass_path) if ass_path.is_file() else "",
    }


def run_pipeline(args: argparse.Namespace) -> None:
    import modal

    load_env(ROOT / ".env")
    story_cfg = PRESET_STORIES[args.story]
    run_id = f"{args.story}_{args.iteration}"
    run_dir = ROOT / "output" / "benchmarks" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir)
    wall_t0 = time.monotonic()

    reuse_from = Path(args.reuse_plan_from) if args.reuse_plan_from else None
    state = _run_agent_workflow(story_cfg, run_dir, logger, reuse_plan_from=reuse_from)
    pkg = json.loads((run_dir / "package.json").read_text(encoding="utf-8"))
    raw_scenes = (pkg.get("scenes") or {}).get("scenes") or []
    if not raw_scenes:
        raise RuntimeError("Agent workflow produced zero scenes.")

    # Force exact shot count target = duration / 5s when needed? Log actual count cleanly.
    print(f"[pipeline] {run_id}: {len(raw_scenes)} planned scenes (status={pkg.get('status')})", flush=True)

    # Apply --force-mode BEFORE keyframe generation so i2v/flf2v keyframes are never skipped!
    if args.force_mode:
        for sc in raw_scenes:
            sc["mode"] = args.force_mode
        pkg["scenes"]["scenes"] = raw_scenes
        (run_dir / "package.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
        (run_dir / "scenes.json").write_text(json.dumps(pkg["scenes"], indent=2) + "\n", encoding="utf-8")
        logger.log("force_mode_applied", {"mode": args.force_mode, "count": len(raw_scenes)})
        print(f"[pipeline] Applied force_mode={args.force_mode} to {len(raw_scenes)} scene(s)", flush=True)

    # Generate keyframes for any i2v/flf2v scenes.
    kf_s, kf_cost = _maybe_generate_i2v_keyframes(pkg, run_dir, logger)

    # Build Modal payloads using our official mode-aware profile.
    profile = args.profile
    spec = modal_video.PROFILES[profile]
    video_dir = run_dir / "video"
    video_dir.mkdir(parents=True, exist_ok=True)

    # Render T2V and I2V shots via the deployed Modal worker (honor per-scene continuity_from_prev).
    payload_scenes = modal_video.build_modal_scenes(run_dir, mode=args.default_mode, profile=profile, chain=False)
    for idx, row in enumerate(payload_scenes, start=1):
        row["seed"] = args.seed_base + idx
        orig_scene = raw_scenes[idx - 1] if idx - 1 < len(raw_scenes) else {}
        if orig_scene.get("continuity_from_prev") and idx > 1:
            row["continuity_from_prev"] = True
            row["drop_first_frame"] = True
        if args.force_mode:
            row["mode"] = args.force_mode
            is_i2v = args.force_mode in {"i2v", "flf2v"}
            row["flow_shift"] = spec.get("i2v_flow_shift", 5.0) if is_i2v else spec.get("flow_shift", 12.0)
            row["guidance_scale"] = spec.get("i2v_guidance_scale", row["guidance_scale"]) if is_i2v else spec.get("guidance_scale", row["guidance_scale"])
            row["guidance_scale_2"] = spec.get("i2v_guidance_scale_2", row.get("guidance_scale_2", 1.0)) if is_i2v else spec.get("guidance_scale_2", row.get("guidance_scale_2", 1.0))
            if not is_i2v:
                row.pop("image_b64", None)
            elif not row.get("image_b64") and not row.get("continuity_from_prev"):
                raise RuntimeError(
                    f"Scene {row['id']} has mode={args.force_mode} but is missing keyframe image_b64 — refusing silent fallback to T2V."
                )
    logger.log("render_request", {"profile": profile, "count": len(payload_scenes), "scenes": [{k: v for k, v in r.items() if k not in {"image_b64", "end_image_b64"}} for r in payload_scenes]})

    # Render shots (supports skipping already-rendered clips for targeted rerolls).
    fn = modal.Function.from_name("shorts-wan-video", spec["fn_name"])
    rife_fn = modal.Function.from_name("shorts-post-finish", "interpolate_rife")
    cm_fn = modal.Function.from_name("shorts-post-finish", "color_match_clip")
    vsr_fn = modal.Function.from_name("shorts-post-finish", "upscale_flashvsr") if args.upscale == "flashvsr" else None

    video_gpu_s = 0.0
    video_cost = kf_cost
    post_gpu_s = 0.0
    post_cost = 0.0
    retries = 0
    regenerations = 0
    clips_final: list[Path] = []
    shot_records: list[ShotRecord] = []
    seam_deltas: list[float] = []
    prev_raw_mp4: Path | None = None
    prev_last_png: Path | None = None
    cursor = 0.0

    # Batch independent shots when possible to minimize cold starts!
    to_render: list[dict[str, Any]] = []
    for row in payload_scenes:
        raw_mp4 = video_dir / f"{row['id']}.mp4"
        if args.reuse_clips and raw_mp4.is_file() and raw_mp4.stat().st_size > 10_000:
            continue
        to_render.append(row)

    rendered_map: dict[str, dict[str, Any]] = {}
    if to_render:
        bsize = max(1, int(args.batch_size))
        chunks: list[list[dict[str, Any]]] = []
        for row in to_render:
            # Never split a continuity_from_prev clip away from its predecessor.
            if chunks and (len(chunks[-1]) < bsize or row.get("continuity_from_prev")):
                chunks[-1].append(row)
            else:
                chunks.append([row])
        total_chunks = len(chunks)
        for c_num, chunk in enumerate(chunks, start=1):
            print(
                f"[pipeline] Rendering batch {c_num}/{total_chunks} ({len(chunk)} clip(s): "
                f"{chunk[0]['id']}..{chunk[-1]['id']}) on shorts-wan-video.{spec['fn_name']}…",
                flush=True,
            )
            returned = fn.remote(chunk)
            for item in returned:
                rendered_map[item["id"]] = item
                cid = item["id"]
                (video_dir / f"{cid}.mp4").write_bytes(base64.b64decode(item["mp4_b64"]))
                if item.get("last_frame_png_b64"):
                    (video_dir / f"{cid}_last.png").write_bytes(base64.b64decode(item["last_frame_png_b64"]))
                m = item.get("metrics") or {}
                video_gpu_s += float(m.get("elapsed_seconds") or 0.0)
                video_cost += float(m.get("est_gpu_cost_usd") or 0.0)
                logger.log("clip_rendered", {"id": cid, "metrics": m})
                print(
                    f"[pipeline] Saved {cid}.mp4 ({m.get('mode', '?')}, {m.get('elapsed_seconds', 0):.1f}s, "
                    f"est=${m.get('est_gpu_cost_usd', 0):.4f})",
                    flush=True,
                )

    # Post-process + QA each shot sequentially.
    clips_ok = 0
    motion_deltas: list[float] = []
    black_ratios: list[float] = []
    frozen_ratios: list[float] = []
    for idx, row in enumerate(payload_scenes, start=1):
        cid = row["id"]
        raw_mp4 = video_dir / f"{cid}.mp4"
        last_png = video_dir / f"{cid}_last.png"
        if not raw_mp4.is_file():
            logger.log("clip_missing", {"id": cid})
            continue

        qa_raw = inspect_clip(raw_mp4)
        # Automatic 1-shot retry if QA catches a corrupt/frozen/black clip.
        if not qa_raw["ok"] and args.max_retries > 0:
            retries += 1
            regenerations += 1
            retry_row = dict(row, seed=int(row["seed"]) + 77)
            print(f"[qa] Retrying {cid} due to {qa_raw['issues']} (seed={retry_row['seed']})…", flush=True)
            ret = fn.remote([retry_row])[0]
            raw_mp4.write_bytes(base64.b64decode(ret["mp4_b64"]))
            if ret.get("last_frame_png_b64"):
                last_png.write_bytes(base64.b64decode(ret["last_frame_png_b64"]))
            m = ret.get("metrics") or {}
            video_gpu_s += float(m.get("elapsed_seconds") or 0.0)
            video_cost += float(m.get("est_gpu_cost_usd") or 0.0)
            logger.log("clip_retried", {"id": cid, "reason": qa_raw["issues"], "metrics": m})
            qa_raw = inspect_clip(raw_mp4)

        work_mp4 = raw_mp4
        # Conditional ColorMatch ONLY when seam luminance jump > 4.0 (per verified Gate 2 finding).
        if prev_raw_mp4 is not None and prev_last_png is not None and prev_last_png.is_file():
            delta = seam_luma_delta(prev_raw_mp4, raw_mp4)
            if delta is not None:
                seam_deltas.append(delta)
                if delta > 4.0 and args.colormatch_cuts:
                    cm_res = cm_fn.remote(
                        base64.b64encode(work_mp4.read_bytes()).decode("ascii"),
                        base64.b64encode(prev_last_png.read_bytes()).decode("ascii"),
                        strength=0.45,
                    )
                    cm_out = video_dir / f"{cid}_cm.mp4"
                    cm_out.write_bytes(base64.b64decode(cm_res["mp4_b64"]))
                    work_mp4 = cm_out
                    cm_m = cm_res.get("metrics") or {}
                    post_gpu_s += float(cm_m.get("elapsed_seconds") or 0.0)
                    logger.log("clip_colormatched", {"id": cid, "seam_delta_before": delta, "metrics": cm_m})

        # Optional FlashVSR 2x upscale.
        if vsr_fn is not None:
            print(f"[post] Upscaling {cid} ({idx}/{len(payload_scenes)}) via FlashVSR v1.1…", flush=True)
            vsr_res = vsr_fn.remote(base64.b64encode(work_mp4.read_bytes()).decode("ascii"), scale=2)
            vsr_out = video_dir / f"{cid}_vsr.mp4"
            vsr_out.write_bytes(base64.b64decode(vsr_res["mp4_b64"]))
            work_mp4 = vsr_out
            vm = vsr_res.get("metrics") or {}
            post_gpu_s += float(vm.get("elapsed_seconds") or 0.0)
            post_cost += float(vm.get("est_gpu_cost_usd") or 0.0)
            logger.log("clip_upscaled", {"id": cid, "metrics": vm})

        # Optical-flow interpolation 16 -> 24fps.
        print(f"[post] Interpolating {cid} ({idx}/{len(payload_scenes)}) to 24fps via Practical-RIFE…", flush=True)
        rife_res = rife_fn.remote(base64.b64encode(work_mp4.read_bytes()).decode("ascii"), target_fps=24)
        fin_clip = video_dir / f"{cid}_24fps.mp4"
        fin_clip.write_bytes(base64.b64decode(rife_res["mp4_b64"]))
        rm = rife_res.get("metrics") or {}
        post_gpu_s += float(rm.get("elapsed_seconds") or 0.0)
        post_cost += float(rm.get("est_gpu_cost_usd") or 0.0)
        logger.log("clip_interpolated", {"id": cid, "metrics": rm})

        qa_fin = inspect_clip(fin_clip)
        if qa_fin["ok"]:
            clips_ok += 1
        st = qa_fin.get("stats") or {}
        if st:
            motion_deltas.append(st.get("avg_motion_delta", 0.0))
            black_ratios.append(st.get("black_ratio", 0.0))
            frozen_ratios.append(st.get("frozen_pair_ratio", 0.0))

        dur = float((qa_fin.get("meta") or {}).get("duration_seconds") or 5.0)
        meta = qa_fin.get("meta") or {}
        shot_records.append(
            ShotRecord(
                number=idx,
                mode=row.get("mode", "t2v"),
                start_second=round(cursor, 2),
                duration_seconds=round(dur, 3),
                fps=24,
                width=int(meta.get("width") or 704),
                height=int(meta.get("height") or 1280),
                clip_path=fin_clip.name,
                clip_version=1,
                last_frame_path=last_png.name if last_png.is_file() else "",
                qa_ok=qa_fin["ok"],
                qa_issues=qa_fin["issues"],
            )
        )
        # Update scene durations to REAL video durations (video-first sync!).
        if idx - 1 < len(raw_scenes):
            raw_scenes[idx - 1]["duration_seconds"] = round(dur, 3)
            raw_scenes[idx - 1]["planned_duration_seconds"] = round(dur, 3)
            raw_scenes[idx - 1]["clip_path"] = fin_clip.name
        clips_final.append(fin_clip)
        cursor += dur
        prev_raw_mp4 = raw_mp4
        prev_last_png = last_png

    # Persist updated video-first durations (+ optional voice_description override) before TTS synthesis.
    if args.voice_description:
        bible = pkg.get("creative_bible") or {}
        audio_cfg = bible.get("audio") or {}
        audio_cfg["voice_description"] = args.voice_description.strip()
        bible["audio"] = audio_cfg
        pkg["creative_bible"] = bible
    pkg["scenes"] = {"scenes": raw_scenes, "total_seconds": round(cursor, 2)}
    (run_dir / "package.json").write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
    (run_dir / "scenes.json").write_text(json.dumps(pkg["scenes"], indent=2) + "\n", encoding="utf-8")

    # Video-first Qwen3-TTS narration sized to real durations.
    voice_desc = (args.voice_description or story_cfg.get("voice_description", "")).strip()
    print(f"[pipeline] Synthesizing video-first Qwen3-TTS narration ({len(clips_final)} shots)…", flush=True)
    tts_t0 = time.monotonic()
    vo_res = audio_mix.synthesize_voiceover(
        run_dir,
        voice_id=voice_desc,
        tts_provider="qwen3_tts",
        video_first=True,
    )
    tts_s = round(time.monotonic() - tts_t0, 2)
    tts_cost = round(tts_s * 0.000275, 4)  # conservative A10 estimate
    logger.log("tts_completed", {"result": vo_res, "elapsed_s": tts_s, "est_gpu_cost_usd": tts_cost})

    # Final assembly with procedural ambient bed + resolution-aware ASS captions.
    print("[pipeline] Assembling final reel with ambience & scaled captions…", flush=True)
    cap_style = str(((pkg.get("creative_bible") or {}).get("audio") or {}).get("caption_style") or "clean_sans")
    drop_flags = [bool(sc.get("continuity_from_prev")) for sc in raw_scenes[: len(clips_final)]]
    assembled = _assemble_with_ambience(
        run_dir,
        clips_final,
        ambience_kind=story_cfg.get("ambience_kind", "rain_night"),
        caption_style=cap_style,
        target_fps=24,
        drop_first_frame_flags=drop_flags,
    )
    final_mp4 = Path(assembled["final_video"])
    final_qa = inspect_clip(final_mp4)
    logger.log("final_assembled", {"assembled": assembled, "qa": final_qa})

    # Write canonical timeline.json.
    timeline = Timeline(
        width=int((final_qa.get("meta") or {}).get("width") or 704),
        height=int((final_qa.get("meta") or {}).get("height") or 1280),
        fps=24,
        total_seconds=round(float((final_qa.get("meta") or {}).get("duration_seconds") or cursor), 2),
        shots=shot_records,
    )
    (run_dir / "timeline.json").write_text(timeline.model_dump_json(indent=2) + "\n", encoding="utf-8")

    wall_total = round(time.monotonic() - wall_t0, 2)
    measured = MeasuredMetrics(
        total_wall_seconds=wall_total,
        video_gpu_seconds=round(video_gpu_s + kf_s, 2),
        post_gpu_seconds=round(post_gpu_s, 2),
        tts_gpu_seconds=tts_s,
        est_video_cost_usd=round(video_cost, 4),
        est_post_cost_usd=round(post_cost, 4),
        est_tts_cost_usd=tts_cost,
        est_total_cost_usd=round(video_cost + post_cost + tts_cost, 4),
        clips_requested=len(payload_scenes),
        clips_succeeded=clips_ok,
        success_rate=round(clips_ok / max(1, len(payload_scenes)), 3),
        retries=retries,
        regenerations=regenerations,
        final_width=int((final_qa.get("meta") or {}).get("width") or 0),
        final_height=int((final_qa.get("meta") or {}).get("height") or 0),
        final_fps=str((final_qa.get("meta") or {}).get("r_frame_rate") or ""),
        final_duration_seconds=float((final_qa.get("meta") or {}).get("duration_seconds") or 0.0),
        final_bytes=int(final_qa.get("bytes") or 0),
        avg_motion_delta=round(sum(motion_deltas) / max(1, len(motion_deltas)), 3),
        black_frame_ratio=round(sum(black_ratios) / max(1, len(black_ratios)), 3),
        frozen_pair_ratio=round(sum(frozen_ratios) / max(1, len(frozen_ratios)), 3),
        seam_luma_deltas=seam_deltas,
    )
    entry = BenchmarkEntry(
        run_id=run_id,
        iteration=args.iteration,
        skill_version=SKILL_VERSION,
        story_id=args.story,
        model_profile=f"{profile}+rife" + ("+flashvsr" if args.upscale == "flashvsr" else ""),
        config={
            "default_mode": args.default_mode,
            "force_mode": args.force_mode,
            "upscale": args.upscale,
            "seed_base": args.seed_base,
            "colormatch_cuts": args.colormatch_cuts,
        },
        measured=measured,
        artifacts=assembled,
    )
    record_benchmark(REGISTRY_PATH, entry)
    print(f"[pipeline] COMPLETE {run_id} cost≈${measured.est_total_cost_usd:.3f} wall={wall_total}s final={final_mp4}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--story", choices=list(PRESET_STORIES.keys()), required=True)
    p.add_argument("--iteration", default="v1")
    p.add_argument("--profile", choices=["h100_a14b_fast", "a100_a14b"], default="h100_a14b_fast")
    p.add_argument("--default-mode", choices=["t2v", "i2v"], default="t2v")
    p.add_argument("--force-mode", choices=["", "t2v", "i2v"], default="")
    p.add_argument("--upscale", choices=["none", "flashvsr"], default="none")
    p.add_argument("--colormatch-cuts", action="store_true")
    p.add_argument("--reuse-plan-from", default="")
    p.add_argument("--reuse-clips", action="store_true")
    p.add_argument("--seed-base", type=int, default=200)
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--voice-description", default="")
    run_pipeline(p.parse_args())


if __name__ == "__main__":
    main()
