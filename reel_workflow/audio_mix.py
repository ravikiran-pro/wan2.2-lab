from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger("reel_workflow.audio_mix")

ROOT = Path(__file__).resolve().parent.parent
KOKORO_DIR = ROOT / "models" / "kokoro"
MUSIC_DIR = ROOT / "assets" / "music"

KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

SUPPORTED_VOICES = {
    "bm_george": "Calm authoritative British male",
    "bm_fable": "Warm storytelling British male",
    "am_michael": "Clear modern American male",
    "am_fenrir": "Deep resonant American male",
    "af_heart": "Rich expressive warm female",
    "af_bella": "Crisp engaging American female",
    "bf_emma": "Measured British female",
}


def audio_tools_available() -> dict[str, bool]:
    def _has(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except ImportError:
            return False

    return {
        "kokoro": _has("kokoro_onnx") and _has("soundfile"),
        "whisper": _has("faster_whisper"),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "music_tracks": len(list_music_tracks()) > 0,
    }


def list_music_tracks() -> list[Path]:
    if not MUSIC_DIR.is_dir():
        return []
    exts = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
    return sorted(p for p in MUSIC_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)


def pick_music_track(mood: str = "") -> Path | None:
    tracks = list_music_tracks()
    if not tracks or (mood or "").strip().lower() in {"", "none", "silent"}:
        return None
    tokens = [t for t in mood.lower().replace("-", " ").split() if len(t) > 2]
    for track in tracks:
        stem = track.stem.lower()
        if any(tok in stem for tok in tokens):
            return track
    return tracks[0]


def ensure_kokoro_models() -> tuple[Path, Path]:
    KOKORO_DIR.mkdir(parents=True, exist_ok=True)
    model_path = KOKORO_DIR / "kokoro-v1.0.onnx"
    voices_path = KOKORO_DIR / "voices-v1.0.bin"
    if not model_path.is_file():
        logger.info("Downloading Kokoro ONNX model to %s", model_path)
        urllib.request.urlretrieve(KOKORO_MODEL_URL, model_path)
    if not voices_path.is_file():
        logger.info("Downloading Kokoro voices file to %s", voices_path)
        urllib.request.urlretrieve(KOKORO_VOICES_URL, voices_path)
    return model_path, voices_path


def _ffprobe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return 0.0
    res = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def _ffprobe_size(path: Path) -> tuple[int, int] | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return None
    res = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    raw = res.stdout.strip()
    if "x" not in raw:
        return None
    try:
        w, h = raw.split("x", 1)
        return int(w), int(h)
    except ValueError:
        return None


def _load_package_and_scenes(out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pkg_path = out_dir / "package.json"
    scenes_path = out_dir / "scenes.json"
    if pkg_path.is_file():
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        raw_scenes = (pkg.get("scenes") or {}).get("scenes") or []
        return pkg, raw_scenes
    if scenes_path.is_file():
        sc = json.loads(scenes_path.read_text(encoding="utf-8"))
        return {"scenes": sc}, sc.get("scenes") or []
    raise FileNotFoundError("No package.json or scenes.json found for this workflow.")


def _save_updated_scenes(out_dir: Path, pkg: dict[str, Any], scenes: list[dict[str, Any]]) -> None:
    total = round(sum(float(s.get("duration_seconds") or 0.0) for s in scenes), 2)
    scene_pack = {"scenes": scenes, "total_seconds": total}
    (out_dir / "scenes.json").write_text(json.dumps(scene_pack, indent=2) + "\n", encoding="utf-8")
    pkg_path = out_dir / "package.json"
    if pkg_path.is_file():
        pkg["scenes"] = scene_pack
        pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")


def _synthesize_qwen3_batch(
    lines: list[dict[str, Any]],
) -> dict[str, tuple[Any, int]]:
    """Call deployed Modal shorts-qwen-tts (Apache-2.0 Qwen3-TTS 1.7B) and decode WAVs."""
    import base64
    import io

    import modal
    import numpy as np
    import soundfile as sf

    app_name = (str((__import__("os").environ.get("MODAL_TTS_APP") or "shorts-qwen-tts"))).strip()
    fn = modal.Function.from_name(app_name, "synthesize_batch")
    returned = fn.remote(lines)
    decoded: dict[str, tuple[Any, int]] = {}
    for item in returned:
        raw = base64.b64decode(item["wav_b64"])
        samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        decoded[str(item["id"])] = (samples, int(sr))
    return decoded


def synthesize_voiceover(
    out_dir: Path,
    voice_id: str = "",
    speaking_speed: float | None = None,
    pause_seconds: float = 0.25,
    tts_provider: str = "",
    video_first: bool = False,
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    pkg, scenes = _load_package_and_scenes(out_dir)
    if not scenes:
        raise ValueError("This workflow has no scenes to voice.")

    audio_cfg = ((pkg.get("creative_bible") or {}).get("audio") or {})
    chosen_provider = (tts_provider or audio_cfg.get("tts_provider") or "kokoro").strip().lower()
    if chosen_provider not in {"qwen3_tts", "kokoro"}:
        chosen_provider = "kokoro"
    chosen_voice = (voice_id or audio_cfg.get("voice_id") or "bm_george").strip()
    voice_desc = (audio_cfg.get("voice_description") or chosen_voice or "Warm, clear cinematic documentary narrator, measured pacing.").strip()
    speed = float(speaking_speed if speaking_speed is not None else (audio_cfg.get("speaking_speed") or 0.95))
    speed = min(1.35, max(0.75, speed))

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = 24000
    full_chunks: list[np.ndarray] = []
    silence = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)

    qwen_audio: dict[str, tuple[np.ndarray, int]] = {}
    kokoro = None
    if chosen_provider == "qwen3_tts":
        batch = []
        for idx, scene in enumerate(scenes, start=1):
            text = str(scene.get("voiceover") or "").strip()
            if not text:
                continue
            num = int(scene.get("number") or idx)
            speaker_pref = str(audio_cfg.get("qwen_speaker") or "").strip()
            if not speaker_pref:
                low_desc = voice_desc.lower()
                speaker_pref = "Serena" if any(k in low_desc for k in ("female", "woman", "she", "her")) else "Ryan"
            batch.append(
                {
                    "id": f"scene_{num:02d}",
                    "text": text,
                    "language": "English",
                    # Lock speaker identity across EVERY shot using CustomVoice (prevents VoiceDesign gender/timbre drift).
                    "mode": "custom_voice",
                    "speaker": speaker_pref,
                    "instruct": voice_desc,
                }
            )
        if batch:
            qwen_audio = _synthesize_qwen3_batch(batch)
    else:
        from kokoro_onnx import Kokoro

        if chosen_voice not in SUPPORTED_VOICES:
            chosen_voice = "bm_george"
        model_path, voices_path = ensure_kokoro_models()
        kokoro = Kokoro(str(model_path), str(voices_path))

    pending_stems = []
    fiction = pkg.get("planner") == "modal_fiction"
    cast = {entity["id"]: entity.get("voice_id") for entity in (pkg.get("creative_bible") or {}).get("entities", [])}
    cursor = 0.0
    overrun_warnings: list[str] = []
    for idx, scene in enumerate(scenes, start=1):
        number = int(scene.get("number") or idx)
        text = str(scene.get("voiceover") or "").strip()
        dest = audio_dir / f"scene_{number:02d}.wav"
        scene_key = f"scene_{number:02d}"
        if not text:
            dur = float(scene.get("duration_seconds") or 3.0)
            samples = np.zeros(int(sample_rate * dur), dtype=np.float32)
        elif chosen_provider == "qwen3_tts" and scene_key in qwen_audio:
            samples, sample_rate = qwen_audio[scene_key]
            silence = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)
        else:
            voice = cast.get(scene.get("speaker_id")) if fiction else chosen_voice
            if voice not in SUPPORTED_VOICES:
                voice = chosen_voice if chosen_voice in SUPPORTED_VOICES else "bm_george"
            samples, sample_rate = kokoro.create(text, voice=voice, speed=speed, lang="en-us" if voice.startswith("a") else "en-gb")
            samples = np.asarray(samples, dtype=np.float32)
            silence = np.zeros(int(sample_rate * pause_seconds), dtype=np.float32)
        if fiction or video_first:
            planned = float(scene.setdefault("planned_duration_seconds", scene["duration_seconds"]))
            raw_audio_dur = round(len(samples) / sample_rate, 3) if text else 0.0
            scene["audio_duration_seconds"] = raw_audio_dur
            frames = round(planned * sample_rate)
            if not text:
                samples = np.zeros(frames, dtype=np.float32)
            elif len(samples) > frames:
                if fiction:
                    raise ValueError(f"Scene {number} needs {raw_audio_dur:.1f}s for a {planned}s shot. Increase voice speed or shorten the line.")
                # Never hard-slice mid-word: softly speed up via ffmpeg atempo (max 1.25x) so complete sentences fit.
                ratio = min(1.25, (len(samples) / max(1, frames - int(0.08 * sample_rate))))
                overrun_warnings.append(f"Scene {number}: speech {raw_audio_dur:.2f}s > video {planned:.2f}s (atempo={ratio:.2f}x)")
                ffmpeg_bin = shutil.which("ffmpeg")
                if ffmpeg_bin:
                    tmp_in = audio_dir / f"_tmp_in_{number:02d}.wav"
                    tmp_out = audio_dir / f"_tmp_out_{number:02d}.wav"
                    sf.write(str(tmp_in), samples, sample_rate)
                    r = subprocess.run(
                        [ffmpeg_bin, "-y", "-i", str(tmp_in), "-af", f"atempo={ratio:.3f}", str(tmp_out)],
                        capture_output=True, timeout=30, check=False,
                    )
                    if r.returncode == 0 and tmp_out.is_file():
                        sped, _ = sf.read(str(tmp_out), dtype="float32")
                        samples = np.asarray(sped, dtype=np.float32)
                    tmp_in.unlink(missing_ok=True)
                    tmp_out.unlink(missing_ok=True)
                if len(samples) > frames:
                    samples = samples[:frames]
                else:
                    samples = np.pad(samples, (0, frames - len(samples)))
            else:
                samples = np.pad(samples, (0, frames - len(samples)))
            pending_stems.append((dest, samples))
            scene.update(audio_path=dest.name, start_second=round(cursor, 2), duration_seconds=planned)
            full_chunks.append(samples)
            cursor += planned
            continue
        sf.write(str(dest), samples, sample_rate)
        dur = round(len(samples) / float(sample_rate), 2)
        scene["audio_path"] = dest.name
        scene["audio_duration_seconds"] = dur
        scene["start_second"] = round(cursor, 2)
        # Keep video duration slightly padded so speech never cuts off abruptly.
        scene["duration_seconds"] = round(dur + (pause_seconds if idx < len(scenes) else 0.4), 2)
        full_chunks.append(samples)
        if idx < len(scenes):
            full_chunks.append(silence)
        cursor += scene["duration_seconds"]

    for dest, samples in pending_stems:
        sf.write(str(dest), samples, sample_rate)
    vo_path = audio_dir / "voiceover.wav"
    combined = np.concatenate(full_chunks) if full_chunks else np.zeros(sample_rate, dtype=np.float32)
    sf.write(str(vo_path), combined, sample_rate)

    # Probe real clip resolution when video exists so ASS captions scale accurately.
    cap_w, cap_h = 704, 1280
    first_clip_name = str(scenes[0].get("clip_path") or "")
    if first_clip_name:
        probed = _ffprobe_size(out_dir / "video" / first_clip_name)
        if probed:
            cap_w, cap_h = probed

    # Extract timestamps for captions (Whisper if available, else phrase fallback).
    caption_style = str(audio_cfg.get("caption_style") or "clean_sans")
    words = transcribe_words(vo_path, scenes)
    ass_path = audio_dir / "captions.ass"
    write_ass_captions(words, ass_path, style=caption_style, width=cap_w, height=cap_h)

    _save_updated_scenes(out_dir, pkg, scenes)
    total_dur = round(len(combined) / float(sample_rate), 2)
    return {
        "voiceover": vo_path.name,
        "captions": ass_path.name,
        "tts_provider": chosen_provider,
        "voice_id": chosen_voice,
        "speaking_speed": speed,
        "caption_style": caption_style,
        "caption_resolution": f"{cap_w}x{cap_h}",
        "duration_seconds": total_dur,
        "scene_count": len(scenes),
        "word_count": len(words),
        "warnings": overrun_warnings,
    }


def _detect_speech_window(wav_path: Path, start_s: float, window_s: float) -> tuple[float, float]:
    """Find the active speech onset/offset inside [start_s, start_s + window_s] via RMS energy."""
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        i0 = max(0, int(start_s * sr))
        i1 = min(len(data), int((start_s + window_s) * sr))
        seg = data[i0:i1]
        if len(seg) < int(0.1 * sr):
            return start_s, start_s + max(0.3, window_s)
        hop = max(1, int(0.02 * sr))
        n = len(seg) // hop
        if n <= 0:
            return start_s, start_s + max(0.3, window_s)
        rms = np.sqrt(np.mean(seg[: n * hop].reshape(n, hop) ** 2, axis=1))
        peak = float(np.max(rms)) if len(rms) else 0.0
        if peak < 1e-4:
            return start_s, start_s + max(0.3, window_s)
        active = np.where(rms >= peak * 0.08)[0]
        if len(active) == 0:
            return start_s, start_s + max(0.3, window_s)
        on = start_s + max(0.0, (int(active[0]) * hop) / sr - 0.04)
        off = start_s + min(window_s, ((int(active[-1]) + 1) * hop) / sr + 0.08)
        if off - on < 0.25:
            return start_s, start_s + max(0.3, window_s)
        return round(on, 3), round(off, 3)
    except Exception:
        return round(start_s, 3), round(start_s + max(0.3, window_s), 3)


def transcribe_words(wav_path: Path, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return accurate word-timed captions using verbatim script text aligned per scene.

    Uses scene boundaries + per-scene RMS active-speech windows (so spelling, punctuation,
    and shot-cut alignment are 100% faithful with zero ASR typos like 'haired them'),
    falling back to faster-whisper only when scene voiceover text is absent.
    """
    has_script = any(str(sc.get("voiceover") or "").strip() for sc in scenes)
    if has_script and wav_path.is_file():
        words: list[dict[str, Any]] = []
        cursor = 0.0
        for scene in scenes:
            text = str(scene.get("voiceover") or "").strip()
            slot_dur = float(scene.get("duration_seconds") or scene.get("planned_duration_seconds") or 4.0)
            start_s = float(scene.get("start_second") if scene.get("start_second") is not None else cursor)
            cursor = start_s + slot_dur
            tokens = text.split()
            if not tokens:
                continue
            on_s, off_s = _detect_speech_window(wav_path, start_s, slot_dur)
            # Clamp strictly inside this shot so no caption ever bleeds across a visual cut.
            max_end = start_s + max(0.3, slot_dur - 0.05)
            off_s = min(off_s, max_end)
            on_s = min(on_s, off_s - 0.2)
            # Weight word duration lightly by character length for natural speech cadence.
            weights = [max(2, len(t.strip(".,?!;:\"'—-"))) for t in tokens]
            total_w = float(sum(weights))
            span = max(0.25, off_s - on_s)
            t = on_s
            for idx, (tok, w) in enumerate(zip(tokens, weights)):
                dur = span * (w / total_w)
                end_t = off_s if idx == len(tokens) - 1 else (t + dur)
                words.append({"word": tok, "start": round(t, 3), "end": round(end_t, 3), "scene": int(scene.get("number") or 0)})
                t = end_t
        if words:
            return words

    try:
        from faster_whisper import WhisperModel

        model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
        import numpy as np

        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(wav_path), "-ac", "1", "-ar", "16000",
             "-f", "f32le", "pipe:1"], capture_output=True, check=True, timeout=60,
        )
        samples = np.frombuffer(decoded.stdout, dtype="<f4")
        segments, _info = model.transcribe(samples, word_timestamps=True, vad_filter=True)
        words = []
        for seg in segments:
            for w in seg.words or []:
                token = str(w.word or "").strip()
                if token:
                    words.append({"word": token, "start": float(w.start), "end": float(w.end)})
        if words:
            return words
    except Exception as exc:
        logger.warning("faster-whisper failed (%s); falling back to even word timing.", exc)

    # Fallback: distribute each scene's words evenly across its real audio duration.
    words = []
    for scene in scenes:
        text = str(scene.get("voiceover") or "").strip()
        tokens = text.split()
        if not tokens:
            continue
        start = float(scene.get("start_second") or 0.0)
        dur = max(0.5, float(scene.get("audio_duration_seconds") or scene.get("duration_seconds") or 3.0))
        step = dur / len(tokens)
        for i, tok in enumerate(tokens):
            words.append({"word": tok, "start": round(start + i * step, 3), "end": round(start + (i + 1) * step, 3)})
    return words


def _ass_time(seconds: float) -> str:
    total = max(0.0, float(seconds))
    hrs = int(total // 3600)
    mins = int((total % 3600) // 60)
    secs = int(total % 60)
    cs = int(round((total - math.floor(total)) * 100))
    if cs >= 100:
        cs = 99
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _group_phrases(words: list[dict[str, Any]], max_words: int = 4, max_chars: int = 20) -> list[dict[str, Any]]:
    phrases: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    for item in words:
        if buf and buf[-1].get("scene") is not None and item.get("scene") != buf[-1].get("scene"):
            phrases.append({"text": " ".join(w["word"] for w in buf), "start": buf[0]["start"], "end": buf[-1]["end"]})
            buf = []
        buf.append(item)
        text = " ".join(w["word"] for w in buf)
        ends_sentence = item["word"].endswith((".", "?", "!", "—", ";"))
        if ends_sentence or len(buf) >= max_words or len(text) >= max_chars:
            phrases.append({"text": text, "start": buf[0]["start"], "end": buf[-1]["end"]})
            buf = []
    if buf:
        phrases.append({"text": " ".join(w["word"] for w in buf), "start": buf[0]["start"], "end": buf[-1]["end"]})
    return phrases


def write_ass_captions(
    words: list[dict[str, Any]],
    dest: Path,
    style: str = "clean_sans",
    width: int = 480,
    height: int = 832,
) -> Path:
    # Scale strictly against the smaller normalized axis so narrow 9:16 frames never clip horizontally.
    scale = max(0.5, min(float(width) / 480.0, float(height) / 832.0))
    style_specs = {
        "minimal_serif": {
            "font": "DejaVu Serif",
            "size": round(22 * scale),
            "primary": "&H00FAF6EE",
            "outline_color": "&HC0000000",
            "bold": 1,
            "outline": round(2.4 * scale, 1),
            "shadow": round(1.5 * scale, 1),
            "margin_v": round(155 * scale),
            "upper": False,
            "fade": r"{\fad(80,80)}",
        },
        "clean_sans": {
            "font": "DejaVu Sans",
            "size": round(23 * scale),
            "primary": "&H00FFFFFF",
            "outline_color": "&HC0000000",
            "bold": 1,
            "outline": round(2.4 * scale, 1),
            "shadow": round(1.5 * scale, 1),
            "margin_v": round(155 * scale),
            "upper": False,
            "fade": r"{\fad(80,80)}",
        },
        "bold_kinetic": {
            "font": "DejaVu Sans",
            "size": round(26 * scale),
            "primary": "&H0038D9FF",
            "outline_color": "&H00000000",
            "bold": 1,
            "outline": round(2.8 * scale, 1),
            "shadow": round(1.5 * scale, 1),
            "margin_v": round(165 * scale),
            "upper": True,
            "fade": r"{\fad(60,60)}",
        },
    }
    spec = style_specs.get(style) or style_specs["clean_sans"]
    margin_lr = round(48 * scale)
    phrases = _group_phrases(words, max_words=3 if style == "bold_kinetic" else 4, max_chars=18 if style == "bold_kinetic" else 21)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {int(width)}",
        f"PlayResY: {int(height)}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: Default,{spec['font']},{spec['size']},{spec['primary']},&H000000FF,"
            f"{spec['outline_color']},&H64000000,{spec['bold']},0,0,0,100,100,0.4,0,1,"
            f"{spec['outline']},{spec['shadow']},2,{margin_lr},{margin_lr},{spec['margin_v']},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for phrase in phrases:
        text = phrase["text"].replace("{", "").replace("}", "").replace("\n", " ")
        if spec["upper"]:
            text = text.upper()
        start = _ass_time(phrase["start"])
        end = _ass_time(max(phrase["start"] + 0.35, phrase["end"]))
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{spec['fade']}{text}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def concat_seamless_clips(
    clips: list[Path],
    dest: Path,
    drop_first_frame_flags: list[bool] | None = None,
    fps: int | None = None,
) -> Path:
    """Concatenate clips while optionally dropping duplicated frame 0 on continuation segments."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not clips:
        raise RuntimeError("ffmpeg and at least one clip are required.")
    flags = drop_first_frame_flags or [False] * len(clips)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.parent / "_seamless_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        prepared: list[Path] = []
        for idx, clip in enumerate(clips):
            out_clip = tmp_dir / f"seg_{idx:02d}.mp4"
            vf_parts = []
            if idx < len(flags) and flags[idx]:
                # Drop frame 0 (duplicate of prior clip's final PNG frame) cleanly.
                vf_parts.append("select='gte(n,1)',setpts=PTS-STARTPTS")
            if fps:
                vf_parts.append(f"fps={int(fps)}")
            cmd = [ffmpeg, "-y", "-i", str(clip)]
            if vf_parts:
                cmd.extend(["-vf", ",".join(vf_parts)])
            cmd.extend(["-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", str(out_clip)])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
            if res.returncode != 0 or not out_clip.is_file():
                raise RuntimeError(f"Failed preparing seamless segment {clip.name}: {res.stderr[-300:]}")
            prepared.append(out_clip)
        list_file = tmp_dir / "list.txt"
        list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in prepared) + "\n", encoding="utf-8")
        res = subprocess.run(
            [
                ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(dest),
            ],
            capture_output=True, text=True, timeout=180, check=False,
        )
        if res.returncode != 0 or not dest.is_file():
            raise RuntimeError(f"Seamless concat failed: {res.stderr[-300:]}")
        return dest
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def generate_ambient_bed(dest: Path, duration_s: float, kind: str = "rain_night") -> Path | None:
    """Create a subtle, 100% original procedural ambient audio bed via ffmpeg (zero copyright risk)."""
    clean_kind = (kind or "").strip().lower()
    if clean_kind in {"", "none", "off"}:
        return None
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_s) + 0.5)
    fade_out_st = max(0.0, dur - 1.5)
    if clean_kind == "rain_warm_pad":
        filter_str = (
            f"anoisesrc=c=pink:r=48000:d={dur:.2f}:a=0.10,lowpass=f=1800,highpass=f=220[rain];"
            f"sine=f=110:r=48000:d={dur:.2f},volume=0.025[d1];"
            f"sine=f=164.81:r=48000:d={dur:.2f},volume=0.015[d2];"
            f"[rain][d1][d2]amix=inputs=3:normalize=0,afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_st:.2f}:d=1.5"
        )
    elif clean_kind == "nature_wind":
        filter_str = (
            f"anoisesrc=c=brown:r=48000:d={dur:.2f}:a=0.16,lowpass=f=700,highpass=f=80[surf];"
            f"anoisesrc=c=pink:r=48000:d={dur:.2f}:a=0.05,bandpass=f=900:width_type=h:w=700[breeze];"
            f"sine=f=98.0:r=48000:d={dur:.2f},volume=0.018[warm];"
            f"[surf][breeze][warm]amix=inputs=3:normalize=0,afade=t=in:st=0:d=1.5,afade=t=out:st={fade_out_st:.2f}:d=1.8"
        )
    elif clean_kind == "space_drone":
        filter_str = (
            f"sine=f=55.0:r=48000:d={dur:.2f},volume=0.055[sub];"
            f"sine=f=82.41:r=48000:d={dur:.2f},volume=0.030[fifth];"
            f"sine=f=110.0:r=48000:d={dur:.2f},volume=0.018[oct];"
            f"anoisesrc=c=brown:r=48000:d={dur:.2f}:a=0.06,lowpass=f=320[air];"
            f"[sub][fifth][oct][air]amix=inputs=4:normalize=0,afade=t=in:st=0:d=1.8,afade=t=out:st={fade_out_st:.2f}:d=2.0"
        )
    else:
        filter_str = (
            f"anoisesrc=c=pink:r=48000:d={dur:.2f}:a=0.12,lowpass=f=2200,highpass=f=250[rain];"
            f"sine=f=65.41:r=48000:d={dur:.2f},volume=0.028[hum];"
            f"[rain][hum]amix=inputs=2:normalize=0,afade=t=in:st=0:d=0.8,afade=t=out:st={max(0.0, dur-1.2):.2f}:d=1.2"
        )
    res = subprocess.run(
        [ffmpeg, "-y", "-f", "lavfi", "-i", filter_str, "-ar", "48000", "-ac", "2", str(dest)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 1000:
        return dest
    return None


def assemble_final_video(
    out_dir: Path,
    clips: list[Path],
    caption_style: str = "",
    music_mood: str = "",
    width: int | None = None,
    height: int | None = None,
    target_fps: int | None = None,
    drop_first_frame_flags: list[bool] | None = None,
    ambience_kind: str = "auto",
) -> dict[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not clips:
        return {}

    if not width or not height:
        probed = _ffprobe_size(clips[0])
        if probed:
            width, height = probed
        else:
            width, height = 704, 1280

    video_dir = out_dir / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    vo_path = audio_dir / "voiceover.wav"
    ass_path = audio_dir / "captions.ass"

    pkg, scenes = _load_package_and_scenes(out_dir)
    audio_cfg = ((pkg.get("creative_bible") or {}).get("audio") or {})
    chosen_style = caption_style or str(audio_cfg.get("caption_style") or "clean_sans")
    chosen_mood = music_mood or str(audio_cfg.get("music_mood") or "")

    # Fit each clip cleanly to its scene's target duration (never freeze-pad in video-first mode unless needed).
    fitted_dir = video_dir / "_fitted"
    if fitted_dir.exists():
        shutil.rmtree(fitted_dir)
    fitted_dir.mkdir(parents=True, exist_ok=True)

    fitted: list[Path] = []
    for idx, clip in enumerate(clips):
        scene_dur = float(scenes[idx].get("duration_seconds") or 0.0) if idx < len(scenes) else 0.0
        clip_dur = _ffprobe_duration(clip)
        dest = fitted_dir / f"fit_{idx + 1:02d}.mp4"
        vf_parts = []
        if drop_first_frame_flags and idx < len(drop_first_frame_flags) and drop_first_frame_flags[idx]:
            vf_parts.append("select='gte(n,1)',setpts=PTS-STARTPTS")
        vf_parts.append(f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1")
        if target_fps:
            vf_parts.append(f"fps={int(target_fps)}")
        vf = ",".join(vf_parts)
        if scene_dur > 0 and vo_path.is_file():
            # Video-first: do NOT artificially freeze-pad when clip is already within tolerance.
            cmd = [
                ffmpeg, "-y", "-i", str(clip),
                "-t", f"{max(clip_dur, scene_dur):.3f}" if clip_dur > 0 and abs(clip_dur - scene_dur) <= 0.15 else f"{scene_dur:.3f}",
                "-vf", vf,
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                str(dest),
            ]
        else:
            cmd = [
                ffmpeg, "-y", "-i", str(clip),
                "-vf", vf,
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                str(dest),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
        if res.returncode == 0 and dest.is_file():
            fitted.append(dest)
        else:
            fitted.append(clip)

    list_file = video_dir / "concat.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in fitted) + "\n", encoding="utf-8")

    silent_concat = video_dir / "_silent.mp4"
    res = subprocess.run(
        [
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(silent_concat),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode != 0 or not silent_concat.is_file():
        logger.warning("ffmpeg concat failed: %s", res.stderr[-500:])
        return {}

    clean_out = video_dir / "final_clean.mp4"
    music = pick_music_track(chosen_mood)
    bg_path: Path | None = music
    if bg_path is None and ambience_kind != "none":
        kind = ambience_kind
        if not kind or kind == "auto":
            topic_low = str((pkg.get("topic") or "") + " " + (chosen_mood or "")).lower()
            if any(k in topic_low for k in ("space", "cosmos", "galaxy", "nebula", "star", "orbit", "planet", "universe")):
                kind = "space_drone"
            elif any(k in topic_low for k in ("nature", "earth", "ocean", "forest", "mountain", "wildlife", "dawn", "volcan", "glacier")):
                kind = "nature_wind"
            elif any(k in topic_low for k in ("roman", "love", "tender", "piano", "quiet", "warm")):
                kind = "rain_warm_pad"
            else:
                kind = "rain_night"
        total_clip_dur = sum(_ffprobe_duration(c) for c in fitted) or 10.0
        bg_path = generate_ambient_bed(audio_dir / "ambience.wav", total_clip_dur, kind=kind)

    if vo_path.is_file() and bg_path and bg_path.is_file():
        # Mix voiceover + ducked stereo ambience/music (asplit=2 + matching fltp stereo + normalize=0 to avoid silent failures & -6 dB drop).
        bg_inputs = ["-stream_loop", "-1", "-i", str(bg_path)] if music is not None else ["-i", str(bg_path)]
        cmd = [
            ffmpeg, "-y",
            "-i", str(silent_concat),
            "-i", str(vo_path),
            *bg_inputs,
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
            ffmpeg, "-y",
            "-i", str(silent_concat),
            "-i", str(vo_path),
            "-filter_complex",
            "[1:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest", "-movflags", "+faststart",
            str(clean_out),
        ]
    else:
        cmd = [
            ffmpeg, "-y", "-i", str(silent_concat),
            "-c:v", "copy", "-movflags", "+faststart",
            str(clean_out),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if res.returncode != 0 or not clean_out.is_file():
        raise RuntimeError(f"Audio mux failed for {clean_out.name}: {res.stderr[-500:]}")

    final_out = video_dir / "final.mp4"
    if vo_path.is_file():
        if not ass_path.is_file():
            write_ass_captions(transcribe_words(vo_path, scenes), ass_path, style=chosen_style, width=width, height=height)
        escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", r"\:")
        burn = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(clean_out),
                "-vf", f"subtitles='{escaped_ass}'",
                "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(final_out),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if burn.returncode != 0 or not final_out.is_file():
            raise RuntimeError(f"Subtitle burn failed for {final_out.name}: {burn.stderr[-500:]}")
    else:
        shutil.copy2(clean_out, final_out)

    shutil.rmtree(fitted_dir, ignore_errors=True)
    silent_concat.unlink(missing_ok=True)
    return {
        "final_video": final_out.name,
        "final_clean": clean_out.name,
        "voiceover": vo_path.name if vo_path.is_file() else "",
        "captions": ass_path.name if ass_path.is_file() else "",
    }
