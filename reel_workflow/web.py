from __future__ import annotations

import json
import logging
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from reel_workflow import audio_mix
from reel_workflow.env import load_env
from reel_workflow.graph import graph
from reel_workflow.kaggle_video import kaggle_config, read_video_status, start_kaggle_video
from reel_workflow.llm import api_key
from reel_workflow.modal_video import generate_modal_keyframes, modal_config, start_modal_video
from reel_workflow.schemas import CreativeBible
from reel_workflow.package import slugify
from reel_workflow.runner import iter_workflow, next_node

load_env()

logger = logging.getLogger("reel_workflow")

STATIC_DIR = Path(__file__).resolve().parent / "static"
ROOT = Path(__file__).resolve().parent.parent
VERIFY_SCRIPT = Path(__file__).resolve().parent / "verify_identity.mjs"

RUN_LIMIT = 6
GLOBAL_RUN_LIMIT = 20
RUN_WINDOW_SECONDS = 15 * 60
VISITOR_COOKIE = "shorts_visitor"
VISITOR_COOKIE_RE = re.compile(r"^[0-9a-f]{32}$")
OUTPUT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
STILL_NAME_RE = re.compile(r"^(master_anchor\.jpg|scene-\d{2,}\.png)$")
VIDEO_NAME_RE = re.compile(r"^(final|final_clean|scene_\d{2,}(?:_cm|_vsr|_24fps)?)\.mp4$")
AUDIO_NAME_RE = re.compile(r"^(voiceover\.wav|ambience\.wav|captions\.ass|scene_\d{2,}\.wav)$")
TOPIC_LIMIT = 8000
FIELD_LIMIT = 500

app = FastAPI(title="wan2.2-lab")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    message = "The workflow could not read that request."
    for item in exc.errors():
        loc = item.get("loc") or ()
        if "topic" in loc and item.get("type") == "string_too_long":
            message = f"Keep the topic under {TOPIC_LIMIT} characters."
            break
        if item.get("msg"):
            message = str(item["msg"])
            break
    return JSONResponse({"error": message}, status_code=422)

_run_lock = threading.Lock()
_run_times: dict[str, deque[float]] = defaultdict(deque)
_global_runs: deque[float] = deque()
_active_run = False
_runs: dict[str, dict] = {}
_runs_lock = threading.Lock()


class RunRequest(BaseModel):
    planner: Literal["grok", "modal_fiction"] = "grok"
    topic: str = Field(min_length=1, max_length=TOPIC_LIMIT)
    workflow_name: str = Field(default="", max_length=80)
    subject: str = Field(default="", max_length=FIELD_LIMIT)
    action: str = Field(default="", max_length=FIELD_LIMIT)
    setting: str = Field(default="", max_length=FIELD_LIMIT)
    shot_type: str = Field(default="", max_length=FIELD_LIMIT)
    camera_move: str = Field(default="", max_length=FIELD_LIMIT)
    lighting: str = Field(default="", max_length=FIELD_LIMIT)
    style: str = Field(default="", max_length=FIELD_LIMIT)
    avoid: str = Field(default="", max_length=FIELD_LIMIT)
    duration_seconds: int = Field(default=40, ge=15, le=120)
    generate_images: bool = False


class ResumeRequest(BaseModel):
    state: dict = Field(default_factory=dict)
    last_node: str = Field(default="", max_length=40)


class ClipReview(BaseModel):
    take: str = Field(max_length=64)
    decision: Literal["approved", "revise"]
    note: str = Field(default="", max_length=1200)


def _take_version(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_mtime_ns}-{stat.st_size}"


@app.post("/api/output/{slug}/review/{number}")
def review_clip(slug: str, number: int, payload: ClipReview, request: Request):
    _, error = _guard(request)
    if error:
        return error
    if not OUTPUT_SLUG_RE.fullmatch(slug) or not 1 <= number <= 999:
        return JSONResponse({"error": "Unknown shot."}, status_code=404)
    out_dir = ROOT / "output" / slug
    clip = out_dir / "video" / f"scene_{number:02d}.mp4"
    if not clip.is_file() or payload.take != _take_version(clip):
        return JSONResponse({"error": "This take changed. Refresh and review the current clip."}, status_code=409)
    if payload.decision == "revise" and not payload.note.strip():
        return JSONResponse({"error": "Describe the change to make in this shot."}, status_code=422)
    reviews = out_dir / "reviews"
    reviews.mkdir(exist_ok=True)
    target = reviews / f"{clip.stem}-{payload.take}.json"
    temp = target.with_suffix(f".{secrets.token_hex(6)}.tmp")
    temp.write_text(payload.model_dump_json(), encoding="utf-8")
    temp.replace(target)
    return payload.model_dump()


class VideoRequest(BaseModel):
    provider: str = Field(default="modal", pattern="^(kaggle|modal)$")
    profile: str = Field(default="h100_a14b_fast", pattern="^(h100_a14b_fast|h100_a14b_20step|a100_a14b|l4_5b)$")
    mode: str = Field(default="i2v", pattern="^(i2v|t2v)$")
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    upscale: bool = True
    rife: bool = True
    colormatch: bool = True
    ambience: str = Field(default="auto", pattern="^(auto|rain_night|rain_warm_pad|nature_wind|space_drone|none)$")
    chain: bool = False
    only_scene: int | None = Field(default=None, ge=1, le=50)


class AudioRequest(BaseModel):
    tts_provider: Literal["qwen3_tts", "kokoro"] = "qwen3_tts"
    voice_id: str = Field(default="", max_length=40)
    speaking_speed: float | None = Field(default=None, ge=0.75, le=1.35)
    ambience: str = Field(default="auto", pattern="^(auto|rain_night|rain_warm_pad|nature_wind|space_drone|none)$")


class KeyframeRequest(BaseModel):
    only_scene: int | None = Field(default=None, ge=1, le=50)
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    i2v_only: bool = True


class BibleUpdateRequest(BaseModel):
    creative_bible: dict = Field(default_factory=dict)


def _same_origin(request: Request) -> bool:
    site = request.headers.get("sec-fetch-site")
    if site in {"same-origin", "none"}:
        return True
    if site:
        return False
    origin = (request.headers.get("origin") or "").strip()
    return bool(origin) and origin.lower() != "null"


def _published() -> bool:
    return bool((os.environ.get("CURSOR_APP_ID") or "").strip() or (os.environ.get("VERCEL") or "").strip())


def _identity(request: Request) -> dict | None:
    headers = {key.lower(): value for key, value in request.headers.items()}
    try:
        completed = subprocess.run(
            ["node", str(VERIFY_SCRIPT)],
            input=json.dumps(headers),
            capture_output=True,
            text=True,
            timeout=10,
            cwd=ROOT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout:
        return None
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _caller(request: Request) -> tuple[str, str | None] | None:
    """Return the caller id, plus a new visitor cookie when a public visitor needs one.

    Local runs use the simulated viewer. A published public app receives no
    person identity, so those visitors are rate-limited by a cookie the server sets.
    """
    identity = _identity(request)
    if identity and identity.get("verified") and identity.get("sub"):
        return str(identity["sub"]), None
    if not _published():
        return None
    cookie = request.cookies.get(VISITOR_COOKIE, "")
    if VISITOR_COOKIE_RE.fullmatch(cookie):
        return f"public:{cookie}", None
    fresh = secrets.token_hex(16)
    return f"public:{fresh}", fresh


def _allow_run(viewer_id: str) -> tuple[int, str] | None:
    now = time.time()
    with _run_lock:
        while _global_runs and now - _global_runs[0] > RUN_WINDOW_SECONDS:
            _global_runs.popleft()
        if len(_global_runs) >= GLOBAL_RUN_LIMIT:
            return 429, "The workflow has reached its run limit. Try again later."
        recent = _run_times[viewer_id]
        while recent and now - recent[0] > RUN_WINDOW_SECONDS:
            recent.popleft()
        if len(recent) >= RUN_LIMIT:
            return 429, "Too many runs. Wait a few minutes and try again."
        global _active_run
        if _active_run:
            return 429, "A run is already in progress. Wait for it to finish."
        _active_run = True
        recent.append(now)
        _global_runs.append(now)
    return None


def _release_run() -> None:
    global _active_run
    with _run_lock:
        _active_run = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "grok": bool(api_key()),
        "kaggle": kaggle_config()["available"],
        "modal": modal_config()["available"],
        "audio": audio_mix.audio_tools_available(),
        "voices": audio_mix.SUPPORTED_VOICES,
    }


def _run_payload(run: dict) -> dict:
    return {
        "id": run["id"],
        "status": run["status"],
        "last_node": run.get("last_node") or "",
        "control": run.get("control") or "",
        "error": run.get("error") or "",
        "state": _public_state(run.get("state") or {}),
    }


def _get_run(run_id: str) -> dict | None:
    with _runs_lock:
        run = _runs.get(run_id)
        return dict(run) if run else None


def _start_worker(run_id: str, start: str) -> None:
    def worker() -> None:
        try:
            run = _get_run(run_id)
            if not run:
                return
            state = dict(run.get("state") or {})
            for node, current in iter_workflow(
                state,
                start=start,
                should_pause=lambda: bool((_get_run(run_id) or {}).get("control")),
            ):
                with _runs_lock:
                    live = _runs.get(run_id)
                    if not live:
                        return
                    live["state"] = current
                    live["last_node"] = node
                    live["status"] = "running"
            with _runs_lock:
                live = _runs.get(run_id)
                if not live:
                    return
                control = live.get("control") or ""
                if control == "pause":
                    live["status"] = "paused"
                elif control == "stop":
                    live["status"] = "stopped"
                elif control == "cancel":
                    live["status"] = "cancelled"
                elif live.get("last_node") == "package":
                    live["status"] = live.get("state", {}).get("status") or "awaiting_review"
                else:
                    live["status"] = "paused"
                live["control"] = ""
        except Exception:
            logger.exception("Workflow run failed")
            with _runs_lock:
                live = _runs.get(run_id)
                if live:
                    live["status"] = "error"
                    live["error"] = "The workflow failed."
                    live["control"] = ""
        finally:
            _release_run()

    threading.Thread(target=worker, daemon=True).start()


def _guard(request: Request):
    if not _same_origin(request):
        return None, JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    caller = _caller(request)
    if caller is None:
        return None, JSONResponse({"error": "Sign in to run the workflow."}, status_code=401)
    return caller, None


@app.post("/api/runs")
def start_run(payload: RunRequest, request: Request):
    caller, error = _guard(request)
    if error:
        return error
    viewer_id, new_cookie = caller
    blocked = _allow_run(viewer_id)
    if blocked:
        status, message = blocked
        return JSONResponse({"error": message}, status_code=status)

    run_id = secrets.token_hex(8)
    state = {
        "topic": payload.topic.strip(),
        "planner": payload.planner,
        "workflow_name": payload.workflow_name.strip(),
        "subject": payload.subject.strip(),
        "action": payload.action.strip(),
        "setting": payload.setting.strip(),
        "shot_type": payload.shot_type.strip(),
        "camera_move": payload.camera_move.strip(),
        "lighting": payload.lighting.strip(),
        "style": payload.style.strip(),
        "avoid": payload.avoid.strip(),
        "duration_seconds": payload.duration_seconds,
        "generate_images": payload.generate_images,
        "offline": False,
        "output_dir": str(ROOT / "output" / f"{slugify(payload.topic)}-{run_id}"),
    }
    record = {
        "id": run_id,
        "status": "running",
        "last_node": "",
        "control": "",
        "error": "",
        "state": state,
    }
    with _runs_lock:
        _runs[run_id] = record
    _start_worker(run_id, "intake")
    response = JSONResponse(_run_payload(record))
    if new_cookie:
        response.set_cookie(
            VISITOR_COOKIE,
            new_cookie,
            max_age=60 * 60 * 24 * 30,
            httponly=True,
            secure=True,
            samesite="lax",
            path="/",
        )
    return response


@app.get("/api/runs/{run_id}")
def read_run(run_id: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    run = _get_run(run_id)
    if not run:
        return JSONResponse({"error": "That workflow is not on the server anymore."}, status_code=404)
    return _run_payload(run)


@app.get("/api/output/{slug}/stills/{filename}")
def read_still(slug: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug) or not STILL_NAME_RE.match(filename):
        return JSONResponse({"error": "Still not found."}, status_code=404)
    output_root = (ROOT / "output").resolve()
    target = (output_root / slug / "stills" / filename).resolve()
    if output_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Still not found."}, status_code=404)
    with target.open("rb") as handle:
        head = handle.read(3)
    media_type = "image/jpeg" if head == b"\xff\xd8\xff" else "image/png"
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.get("/api/output/{slug}/video")
def get_video_status(slug: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    data = read_video_status(slug)
    data["modal_available"] = modal_config()["available"]
    out_dir = (ROOT / "output" / slug).resolve()
    data["final_clean"] = "final_clean.mp4" if (out_dir / "video" / "final_clean.mp4").is_file() else ""
    data["takes"] = {}
    for clip in (out_dir / "video").glob("scene_*.mp4"):
        try:
            take = _take_version(clip)
            review = out_dir / "reviews" / f"{clip.stem}-{take}.json"
            data["takes"][clip.name] = {"version": take, "review": json.loads(review.read_text()) if review.exists() else {}}
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    data["has_master_anchor"] = (out_dir / "stills" / "master_anchor.jpg").is_file()
    data["has_voiceover"] = (out_dir / "audio" / "voiceover.wav").is_file()
    data["has_captions"] = (out_dir / "audio" / "captions.ass").is_file()
    return data


@app.post("/api/output/{slug}/video")
def trigger_video(slug: str, payload: VideoRequest, request: Request):
    _caller_info, error = _guard(request)
    if error:
        return error
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    if payload.provider == "modal":
        status_code, body = start_modal_video(
            slug,
            mode=payload.mode,
            profile=payload.profile,
            chain=payload.chain,
            only_scene=payload.only_scene,
            aspect_ratio=payload.aspect_ratio,
            upscale=payload.upscale,
            rife=payload.rife,
            colormatch=payload.colormatch,
            ambience=payload.ambience,
        )
    else:
        status_code, body = start_kaggle_video(slug, mode=payload.mode)
        body["modal_available"] = modal_config()["available"]
    return JSONResponse(body, status_code=status_code)


@app.get("/api/output/{slug}/video/{filename}")
def read_video_file(slug: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug) or not VIDEO_NAME_RE.match(filename):
        return JSONResponse({"error": "Video not found."}, status_code=404)
    output_root = (ROOT / "output").resolve()
    target = (output_root / slug / "video" / filename).resolve()
    if output_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Video not found."}, status_code=404)
    return FileResponse(target, media_type="video/mp4", headers={"Cache-Control": "no-store"})


@app.get("/api/output/{slug}/audio")
def get_audio_info(slug: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    out_dir = (ROOT / "output" / slug).resolve()
    audio_dir = out_dir / "audio"
    vo = audio_dir / "voiceover.wav"
    ass = audio_dir / "captions.ass"
    return {
        "has_voiceover": vo.is_file(),
        "voiceover": vo.name if vo.is_file() else "",
        "has_captions": ass.is_file(),
        "captions": ass.name if ass.is_file() else "",
        "tools": audio_mix.audio_tools_available(),
        "voices": audio_mix.SUPPORTED_VOICES,
    }


@app.post("/api/output/{slug}/audio")
def trigger_audio(slug: str, payload: AudioRequest, request: Request):
    _caller_info, error = _guard(request)
    if error:
        return error
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    out_dir = (ROOT / "output" / slug).resolve()
    if not (out_dir / "package.json").is_file() and not (out_dir / "scenes.json").is_file():
        return JSONResponse({"error": "Finish the workflow package before generating voiceover."}, status_code=404)
    try:
        # Persist selected Qwen3-TTS speaker (Ryan/Serena) or Kokoro voice before synthesis.
        pkg_path = out_dir / "package.json"
        if payload.tts_provider == "qwen3_tts" and payload.voice_id in {"Ryan", "Serena", "Aiden"} and pkg_path.is_file():
            pkg_data = json.loads(pkg_path.read_text(encoding="utf-8"))
            bible = pkg_data.get("creative_bible") or {}
            audio_cfg = bible.get("audio") or {}
            audio_cfg["qwen_speaker"] = payload.voice_id
            audio_cfg["tts_provider"] = "qwen3_tts"
            bible["audio"] = audio_cfg
            pkg_data["creative_bible"] = bible
            pkg_path.write_text(json.dumps(pkg_data, indent=2) + "\n", encoding="utf-8")
        result = audio_mix.synthesize_voiceover(
            out_dir,
            voice_id=payload.voice_id,
            speaking_speed=payload.speaking_speed,
            tts_provider=payload.tts_provider,
            video_first=True,
        )
        # Re-assemble final.mp4 immediately if video clips already exist.
        video_dir = out_dir / "video"
        clips_24 = sorted(p for p in video_dir.glob("scene_*_24fps.mp4") if p.is_file()) if video_dir.is_dir() else []
        clips = clips_24 or (
            sorted(
                p for p in video_dir.glob("scene_*.mp4")
                if p.is_file() and "_cm" not in p.stem and "_vsr" not in p.stem and "_24fps" not in p.stem
            )
            if video_dir.is_dir()
            else []
        )
        if clips:
            result["assembled"] = audio_mix.assemble_final_video(
                out_dir,
                clips,
                ambience_kind=payload.ambience,
            )
        return result
    except Exception as exc:
        logger.exception("Voiceover synthesis failed for %s", slug)
        return JSONResponse({"error": f"Voiceover failed: {exc}"}, status_code=500)


@app.get("/api/output/{slug}/audio/{filename}")
def read_audio_file(slug: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug) or not AUDIO_NAME_RE.match(filename):
        return JSONResponse({"error": "Audio file not found."}, status_code=404)
    output_root = (ROOT / "output").resolve()
    target = (output_root / slug / "audio" / filename).resolve()
    if output_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Audio file not found."}, status_code=404)
    media_type = "text/plain; charset=utf-8" if filename.endswith(".ass") else "audio/wav"
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.post("/api/output/{slug}/keyframes")
def trigger_keyframes(slug: str, payload: KeyframeRequest, request: Request):
    _caller_info, error = _guard(request)
    if error:
        return error
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    status_code, body = generate_modal_keyframes(
        slug,
        only_scene=payload.only_scene,
        aspect_ratio=payload.aspect_ratio,
        i2v_only=payload.i2v_only,
    )
    return JSONResponse(body, status_code=status_code)


@app.put("/api/output/{slug}/bible")
def save_bible(slug: str, payload: BibleUpdateRequest, request: Request):
    _caller_info, error = _guard(request)
    if error:
        return error
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    out_dir = (ROOT / "output" / slug).resolve()
    pkg_path = out_dir / "package.json"
    if not pkg_path.is_file():
        return JSONResponse({"error": "Package not found."}, status_code=404)
    try:
        validated = CreativeBible.model_validate(payload.creative_bible)
    except Exception as exc:
        return JSONResponse({"error": f"Invalid Creative Bible JSON: {exc}"}, status_code=422)
    bible_dict = validated.model_dump()
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    pkg["creative_bible"] = bible_dict
    pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "creative_bible.json").write_text(json.dumps(bible_dict, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "creative_bible": bible_dict}


BENCHMARK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@app.get("/api/benchmarks")
def list_benchmarks(request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    bench_root = (ROOT / "output" / "benchmarks").resolve()
    if not bench_root.is_dir():
        return {"items": []}
    registry: dict[str, dict] = {}
    reg_file = bench_root / "registry.json"
    if reg_file.is_file():
        try:
            for row in json.loads(reg_file.read_text(encoding="utf-8")):
                if isinstance(row, dict) and row.get("run_id"):
                    registry[str(row["run_id"])] = row
        except Exception:
            pass
    items = []
    for child in sorted(bench_root.iterdir(), reverse=True):
        if not child.is_dir() or not BENCHMARK_ID_RE.match(child.name) or child.name.startswith("_"):
            continue
        vid_dir = child / "video"
        aud_dir = child / "audio"
        stills_dir = child / "stills"
        has_final = (vid_dir / "final.mp4").is_file()
        has_clean = (vid_dir / "final_clean.mp4").is_file()
        raw_mp4 = sorted(vid_dir.glob("*.mp4")) if vid_dir.is_dir() else []
        if not raw_mp4:
            raw_mp4 = sorted(child.glob("*.mp4"))
        if not has_final and not has_clean and not raw_mp4:
            continue
        reg = registry.get(child.name) or {}
        measured = reg.get("measured") or {}
        review = reg.get("subjective_review") or {}
        items.append(
            {
                "run_id": child.name,
                "story_id": reg.get("story_id") or child.name,
                "model_profile": reg.get("model_profile") or "",
                "timestamp": reg.get("timestamp") or "",
                "has_final": has_final,
                "has_clean": has_clean,
                "has_voiceover": (aud_dir / "voiceover.wav").is_file(),
                "has_captions": (aud_dir / "captions.ass").is_file(),
                "has_package": (child / "package.json").is_file() or (child / "scenes.json").is_file(),
                "has_stills": stills_dir.is_dir() and any(stills_dir.glob("*.png")),
                "width": measured.get("final_width"),
                "height": measured.get("final_height"),
                "fps": measured.get("final_fps"),
                "duration_seconds": measured.get("final_duration_seconds"),
                "est_total_cost_usd": measured.get("est_total_cost_usd"),
                "avg_motion_delta": measured.get("avg_motion_delta"),
                "score": review.get("overall_weighted"),
                "approved": review.get("approved"),
                "findings": review.get("findings") or [],
                "preview_file": "final.mp4" if has_final else ("final_clean.mp4" if has_clean else ""),
                "root_mp4": raw_mp4[0].name if (not has_final and not has_clean and raw_mp4) else "",
            }
        )
    # Sort approved/scored runs first, then newest timestamp/name.
    items.sort(key=lambda r: (1 if r.get("score") is not None else 0, r.get("score") or 0, r.get("timestamp") or r["run_id"]), reverse=True)
    return {"items": items}


@app.get("/api/benchmarks/{run_id}/package")
def get_benchmark_package(run_id: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not BENCHMARK_ID_RE.match(run_id):
        return JSONResponse({"error": "Benchmark not found."}, status_code=404)
    bench_root = (ROOT / "output" / "benchmarks").resolve()
    run_dir = (bench_root / run_id).resolve()
    if bench_root not in run_dir.parents or not run_dir.is_dir():
        return JSONResponse({"error": "Benchmark not found."}, status_code=404)
    pkg: dict = {}
    if (run_dir / "package.json").is_file():
        pkg = json.loads((run_dir / "package.json").read_text(encoding="utf-8"))
    elif (run_dir / "scenes.json").is_file():
        pkg = {"scenes": json.loads((run_dir / "scenes.json").read_text(encoding="utf-8"))}
    if (run_dir / "creative_bible.json").is_file() and not pkg.get("creative_bible"):
        pkg["creative_bible"] = json.loads((run_dir / "creative_bible.json").read_text(encoding="utf-8"))
    pkg["benchmark_run_id"] = run_id
    pkg["stills"] = sorted(p.name for p in (run_dir / "stills").glob("*.png")) if (run_dir / "stills").is_dir() else []
    vid_dir = run_dir / "video"
    aud_dir = run_dir / "audio"
    pkg["has_voiceover"] = (aud_dir / "voiceover.wav").is_file()
    pkg["has_captions"] = (aud_dir / "captions.ass").is_file()
    pkg["has_final"] = (vid_dir / "final.mp4").is_file()
    pkg["has_clean"] = (vid_dir / "final_clean.mp4").is_file()
    root_mp4 = sorted(run_dir.glob("*.mp4")) if not pkg["has_final"] and not pkg["has_clean"] else []
    pkg["preview_file"] = "final.mp4" if pkg["has_final"] else ("final_clean.mp4" if pkg["has_clean"] else (root_mp4[0].name if root_mp4 else ""))
    pkg["clips"] = sorted(p.name for p in vid_dir.glob("scene_*.mp4")) if vid_dir.is_dir() else []

    # Load benchmark registry metadata (measured metrics + subjective review).
    reg_file = bench_root / "registry.json"
    reg_entry: dict = {}
    if reg_file.is_file():
        try:
            for row in json.loads(reg_file.read_text(encoding="utf-8")):
                if isinstance(row, dict) and row.get("run_id") == run_id:
                    reg_entry = row
                    break
        except Exception:
            pass
    pkg["registry"] = reg_entry

    # Load full execution_log.jsonl cleanly (compact summaries so UI renders fast).
    logs: list[dict] = []
    nodes_done: list[str] = []
    log_file = run_dir / "execution_log.jsonl"
    if log_file.is_file():
        for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            stage = str(ev.get("stage") or "event")
            ts = str(ev.get("ts") or "")
            if stage.startswith("node:"):
                node_name = stage.split(":", 1)[1]
                if node_name not in nodes_done:
                    nodes_done.append(node_name)
                upd = ev.get("update") or {}
                summary = ", ".join(f"{k}" for k in upd.keys()) if isinstance(upd, dict) else ""
                if isinstance(upd, dict) and "scene_critic" in upd:
                    sc = upd["scene_critic"] or {}
                    fb = "; ".join(str(x) for x in (sc.get("feedback") or [])[:2])
                    summary = f"approved={sc.get('approved')} pacing={sc.get('pacing_score')} hook={sc.get('hook_score')} — {fb}"
                elif isinstance(upd, dict) and "script_critic" in upd:
                    sc = upd["script_critic"] or {}
                    summary = f"approved={sc.get('approved')} hook={sc.get('hook_score')} pacing={sc.get('pacing_score')}"
            elif stage == "clip_rendered":
                m = ev.get("metrics") or {}
                summary = f"{ev.get('id')} ({m.get('mode', '?')}, {m.get('width', '?')}x{m.get('height', '?')}, {m.get('elapsed_seconds', '?')}s, est=${m.get('est_gpu_cost_usd', '?')})"
                if "render_wan22" not in nodes_done:
                    nodes_done.append("render_wan22")
            elif stage == "clip_upscaled":
                m = ev.get("metrics") or {}
                summary = f"{ev.get('id')} FlashVSR ({m.get('elapsed_seconds', '?')}s, est=${m.get('est_gpu_cost_usd', '?')})"
                if "post_finish" not in nodes_done:
                    nodes_done.append("post_finish")
            elif stage == "clip_interpolated":
                m = ev.get("metrics") or {}
                summary = f"{ev.get('id')} RIFE 24fps ({m.get('elapsed_seconds', '?')}s, est=${m.get('est_gpu_cost_usd', '?')})"
            elif stage == "clip_colormatched":
                summary = f"{ev.get('id')} ColorMatch (seam Δ={ev.get('seam_delta_before')})"
            elif stage in {"keyframes_generated", "keyframes_reused"}:
                summary = f"{ev.get('count', 0)} keyframe(s)" + (f" ({ev.get('elapsed_s')}s, est=${ev.get('est_gpu_cost_usd')})" if ev.get("elapsed_s") else " reused")
                if "keyframes" not in nodes_done:
                    nodes_done.append("keyframes")
            elif stage == "tts_completed":
                res = ev.get("result") or {}
                summary = f"{res.get('tts_provider', 'tts')} {res.get('word_count', '?')}w ({res.get('duration_seconds', '?')}s, est=${ev.get('est_gpu_cost_usd', '?')})"
                if "tts" not in nodes_done:
                    nodes_done.append("tts")
            elif stage == "final_assembled":
                qa = (ev.get("qa") or {}).get("meta") or {}
                summary = f"final.mp4 ({qa.get('width', '?')}x{qa.get('height', '?')} @ {qa.get('r_frame_rate', '?')}, {qa.get('duration_seconds', '?')}s)"
                if "assemble" not in nodes_done:
                    nodes_done.append("assemble")
            else:
                detail = {k: v for k, v in ev.items() if k not in {"ts", "stage"}}
                summary = json.dumps(detail, ensure_ascii=False)[:240]
            logs.append({"ts": ts, "stage": stage, "summary": summary})
    pkg["logs"] = logs
    pkg["nodes_done"] = nodes_done
    return pkg


@app.get("/api/benchmarks/{run_id}/video/{filename}")
def get_benchmark_video(run_id: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not BENCHMARK_ID_RE.match(run_id) or not re.match(r"^[a-zA-Z0-9_.-]+\.mp4$", filename):
        return JSONResponse({"error": "Video not found."}, status_code=404)
    bench_root = (ROOT / "output" / "benchmarks").resolve()
    run_dir = (bench_root / run_id).resolve()
    target = (run_dir / "video" / filename).resolve()
    if not target.is_file():
        target = (run_dir / filename).resolve()
    if bench_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Video not found."}, status_code=404)
    return FileResponse(target, media_type="video/mp4", headers={"Cache-Control": "no-store"})


@app.get("/api/benchmarks/{run_id}/audio/{filename}")
def get_benchmark_audio(run_id: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not BENCHMARK_ID_RE.match(run_id) or not AUDIO_NAME_RE.match(filename):
        return JSONResponse({"error": "Audio file not found."}, status_code=404)
    bench_root = (ROOT / "output" / "benchmarks").resolve()
    target = (bench_root / run_id / "audio" / filename).resolve()
    if bench_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Audio file not found."}, status_code=404)
    media_type = "text/plain; charset=utf-8" if filename.endswith(".ass") else "audio/wav"
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.get("/api/benchmarks/{run_id}/stills/{filename}")
def get_benchmark_still(run_id: str, filename: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not BENCHMARK_ID_RE.match(run_id) or not STILL_NAME_RE.match(filename):
        return JSONResponse({"error": "Still not found."}, status_code=404)
    bench_root = (ROOT / "output" / "benchmarks").resolve()
    target = (bench_root / run_id / "stills" / filename).resolve()
    if bench_root not in target.parents or not target.is_file():
        return JSONResponse({"error": "Still not found."}, status_code=404)
    media_type = "image/jpeg" if filename.endswith(".jpg") else "image/png"
    return FileResponse(target, media_type=media_type, headers={"Cache-Control": "no-store"})


@app.get("/api/output/{slug}/package")
def read_saved_package(slug: str, request: Request):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    if not OUTPUT_SLUG_RE.match(slug):
        return JSONResponse({"error": "Workflow output not found."}, status_code=404)
    pkg_path = (ROOT / "output" / slug / "package.json").resolve()
    if not pkg_path.is_file():
        return JSONResponse({"error": "Package not found."}, status_code=404)
    return json.loads(pkg_path.read_text(encoding="utf-8"))


def _request_control(run_id: str, request: Request, control: str):
    if not _same_origin(request):
        return JSONResponse({"error": "Cross-site requests are refused."}, status_code=403)
    with _runs_lock:
        run = _runs.get(run_id)
        if not run:
            return JSONResponse({"error": "That workflow is not on the server anymore."}, status_code=404)
        if run["status"] != "running":
            return JSONResponse({"error": "That workflow is not running."}, status_code=409)
        run["control"] = control
        snapshot = dict(run)
    return _run_payload(snapshot)


@app.post("/api/runs/{run_id}/pause")
def pause_run(run_id: str, request: Request):
    return _request_control(run_id, request, "pause")


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str, request: Request):
    return _request_control(run_id, request, "stop")


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str, request: Request):
    return _request_control(run_id, request, "cancel")


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str, payload: ResumeRequest, request: Request):
    caller, error = _guard(request)
    if error:
        return error
    viewer_id, new_cookie = caller
    run = _get_run(run_id)
    if run is None:
        state = dict(payload.state or {})
        state["output_dir"] = str(ROOT / "output" / f"resume-{run_id}")
        state["offline"] = False
        run = {
            "id": run_id,
            "status": "stopped",
            "last_node": payload.last_node,
            "control": "",
            "error": "",
            "state": state,
        }
        with _runs_lock:
            _runs[run_id] = run
    if run["status"] not in {"paused", "stopped", "error"}:
        return JSONResponse({"error": "That workflow cannot resume from here."}, status_code=409)
    start = next_node(run.get("last_node") or "", run.get("state") or {})
    if not start:
        return JSONResponse({"error": "That workflow already finished."}, status_code=400)
    blocked = _allow_run(viewer_id)
    if blocked:
        status, message = blocked
        return JSONResponse({"error": message}, status_code=status)
    with _runs_lock:
        live = _runs[run_id]
        live["status"] = "running"
        live["control"] = ""
        live["error"] = ""
        snapshot = dict(live)
    _start_worker(run_id, start)
    response = JSONResponse(_run_payload(snapshot))
    if new_cookie:
        response.set_cookie(
            VISITOR_COOKIE,
            new_cookie,
            max_age=60 * 60 * 24 * 30,
            httponly=True,
            secure=True,
            samesite="lax",
            path="/",
        )
    return response


def _public_path(raw: str | None) -> str | None:
    if not raw:
        return None
    path = Path(raw)
    parts = path.parts
    if "output" in parts:
        return str(Path(*parts[parts.index("output") :]))
    return path.name


def _public_scenes(scenes: object) -> object:
    if not isinstance(scenes, dict):
        return scenes
    cleaned = dict(scenes)
    rows = []
    for scene in cleaned.get("scenes") or []:
        if not isinstance(scene, dict):
            rows.append(scene)
            continue
        row = dict(scene)
        if row.get("still_path"):
            row["still_path"] = Path(str(row["still_path"])).name
        rows.append(row)
    cleaned["scenes"] = rows
    return cleaned


def _public_errors(errors: object) -> list[str]:
    cleaned = []
    for item in errors or []:
        text = str(item)
        if " still failed:" in text:
            text = text.split(" still failed:", 1)[0] + " still failed."
        cleaned.append(text)
    return cleaned


def _public_state(state: dict) -> dict:
    return {
        "topic": state.get("topic"),
        "planner": state.get("planner", "grok"),
        "story": state.get("story"),
        "workflow_name": state.get("workflow_name"),
        "subject": state.get("subject"),
        "action": state.get("action"),
        "setting": state.get("setting"),
        "shot_type": state.get("shot_type"),
        "camera_move": state.get("camera_move"),
        "lighting": state.get("lighting"),
        "style": state.get("style"),
        "avoid": state.get("avoid"),
        "duration_seconds": state.get("duration_seconds"),
        "offline": state.get("offline"),
        "status": state.get("status"),
        "brief": state.get("brief"),
        "creative_bible": state.get("creative_bible"),
        "research": state.get("research"),
        "script": state.get("script"),
        "script_critic": state.get("script_critic"),
        "scenes": _public_scenes(state.get("scenes")),
        "scene_critic": state.get("scene_critic"),
        "revision_count": state.get("revision_count"),
        "scene_revision_count": state.get("scene_revision_count"),
        "output_dir": _public_path(state.get("output_dir")),
        "errors": _public_errors(state.get("errors")),
    }


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"
