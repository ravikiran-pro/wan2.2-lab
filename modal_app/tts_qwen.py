"""Modal serverless GPU worker for expressive voiceovers using Qwen3-TTS (Apache-2.0).

Supports:
  - VoiceDesign (Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign): create distinct voices from plain text descriptions.
  - CustomVoice (Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice): preset multilingual speakers + optional instruct tone.

Deploy:
    .venv/bin/modal deploy modal_app/tts_qwen.py
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any

import modal

APP_NAME = os.environ.get("MODAL_TTS_APP", "shorts-qwen-tts")
CACHE_VOLUME_NAME = "shorts-wan-cache"

GPU_RATE_PER_SEC = {
    "A100": 0.000747,
    "A10": 0.000275,
    "L4": 0.000206,
}

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "sox")
    .pip_install(
        "torch>=2.5.0",
        "torchaudio>=2.5.0",
        "qwen-tts",
        "soundfile",
        "numpy",
        "huggingface_hub",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _gpu_rate(gpu_name: str) -> float:
    upper = (gpu_name or "").upper()
    if "A100" in upper:
        return GPU_RATE_PER_SEC["A100"]
    if "A10" in upper:
        return GPU_RATE_PER_SEC["A10"]
    return GPU_RATE_PER_SEC["L4"]


def _wav_to_b64(samples: Any, sr: int) -> tuple[str, float]:
    import numpy as np
    import soundfile as sf

    arr = np.asarray(samples, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV")
    dur = round(len(arr) / float(sr), 3) if sr > 0 else 0.0
    return base64.b64encode(buf.getvalue()).decode("ascii"), dur


@app.function(
    image=image,
    gpu=["L4", "A10"],
    volumes={"/cache": hf_volume},
    timeout=900,
)
def synthesize_batch(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthesize a batch of lines via Qwen3-TTS-12Hz-1.7B-VoiceDesign or CustomVoice.

    Each item: {
      "id": "scene_01",
      "text": "...",
      "language": "English",
      "mode": "voice_design" | "custom_voice",
      "instruct": "Warm calm cinematic documentary narrator...",
      "speaker": "Ryan"  # only for custom_voice
    }
    """
    import gc

    import torch
    from qwen_tts import Qwen3TTSModel

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    design_items = [x for x in items if (x.get("mode") or "voice_design") == "voice_design"]
    custom_items = [x for x in items if (x.get("mode") or "voice_design") == "custom_voice"]

    results_by_id: dict[str, dict[str, Any]] = {}
    t_total = time.monotonic()

    try:
        if design_items:
            t0 = time.monotonic()
            model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            print(f"[qwen3-tts] Loading {model_id} on {gpu_name}…", flush=True)
            model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            load_s = round(time.monotonic() - t0, 2)
            for row in design_items:
                ts = time.monotonic()
                wavs, sr = model.generate_voice_design(
                    text=str(row["text"]),
                    language=str(row.get("language") or "English"),
                    instruct=str(row.get("instruct") or "Warm, clear cinematic documentary narrator, measured pacing."),
                )
                wav_b64, dur = _wav_to_b64(wavs[0], int(sr))
                el = round(time.monotonic() - ts, 2)
                results_by_id[str(row["id"])] = {
                    "id": str(row["id"]),
                    "wav_b64": wav_b64,
                    "sample_rate": int(sr),
                    "duration_seconds": dur,
                    "metrics": {
                        "model": model_id,
                        "gpu_name": gpu_name,
                        "load_seconds": load_s,
                        "elapsed_seconds": el,
                        "est_gpu_cost_usd": round(el * _gpu_rate(gpu_name), 5),
                    },
                }
                print(f"[qwen3-tts] {row['id']} done in {el:.2f}s (audio={dur:.2f}s)", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()

        if custom_items:
            t0 = time.monotonic()
            model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
            print(f"[qwen3-tts] Loading {model_id} on {gpu_name}…", flush=True)
            model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            load_s = round(time.monotonic() - t0, 2)
            for row in custom_items:
                ts = time.monotonic()
                wavs, sr = model.generate_custom_voice(
                    text=str(row["text"]),
                    language=str(row.get("language") or "English"),
                    speaker=str(row.get("speaker") or "Ryan"),
                    instruct=str(row.get("instruct") or ""),
                    # Deterministic sampling keeps prosody/timbre consistent across shots.
                )
                wav_b64, dur = _wav_to_b64(wavs[0], int(sr))
                el = round(time.monotonic() - ts, 2)
                results_by_id[str(row["id"])] = {
                    "id": str(row["id"]),
                    "wav_b64": wav_b64,
                    "sample_rate": int(sr),
                    "duration_seconds": dur,
                    "metrics": {
                        "model": model_id,
                        "gpu_name": gpu_name,
                        "load_seconds": load_s,
                        "elapsed_seconds": el,
                        "est_gpu_cost_usd": round(el * _gpu_rate(gpu_name), 5),
                    },
                }
                print(f"[qwen3-tts] {row['id']} done in {el:.2f}s (audio={dur:.2f}s)", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        hf_volume.commit()

    total_s = round(time.monotonic() - t_total, 2)
    print(f"[qwen3-tts] Batch complete ({len(results_by_id)} items) in {total_s:.2f}s", flush=True)
    return [results_by_id[str(x["id"])] for x in items if str(x["id"]) in results_by_id]
