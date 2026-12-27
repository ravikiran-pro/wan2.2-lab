"""Modal serverless GPU worker for Wan 2.2 video generation.

Primary profile (production / benchmarks):
  - a100_a14b: NVIDIA A100-80GB running Wan2.2-T2V-A14B / I2V-A14B / FLF2V-A14B
    with official Wan-Video/Wan2.2 defaults:
      - T2V-A14B: 40 steps, flow_shift=12.0, boundary=0.875, guidance_scale=4.0 / 3.0
      - I2V-A14B: 40 steps, flow_shift=5.0,  boundary=0.900, guidance_scale=3.5 / 3.5
      - Official shared_config.py negative prompt baseline

Legacy draft profile (ultra-cheap prototyping only — NOT representative of Wan 2.2 quality):
  - l4_5b: NVIDIA L4 / A10 running base Wan2.2-TI2V-5B-Diffusers.

Deploy once after running `modal setup`:
    .venv/bin/modal deploy modal_app/wan_video.py
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = os.environ.get("MODAL_VIDEO_APP", "shorts-wan-video")
CACHE_VOLUME_NAME = "shorts-wan-cache"

# Official Wan-Video/Wan2.2 wan/configs/shared_config.py default negative prompt.
OFFICIAL_NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

# Modal official per-second GPU rates (CPU/RAM billed separately).
GPU_RATE_PER_SEC = {
    "H100": 0.001192,
    "A100": 0.000747,
    "A10": 0.000275,
    "L4": 0.000206,
}

LIGHTX2V_REPO = "lightx2v/Wan2.2-Distill-Loras"
LIGHTX2V_FILES = {
    "t2v": (
        "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors",
        "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors",
    ),
    "i2v": (
        "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors",
        "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors",
    ),
}

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.5.0",
        "diffusers>=0.35.0",
        "transformers>=4.49.0",
        "accelerate>=1.3.0",
        "peft>=0.14.0",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "huggingface_hub",
        "pillow",
        "numpy",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def _align_dims(width: int, height: int, num_frames: int) -> tuple[int, int, int]:
    w = max(256, (int(width) // 32) * 32)
    h = max(256, (int(height) // 32) * 32)
    f = max(17, int(num_frames))
    if (f - 1) % 4 != 0:
        f = ((f - 1) // 4) * 4 + 1
    return w, h, f


def _decode_image(image_b64: str, width: int, height: int):
    from PIL import Image, ImageOps

    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw))
    # Prevent smartphone EXIF orientation inversion (Wan-Video/Wan2.2#415).
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _frame_to_pil(frame: Any, width: int, height: int):
    import numpy as np
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)


def _pil_to_png_b64(img: Any) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _merge_negative_prompt(custom_neg: str) -> str:
    custom = (custom_neg or "").strip()
    if not custom:
        return OFFICIAL_NEG_PROMPT
    if OFFICIAL_NEG_PROMPT[:10] in custom:
        return custom
    return f"{OFFICIAL_NEG_PROMPT}, {custom}"


def _gpu_rate(gpu_name: str) -> float:
    upper = (gpu_name or "").upper()
    if "H100" in upper:
        return GPU_RATE_PER_SEC["H100"]
    if "A100" in upper:
        return GPU_RATE_PER_SEC["A100"]
    if "A10" in upper:
        return GPU_RATE_PER_SEC["A10"]
    if "L4" in upper:
        return GPU_RATE_PER_SEC["L4"]
    return GPU_RATE_PER_SEC["A100"]


def _maybe_apply_lightx2v(pipe: Any, kind: str, lora_tier: str) -> str:
    """Optionally attach Apache-2.0 LightX2V dual-expert LoRAs with tuned high-noise strength."""
    tier = (lora_tier or "none").strip().lower()
    desired = "none" if tier in {"", "none", "gold", "base"} else f"{kind}:{tier}"
    current = getattr(pipe, "_wan22_lora_tag", "none")
    if current == desired:
        return getattr(pipe, "_wan22_lora_label", "none")
    if current != "none" and hasattr(pipe, "unload_lora_weights"):
        pipe.unload_lora_weights()
        pipe._wan22_lora_tag = "none"
        pipe._wan22_lora_label = "none"
    if desired == "none":
        return "none"
    from huggingface_hub import hf_hub_download

    high_file, low_file = LIGHTX2V_FILES[kind]
    high_path = hf_hub_download(repo_id=LIGHTX2V_REPO, filename=high_file)
    low_path = hf_hub_download(repo_id=LIGHTX2V_REPO, filename=low_file)
    hf_volume.commit()

    high_scale = 0.45 if "balanced" in tier else 1.0
    low_scale = 1.0
    # Dual-expert Wan2.2 LoRA loading (supports Diffusers transformer_2 if present).
    if hasattr(pipe, "transformer_2") and pipe.transformer_2 is not None:
        pipe.load_lora_weights(high_path, adapter_name="lx2v_high")
        pipe.load_lora_weights(low_path, adapter_name="lx2v_low", load_into_transformer_2=True)
    else:
        pipe.load_lora_weights(high_path, adapter_name="lx2v_high")
        pipe.load_lora_weights(low_path, adapter_name="lx2v_low")
    try:
        pipe.set_adapters(["lx2v_high", "lx2v_low"], adapter_weights=[high_scale, low_scale])
    except Exception as exc:
        print(f"[a14b] set_adapters fallback ({exc}); keeping loaded LoRAs", flush=True)
    label = f"{tier}(h={high_scale},l={low_scale})"
    pipe._wan22_lora_tag = desired
    pipe._wan22_lora_label = label
    return label


def _validate_mp4(path: Path) -> dict[str, Any]:
    """Ensure exported MP4 is non-empty and readable (Wan-Video/Wan2.2#416)."""
    if not path.is_file() or path.stat().st_size < 1024:
        raise RuntimeError(f"Exported MP4 is missing or corrupt ({path.stat().st_size if path.is_file() else 0} bytes).")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"bytes": path.stat().st_size}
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
        raise RuntimeError(f"ffprobe rejected exported MP4: {res.stderr[-300:]}")
    import json

    meta = json.loads(res.stdout or "{}")
    if not meta.get("streams"):
        raise RuntimeError("Exported MP4 contains no video stream.")
    stream = meta["streams"][0]
    fmt = meta.get("format") or {}
    return {
        "bytes": path.stat().st_size,
        "codec": stream.get("codec_name"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "r_frame_rate": stream.get("r_frame_rate"),
        "nb_frames": stream.get("nb_frames"),
        "duration": fmt.get("duration"),
    }


def _export_mp4_and_validate(frames: Any, fps: int) -> tuple[bytes, dict[str, Any]]:
    from diffusers.utils import export_to_video

    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "clip.mp4"
        export_to_video(frames, str(out_path), fps=fps)
        info = _validate_mp4(out_path)
        return out_path.read_bytes(), info


def _configure_scheduler(pipe: Any, flow_shift: float) -> float:
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)
    return float(flow_shift)


def _place_pipeline(pipe: Any, vram_gb: float) -> str:
    # Always enable VAE tiling so 704x1280x81 decode never OOMs.
    if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    # Use model CPU offload even on 80GB A100/H100 for dual-14B MoE + UMT5-XXL + FP32 VAE
    # (concurrent cuda_full hit 77.8/79.3 GB and OOM'd in vae.decode on 704x1280x81).
    pipe.enable_model_cpu_offload()
    return "model_cpu_offload"


def _build_call_kwargs(
    pipe: Any,
    base_kwargs: dict[str, Any],
    *,
    guidance_scale_2: float | None = None,
    boundary_ratio: float | None = None,
    last_image: Any = None,
) -> dict[str, Any]:
    import inspect

    params = inspect.signature(pipe.__call__).parameters
    kwargs = dict(base_kwargs)
    if guidance_scale_2 is not None and "guidance_scale_2" in params:
        kwargs["guidance_scale_2"] = float(guidance_scale_2)
    if boundary_ratio is not None and "boundary_ratio" in params:
        kwargs["boundary_ratio"] = float(boundary_ratio)
    if last_image is not None and "last_image" in params:
        kwargs["last_image"] = last_image
    return kwargs


def _render_with_wan_a14b(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import gc

    import torch
    from diffusers import AutoencoderKLWan, DiffusionPipeline, WanPipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"Starting Wan2.2-A14B render for {len(scenes)} scene(s) on {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    results: list[dict[str, Any]] = []
    t2v_pipe = None
    i2v_pipe = None
    last_frame_pil = None

    try:
        for scene in scenes:
            ts = time.monotonic()
            w, h, num_frames = _align_dims(scene.get("width", 704), scene.get("height", 1280), scene.get("num_frames", 81))
            fps = int(scene.get("fps", 16))
            req_mode = (scene.get("mode") or "t2v").lower()
            use_chain = bool(scene.get("continuity_from_prev")) and last_frame_pil is not None
            img = None
            last_img = None
            if use_chain:
                img = last_frame_pil.resize((w, h), Image_resample_lanczos())
            elif req_mode in {"i2v", "flf2v"} and scene.get("image_b64"):
                img = _decode_image(scene["image_b64"], w, h)
            if req_mode == "flf2v" and scene.get("end_image_b64"):
                last_img = _decode_image(scene["end_image_b64"], w, h)

            is_i2v = img is not None
            mode_label = "chain-i2v" if use_chain else ("flf2v" if last_img is not None else ("i2v" if is_i2v else "t2v"))
            steps = int(scene.get("num_inference_steps", 40))
            flow_shift = float(scene.get("flow_shift", 5.0 if is_i2v else 12.0))
            guidance_scale = float(scene.get("guidance_scale", 3.5 if is_i2v else 4.0))
            guidance_scale_2 = float(scene.get("guidance_scale_2", 3.5 if is_i2v else 3.0))
            boundary_ratio = float(scene.get("boundary_ratio", 0.900 if is_i2v else 0.875))
            neg_prompt = _merge_negative_prompt(scene.get("negative_prompt", ""))
            seed = int(scene.get("seed", 42))

            gen = torch.Generator(device="cuda").manual_seed(seed)
            print(
                f"Rendering {scene['id']} ({mode_label}, {w}x{h}, {num_frames}f@{fps}fps, "
                f"steps={steps}, shift={flow_shift}, cfg={guidance_scale}/{guidance_scale_2}, "
                f"boundary={boundary_ratio}, seed={seed})…",
                flush=True,
            )

            load_t0 = time.monotonic()
            placement = ""
            if is_i2v:
                if i2v_pipe is None:
                    if t2v_pipe is not None:
                        del t2v_pipe
                        t2v_pipe = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    model_id = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
                    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
                    vae.enable_tiling()
                    i2v_pipe = DiffusionPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
                    # Persist downloaded weights immediately so cache survives any later abort/timeout.
                    hf_volume.commit()
                    _configure_scheduler(i2v_pipe, flow_shift)
                    placement = _place_pipeline(i2v_pipe, vram_gb)
                else:
                    _configure_scheduler(i2v_pipe, flow_shift)
                    placement = "cached"
                lora_applied = _maybe_apply_lightx2v(i2v_pipe, "i2v", str(scene.get("lora_tier") or "none"))
                load_s = round(time.monotonic() - load_t0, 2)
                pipe_kwargs = _build_call_kwargs(
                    i2v_pipe,
                    {
                        "image": img,
                        "prompt": scene["prompt"],
                        "negative_prompt": neg_prompt,
                        "width": w,
                        "height": h,
                        "num_frames": num_frames,
                        "num_inference_steps": steps,
                        "guidance_scale": guidance_scale,
                        "generator": gen,
                    },
                    guidance_scale_2=guidance_scale_2,
                    boundary_ratio=boundary_ratio,
                    last_image=last_img,
                )
                print(
                    f"[a14b] model=I2V-A14B placement={placement} lora={lora_applied} load_s={load_s} "
                    f"passed_cfg2={'guidance_scale_2' in pipe_kwargs} "
                    f"passed_boundary={'boundary_ratio' in pipe_kwargs} "
                    f"passed_last_image={'last_image' in pipe_kwargs}",
                    flush=True,
                )
                frames = i2v_pipe(**pipe_kwargs).frames[0]
            else:
                if t2v_pipe is None:
                    if i2v_pipe is not None:
                        del i2v_pipe
                        i2v_pipe = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    model_id = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
                    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
                    vae.enable_tiling()
                    t2v_pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
                    # Persist downloaded weights immediately so cache survives any later abort/timeout.
                    hf_volume.commit()
                    _configure_scheduler(t2v_pipe, flow_shift)
                    placement = _place_pipeline(t2v_pipe, vram_gb)
                else:
                    _configure_scheduler(t2v_pipe, flow_shift)
                    placement = "cached"
                lora_applied = _maybe_apply_lightx2v(t2v_pipe, "t2v", str(scene.get("lora_tier") or "none"))
                load_s = round(time.monotonic() - load_t0, 2)
                pipe_kwargs = _build_call_kwargs(
                    t2v_pipe,
                    {
                        "prompt": scene["prompt"],
                        "negative_prompt": neg_prompt,
                        "width": w,
                        "height": h,
                        "num_frames": num_frames,
                        "num_inference_steps": steps,
                        "guidance_scale": guidance_scale,
                        "generator": gen,
                    },
                    guidance_scale_2=guidance_scale_2,
                    boundary_ratio=boundary_ratio,
                )
                print(
                    f"[a14b] model=T2V-A14B placement={placement} lora={lora_applied} load_s={load_s} "
                    f"passed_cfg2={'guidance_scale_2' in pipe_kwargs} "
                    f"passed_boundary={'boundary_ratio' in pipe_kwargs}",
                    flush=True,
                )
                frames = t2v_pipe(**pipe_kwargs).frames[0]

            # Capture lossless final frame BEFORE H.264 encode (prevents generational blur).
            last_frame_pil = _frame_to_pil(frames[-1], w, h)
            last_frame_png_b64 = _pil_to_png_b64(last_frame_pil)
            mp4, video_info = _export_mp4_and_validate(frames, fps=fps)
            elapsed_s = round(time.monotonic() - ts, 2)
            est_gpu_cost = round(elapsed_s * _gpu_rate(gpu_name), 4)
            print(
                f"Finished {scene['id']} in {elapsed_s:.1f}s "
                f"(load={load_s}s, {len(mp4) // 1024} KB, est_gpu=${est_gpu_cost:.4f})",
                flush=True,
            )
            results.append(
                {
                    "id": scene["id"],
                    "mp4_b64": base64.b64encode(mp4).decode("ascii"),
                    "last_frame_png_b64": last_frame_png_b64,
                    "metrics": {
                        "gpu_name": gpu_name,
                        "vram_gb": round(vram_gb, 1),
                        "placement": placement,
                        "model": "Wan2.2-I2V-A14B" if is_i2v else "Wan2.2-T2V-A14B",
                        "mode": mode_label,
                        "width": w,
                        "height": h,
                        "num_frames": num_frames,
                        "fps": fps,
                        "steps": steps,
                        "flow_shift": flow_shift,
                        "guidance_scale": guidance_scale,
                        "guidance_scale_2": guidance_scale_2 if "guidance_scale_2" in pipe_kwargs else None,
                        "boundary_ratio": boundary_ratio if "boundary_ratio" in pipe_kwargs else None,
                        "lora": lora_applied,
                        "seed": seed,
                        "load_seconds": load_s,
                        "elapsed_seconds": elapsed_s,
                        "est_gpu_cost_usd": est_gpu_cost,
                        "video_info": video_info,
                    },
                }
            )
    finally:
        del t2v_pipe, i2v_pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hf_volume.commit()
    return results


def Image_resample_lanczos():
    from PIL import Image

    return Image.Resampling.LANCZOS


def _render_with_wan_5b(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Legacy low-cost draft worker (Wan2.2-TI2V-5B-Diffusers)."""
    import gc

    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    print(f"Starting legacy draft {model_id} for {len(scenes)} scene(s) on {gpu_name}", flush=True)

    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    vae.enable_tiling()

    results: list[dict[str, Any]] = []
    t2v_pipe = None
    i2v_pipe = None
    last_frame_pil = None

    try:
        for scene in scenes:
            ts = time.monotonic()
            w, h, num_frames = _align_dims(scene.get("width", 704), scene.get("height", 1280), scene.get("num_frames", 57))
            fps = int(scene.get("fps", 24))
            steps = int(scene.get("num_inference_steps", 30))
            cfg = float(scene.get("guidance_scale", 5.0))
            neg_prompt = _merge_negative_prompt(scene.get("negative_prompt", ""))

            use_chain = bool(scene.get("continuity_from_prev")) and last_frame_pil is not None
            img = None
            if use_chain:
                img = last_frame_pil.resize((w, h), Image_resample_lanczos())
            elif (scene.get("mode") or "t2v").lower() == "i2v" and scene.get("image_b64"):
                img = _decode_image(scene["image_b64"], w, h)

            mode_label = "chain-i2v" if use_chain else ("i2v" if img is not None else "t2v")
            gen = torch.Generator(device="cuda").manual_seed(int(scene.get("seed", 42)))

            if img is not None:
                if i2v_pipe is None:
                    if t2v_pipe is not None:
                        del t2v_pipe
                        t2v_pipe = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    i2v_pipe = WanImageToVideoPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
                    i2v_pipe.enable_model_cpu_offload()
                frames = i2v_pipe(
                    image=img,
                    prompt=scene["prompt"],
                    negative_prompt=neg_prompt,
                    width=w,
                    height=h,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=gen,
                ).frames[0]
            else:
                if t2v_pipe is None:
                    if i2v_pipe is not None:
                        del i2v_pipe
                        i2v_pipe = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    t2v_pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
                    t2v_pipe.enable_model_cpu_offload()
                frames = t2v_pipe(
                    prompt=scene["prompt"],
                    negative_prompt=neg_prompt,
                    width=w,
                    height=h,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=gen,
                ).frames[0]

            last_frame_pil = _frame_to_pil(frames[-1], w, h)
            last_frame_png_b64 = _pil_to_png_b64(last_frame_pil)
            mp4, video_info = _export_mp4_and_validate(frames, fps=fps)
            elapsed_s = round(time.monotonic() - ts, 2)
            est_gpu_cost = round(elapsed_s * _gpu_rate(gpu_name), 4)
            print(f"Finished {scene['id']} ({mode_label}) in {elapsed_s:.1f}s ({len(mp4) // 1024} KB)", flush=True)
            results.append(
                {
                    "id": scene["id"],
                    "mp4_b64": base64.b64encode(mp4).decode("ascii"),
                    "last_frame_png_b64": last_frame_png_b64,
                    "metrics": {
                        "gpu_name": gpu_name,
                        "model": "Wan2.2-TI2V-5B",
                        "mode": mode_label,
                        "width": w,
                        "height": h,
                        "num_frames": num_frames,
                        "fps": fps,
                        "steps": steps,
                        "guidance_scale": cfg,
                        "elapsed_seconds": elapsed_s,
                        "est_gpu_cost_usd": est_gpu_cost,
                        "video_info": video_info,
                    },
                }
            )
    finally:
        del t2v_pipe, i2v_pipe, vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hf_volume.commit()
    return results


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/cache": hf_volume},
    timeout=3600,
)
def render_a100_a14b(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _render_with_wan_a14b(scenes)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/cache": hf_volume},
    timeout=3600,
)
def render_h100_a14b(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _render_with_wan_a14b(scenes)


@app.function(
    image=image,
    gpu=["L4", "A10"],
    volumes={"/cache": hf_volume},
    timeout=3600,
)
def render_l4_5b(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _render_with_wan_5b(scenes)
