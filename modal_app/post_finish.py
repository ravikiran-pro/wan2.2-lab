"""Modal serverless post-finish worker for Wan 2.2 outputs (license-clean).

Functions:
  - interpolate_rife (MIT, hzwer/Practical-RIFE): 16fps -> 24/30fps optical-flow interpolation.
  - upscale_flashvsr (Apache-2.0, OpenImagingLab/FlashVSR v1.1): 1-step streaming diffusion VSR.
  - color_match_clip (pure NumPy MKL/Reinhard LAB transfer, zero GPL deps): match segment palette to reference frame.

Deploy:
    .venv/bin/modal deploy modal_app/post_finish.py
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

APP_NAME = os.environ.get("MODAL_POST_APP", "shorts-post-finish")
CACHE_VOLUME_NAME = "shorts-wan-cache"

GPU_RATE_PER_SEC = {
    "A100": 0.000747,
    "A10": 0.000275,
    "L4": 0.000206,
}

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

rife_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "numpy>=1.26.0,<2.2.0",
        "pillow",
        "opencv-python-headless",
        "imageio[ffmpeg]",
        "huggingface_hub",
    )
    .run_commands("git clone --depth 1 https://github.com/hzwer/Practical-RIFE.git /opt/Practical-RIFE")
    .env({"HF_HOME": "/cache/huggingface"})
)

flashvsr_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "ninja-build")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "torchaudio==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "packaging",
        "ninja",
        "wheel",
        "setuptools<81",
        "einops==0.8.1",
        "accelerate==1.8.1",
        "huggingface-hub==0.34.4",
        "numpy==1.26.4",
        "opencv-python-headless==4.11.0.86",
        "pillow==11.0.0",
        "safetensors==0.5.3",
        "sentencepiece==0.2.0",
        "transformers==4.46.2",
        "imageio==2.37.0",
        "imageio-ffmpeg==0.6.0",
        "ftfy==6.3.1",
        "tqdm",
        "peft==0.16.0",
        "torchmetrics==1.7.3",
        "torchsde==0.2.6",
        "pytorch-lightning==2.5.2",
        "protobuf==3.20.3",
    )
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends clang && rm -rf /var/lib/apt/lists/*",
        "git clone --depth 1 https://github.com/OpenImagingLab/FlashVSR.git /opt/FlashVSR",
        "cd /opt/FlashVSR && pip install --no-deps --no-build-isolation -e .",
        "git clone --depth 1 https://github.com/mit-han-lab/Block-Sparse-Attention.git /opt/Block-Sparse-Attention",
        "cd /opt/Block-Sparse-Attention && BLOCK_SPARSE_ATTN_CUDA_ARCHS=80 MAX_JOBS=8 pip install --no-build-isolation .",
    )
    .pip_install("modelscope", "pandas==2.3.0", "matplotlib==3.10.3", "scipy")
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def _gpu_rate(gpu_name: str) -> float:
    upper = (gpu_name or "").upper()
    if "A100" in upper:
        return GPU_RATE_PER_SEC["A100"]
    if "A10" in upper:
        return GPU_RATE_PER_SEC["A10"]
    if "L4" in upper:
        return GPU_RATE_PER_SEC["L4"]
    return 0.0


def _read_video_frames(path: Path) -> tuple[list[Any], float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not decode any frames from {path}")
    return frames, fps


def _write_h264_mp4(frames_rgb: list[Any], out_path: Path, fps: float) -> dict[str, Any]:
    import numpy as np

    h, w = frames_rgb[0].shape[:2]
    # Ensure even dimensions for yuv420p H.264.
    ew, eh = (w // 2) * 2, (h // 2) * 2
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        f"{fps:.4f}",
        "-i",
        "pipe:0",
        "-vf",
        f"scale={ew}:{eh}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_rgb:
        proc.stdin.write(np.asarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait(timeout=180)
    if rc != 0 or not out_path.is_file() or out_path.stat().st_size < 1024:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}): {err[-400:]}")
    return {"bytes": out_path.stat().st_size, "width": ew, "height": eh, "fps": round(fps, 3), "frames": len(frames_rgb)}


@app.function(
    image=rife_image,
    gpu=["L4", "A10"],
    volumes={"/cache": hf_volume},
    timeout=900,
)
def interpolate_rife(mp4_b64: str, target_fps: int = 24) -> dict[str, Any]:
    """Optical-flow interpolation using Practical-RIFE (MIT) to smooth 16fps clips to 24/30fps."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fetch MIT-licensed Practical-RIFE weights directly from HF (cached on volume).
    local_dir = Path("/cache/rife_weights")
    if not (local_dir / "train_log" / "flownet.pkl").is_file():
        snapshot_download(
            repo_id="MonsterMMORPG/Practical-RIFE",
            local_dir=str(local_dir),
            allow_patterns=["train_log/*.py", "train_log/flownet.pkl"],
        )
        hf_volume.commit()

    for p in ("/opt/Practical-RIFE", str(local_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    train_log = str(local_dir / "train_log")
    from train_log.RIFE_HDv3 import Model

    model = Model()
    model.load_model(train_log, -1)
    model.eval()
    model.device()

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.mp4"
        out_path = Path(tmp) / "out.mp4"
        in_path.write_bytes(base64.b64decode(mp4_b64))
        src_frames, src_fps = _read_video_frames(in_path)
        n_src = len(src_frames)
        src_dur = (n_src - 1) / max(1.0, src_fps) if n_src > 1 else n_src / max(1.0, src_fps)
        n_out = max(n_src, int(round(src_dur * target_fps)) + 1)

        if target_fps <= src_fps or n_src < 2:
            out_frames = src_frames
            out_fps = src_fps
        else:
            h, w = src_frames[0].shape[:2]
            ph = ((h - 1) // 32 + 1) * 32
            pw = ((w - 1) // 32 + 1) * 32
            padding = (0, pw - w, 0, ph - h)

            def _to_t(rgb):
                t = torch.from_numpy(rgb.transpose(2, 0, 1)).to(device, dtype=torch.float32) / 255.0
                return F.pad(t.unsqueeze(0), padding)

            # Resample exact arbitrary fractional timestamps along [0, n_src - 1].
            out_frames = []
            cached_idx = -1
            cached_t0 = None
            cached_t1 = None
            with torch.inference_mode():
                for k in range(n_out):
                    pos = (k / max(1, n_out - 1)) * (n_src - 1)
                    idx = min(n_src - 2, int(pos))
                    frac = float(pos - idx)
                    if frac <= 1e-4:
                        out_frames.append(src_frames[idx])
                        continue
                    if frac >= 1.0 - 1e-4:
                        out_frames.append(src_frames[idx + 1])
                        continue
                    if idx != cached_idx:
                        cached_t0 = _to_t(src_frames[idx])
                        cached_t1 = _to_t(src_frames[idx + 1])
                        cached_idx = idx
                    mid = model.inference(cached_t0, cached_t1, timestep=frac)
                    rgb = (mid[0, :, :h, :w].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    out_frames.append(rgb)
            out_fps = float(target_fps)

        info = _write_h264_mp4(out_frames, out_path, out_fps)
        mp4_bytes = out_path.read_bytes()

    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
        "metrics": {
            "tool": "Practical-RIFE",
            "gpu_name": gpu_name,
            "src_fps": round(src_fps, 2),
            "target_fps": target_fps,
            "src_frames": n_src,
            "out_frames": len(out_frames),
            "elapsed_seconds": elapsed_s,
            "est_gpu_cost_usd": round(elapsed_s * _gpu_rate(gpu_name), 5),
            "video_info": info,
        },
    }


@app.function(
    image=rife_image,
    cpu=2,
    memory=4096,
    timeout=300,
)
def color_match_clip(mp4_b64: str, ref_png_b64: str, strength: float = 0.85) -> dict[str, Any]:
    """Match a clip's color/luminance statistics to a reference PNG in CIE LAB space (no GPL deps)."""
    import cv2
    import numpy as np

    t0 = time.monotonic()
    strength = max(0.0, min(1.0, float(strength)))
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.mp4"
        out_path = Path(tmp) / "out.mp4"
        ref_path = Path(tmp) / "ref.png"
        in_path.write_bytes(base64.b64decode(mp4_b64))
        ref_path.write_bytes(base64.b64decode(ref_png_b64))

        ref_bgr = cv2.imread(str(ref_path))
        if ref_bgr is None:
            raise RuntimeError("Could not decode reference image for color match.")
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ref_mean = ref_lab.reshape(-1, 3).mean(axis=0)
        ref_std = ref_lab.reshape(-1, 3).std(axis=0) + 1e-5

        src_frames, src_fps = _read_video_frames(in_path)
        # Measure clip-wide LAB stats once so frame-to-frame flicker is NOT introduced.
        sample_step = max(1, len(src_frames) // 16)
        samples = [cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32) for f in src_frames[::sample_step]]
        stacked = np.concatenate([s.reshape(-1, 3) for s in samples], axis=0)
        src_mean = stacked.mean(axis=0)
        src_std = stacked.std(axis=0) + 1e-5

        # Gentle blend keeps intended scene lighting shifts while fixing drift.
        ratio = np.clip(ref_std / src_std, 0.75, 1.35)
        out_frames = []
        for f in src_frames:
            lab = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)
            matched = (lab - src_mean) * ratio + ref_mean
            blended = np.clip((1.0 - strength) * lab + strength * matched, 0.0, 255.0).astype(np.uint8)
            out_frames.append(cv2.cvtColor(cv2.cvtColor(blended, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB))

        info = _write_h264_mp4(out_frames, out_path, src_fps)
        mp4_bytes = out_path.read_bytes()

    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
        "metrics": {
            "tool": "lab_color_match",
            "strength": strength,
            "src_mean_lab": [round(float(x), 2) for x in src_mean],
            "ref_mean_lab": [round(float(x), 2) for x in ref_mean],
            "elapsed_seconds": elapsed_s,
            "video_info": info,
        },
    }


@app.function(
    image=flashvsr_image,
    gpu="A100-80GB",
    volumes={"/cache": hf_volume},
    timeout=1800,
)
def upscale_flashvsr(mp4_b64: str, scale: int = 2, local_range: int = 11, sparse_ratio: float = 2.0) -> dict[str, Any]:
    """1-step streaming video super-resolution via FlashVSR v1.1 (Apache-2.0)."""
    import sys

    import numpy as np
    import torch
    from einops import rearrange
    from huggingface_hub import snapshot_download
    from PIL import Image

    t0 = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vsr_dir = "/opt/FlashVSR"
    if vsr_dir not in sys.path:
        sys.path.insert(0, vsr_dir)
    utils_dir = "/opt/FlashVSR/examples/WanVSR"
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)

    weights_dir = Path("/cache/FlashVSR-v1.1")
    if not (weights_dir / "diffusion_pytorch_model_streaming_dmd.safetensors").is_file():
        print("[flashvsr] Downloading JunhaoZhuang/FlashVSR-v1.1 weights…", flush=True)
        snapshot_download(repo_id="JunhaoZhuang/FlashVSR-v1.1", local_dir=str(weights_dir))
        hf_volume.commit()

    from diffsynth import FlashVSRFullPipeline, ModelManager
    from utils.utils import Causal_LQ4x_Proj

    load_t0 = time.monotonic()
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models(
        [
            str(weights_dir / "diffusion_pytorch_model_streaming_dmd.safetensors"),
            str(weights_dir / "Wan2.1_VAE.pth"),
        ]
    )
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    lq_proj_path = weights_dir / "LQ_proj_in.ckpt"
    if lq_proj_path.is_file():
        pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(str(lq_proj_path), map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to("cuda")
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to("cuda")
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    prompt_tensor_path = Path(utils_dir) / "prompt_tensor" / "posi_prompt.pth"
    if not prompt_tensor_path.is_file():
        prompt_tensor_path = weights_dir / "posi_prompt.pth"
    ctx = torch.load(str(prompt_tensor_path), map_location="cuda")
    pipe.init_cross_kv(context_tensor=ctx)
    pipe.load_models_to_device(["dit", "vae"])
    load_s = round(time.monotonic() - load_t0, 2)

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "in.mp4"
        out_path = Path(tmp) / "out.mp4"
        in_path.write_bytes(base64.b64decode(mp4_b64))
        src_frames, src_fps = _read_video_frames(in_path)
        h0, w0 = src_frames[0].shape[:2]
        # Align target dims to multiple of 128 and frame count to 8n+1 per FlashVSR v1.1.
        tw = max(128, ((w0 * scale) // 128) * 128)
        th = max(128, ((h0 * scale) // 128) * 128)
        n_raw = len(src_frames)
        # FlashVSR v1.1 trims 4 causal tail frames on 8n+1 lengths; pad +8 (next 8n+1) then slice back to n_raw.
        target_f = (((n_raw - 1) // 8) + 1) * 8 + 1 if (n_raw - 1) % 8 != 0 else n_raw + 8
        padded = list(src_frames)
        while len(padded) < target_f:
            padded.append(src_frames[-1])

        # FlashVSRFullPipeline expects [-1, 1] BCHWT tensor (1, 3, T, H, W).
        tensors = []
        for rgb in padded:
            pil = Image.fromarray(rgb).resize((tw, th), Image.Resampling.BICUBIC)
            t = torch.from_numpy(np.asarray(pil, dtype=np.uint8)).to("cuda", dtype=torch.float32)
            t = t.permute(2, 0, 1) / 255.0 * 2.0 - 1.0
            tensors.append(t.to(torch.bfloat16))
        lq = torch.stack(tensors, dim=1).unsqueeze(0)

        print(f"[flashvsr] Upscaling {w0}x{h0} -> {tw}x{th} ({n_raw}f, padded={target_f}f, load={load_s}s)…", flush=True)
        # Use tiled mode for large 2x portrait outputs (>1.8MP) to stay safely inside 80GB VRAM.
        use_tiled = (tw * th) > 1_800_000
        video = pipe(
            prompt="",
            negative_prompt="",
            cfg_scale=1.0,
            num_inference_steps=1,
            seed=0,
            tiled=use_tiled,
            LQ_video=lq,
            num_frames=target_f,
            height=th,
            width=tw,
            is_full_block=False,
            if_buffer=True,
            topk_ratio=float(sparse_ratio) * 768 * 1280 / float(th * tw),
            kv_ratio=3.0,
            local_range=int(local_range),
            color_fix=True,
        )
        frames_np = rearrange(video, "C T H W -> T H W C")
        frames_np = ((frames_np.float() + 1.0) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
        out_frames = [frames_np[i] for i in range(min(n_raw, len(frames_np)))]

        info = _write_h264_mp4(out_frames, out_path, src_fps)
        mp4_bytes = out_path.read_bytes()

    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
        "metrics": {
            "tool": "FlashVSR-v1.1",
            "gpu_name": gpu_name,
            "src_size": f"{w0}x{h0}",
            "out_size": f"{tw}x{th}",
            "scale": scale,
            "tiled": use_tiled,
            "load_seconds": load_s,
            "elapsed_seconds": elapsed_s,
            "est_gpu_cost_usd": round(elapsed_s * _gpu_rate(gpu_name), 4),
            "video_info": info,
        },
    }
