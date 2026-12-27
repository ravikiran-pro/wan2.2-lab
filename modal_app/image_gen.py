"""Modal serverless GPU worker for consistent multi-scene keyframes.

Uses Qwen/Qwen-Image-Edit (Apache 2.0 / permissive VLM-backed image editor) so a
single master reference portrait/anchor keeps entities, wardrobe, and aesthetic
consistent across every scene in ANY genre.

Deploy once after `modal setup`:
    .venv/bin/modal deploy modal_app/image_gen.py
"""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any

import modal

APP_NAME = os.environ.get("MODAL_IMAGE_APP", "shorts-image-gen")
CACHE_VOLUME_NAME = "shorts-wan-cache"

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "diffusers>=0.35.0",
        "transformers>=4.51.0",
        "accelerate>=1.3.0",
        "pillow",
        "numpy",
        "huggingface_hub",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def _pil_to_jpeg_b64(img: Any, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_pil(raw: str):
    from PIL import Image

    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


def _fit_size(img: Any, width: int, height: int):
    from PIL import Image, ImageOps

    return ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)


def _call_edit_pipe(
    edit_pipe: Any,
    image: Any,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    gen: Any,
    num_inference_steps: int = 20,
):
    import inspect

    sig = inspect.signature(edit_pipe.__call__)
    kwargs: dict[str, Any] = {
        "image": image,
        "prompt": prompt,
        "negative_prompt": negative_prompt or " ",
        "num_inference_steps": num_inference_steps,
        "generator": gen,
    }
    if "width" in sig.parameters and "height" in sig.parameters:
        kwargs["width"] = width
        kwargs["height"] = height
    out = edit_pipe(**kwargs).images[0]
    if out.size != (width, height):
        out = _fit_size(out, width, height)
    return out


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/cache": hf_volume},
    timeout=2400,
)
def generate_keyframes(
    scenes: list[dict[str, Any]],
    master_prompt: str = "",
    master_image_b64: str = "",
    negative_prompt: str = "",
    width: int = 720,
    height: int = 1280,
) -> dict[str, Any]:
    import gc

    import torch
    from diffusers import DiffusionPipeline, QwenImageEditPipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"Keyframe job on {gpu_name} ({vram_gb:.1f} GB): {len(scenes)} scene(s)", flush=True)

    def _place(pipe: Any) -> Any:
        if vram_gb >= 65:
            return pipe.to("cuda")
        pipe.enable_model_cpu_offload()
        return pipe

    anchor_b64 = master_image_b64
    anchor_img = _fit_size(_b64_to_pil(anchor_b64), width, height) if anchor_b64 else None
    has_per_scene_anchor = any(str(s.get("anchor_image_b64") or "").strip() for s in scenes)
    results: list[dict[str, Any]] = []
    base_pipe = None
    edit_pipe = None

    try:
        # Step 1: Generate master anchor image only if needed and not yet provided.
        if not anchor_img and not has_per_scene_anchor and master_prompt:
            t0 = time.time()
            base_model = os.environ.get("MODAL_BASE_IMAGE_MODEL", "Qwen/Qwen-Image")
            print(f"Generating master anchor with {base_model}…", flush=True)
            base_pipe = _place(DiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.bfloat16))
            gen = torch.Generator(device="cuda").manual_seed(42)
            anchor_img = base_pipe(
                prompt=master_prompt,
                negative_prompt=negative_prompt or None,
                width=width,
                height=height,
                num_inference_steps=28,
                generator=gen,
            ).images[0]
            anchor_b64 = _pil_to_jpeg_b64(anchor_img)
            print(f"Master anchor generated in {time.time() - t0:.1f}s", flush=True)
            del base_pipe
            base_pipe = None
            gc.collect()
            torch.cuda.empty_cache()

        # Step 2: Generate each scene keyframe conditioned on its per-scene anchor (or master anchor).
        if anchor_img is not None or has_per_scene_anchor:
            edit_model = os.environ.get("MODAL_EDIT_IMAGE_MODEL", "Qwen/Qwen-Image-Edit")
            print(f"Loading editor {edit_model}…", flush=True)
            edit_pipe = _place(QwenImageEditPipeline.from_pretrained(edit_model, torch_dtype=torch.bfloat16))
            for idx, scene in enumerate(scenes, start=1):
                ts = time.time()
                gen = torch.Generator(device="cuda").manual_seed(int(scene.get("seed", 100 + idx)))
                prompt = str(scene.get("image_prompt") or scene.get("visual") or "").strip()
                neg = str(scene.get("negative_prompt") or negative_prompt or "").strip()
                scene_anchor_b64 = str(scene.get("anchor_image_b64") or "").strip()
                use_anchor = _fit_size(_b64_to_pil(scene_anchor_b64), width, height) if scene_anchor_b64 else anchor_img
                if use_anchor is None:
                    raise ValueError(f"Scene {scene['id']} missing anchor image.")
                img = _call_edit_pipe(
                    edit_pipe,
                    image=use_anchor,
                    prompt=prompt,
                    negative_prompt=neg,
                    width=width,
                    height=height,
                    gen=gen,
                    num_inference_steps=int(scene.get("num_inference_steps", 20)),
                )
                print(f"Keyframe {scene['id']} done in {time.time() - ts:.1f}s", flush=True)
                results.append({"id": scene["id"], "image_b64": _pil_to_jpeg_b64(img)})
        else:
            base_model = os.environ.get("MODAL_BASE_IMAGE_MODEL", "Qwen/Qwen-Image")
            base_pipe = _place(DiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.bfloat16))
            for idx, scene in enumerate(scenes, start=1):
                ts = time.time()
                gen = torch.Generator(device="cuda").manual_seed(int(scene.get("seed", 100 + idx)))
                prompt = str(scene.get("image_prompt") or scene.get("visual") or "").strip()
                neg = str(scene.get("negative_prompt") or negative_prompt or "").strip()
                img = base_pipe(
                    prompt=prompt,
                    negative_prompt=neg or None,
                    width=width,
                    height=height,
                    num_inference_steps=28,
                    generator=gen,
                ).images[0]
                print(f"Keyframe {scene['id']} done in {time.time() - ts:.1f}s", flush=True)
                results.append({"id": scene["id"], "image_b64": _pil_to_jpeg_b64(img)})
    finally:
        del base_pipe, edit_pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        hf_volume.commit()
    return {"master_image_b64": anchor_b64, "scenes": results}
