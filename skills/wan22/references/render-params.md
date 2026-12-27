# Wan 2.2-A14B Official Render Parameters

Verified directly against `Wan-Video/Wan2.2` configs (`wan_t2v_A14B.py`, `wan_i2v_A14B.py`, `shared_config.py`) and Hugging Face `Wan-AI` Diffusers model cards.

## 1. Mode-Specific Defaults

| Parameter | `t2v` (`Wan2.2-T2V-A14B-Diffusers`) | `i2v` / `flf2v` (`Wan2.2-I2V-A14B-Diffusers`) | Notes |
| --- | --- | --- | --- |
| `width × height` (9:16) | `704 × 1280` (32-aligned; official portrait `720×1280`) | `704 × 1280` | `720` is divisible by 16 but not 32; `704` ensures strict 32-alignment in Diffusers |
| `width × height` (16:9) | `1280 × 704` (or `1280 × 720`) | `1280 × 704` (or `1280 × 720`) | Align to 32 for safest cross-version compatibility |
| `num_frames` | `81` (~5.06s @ 16fps) | `81` (~5.06s @ 16fps) | Must satisfy `(F - 1) % 4 == 0` |
| `fps` | `16` | `16` | Upsample to `24` or `30` via `Practical-RIFE` in post |
| `num_inference_steps` | **`40`** | **`40`** | Sub-30 steps sharply degrade motion & texture |
| `flow_shift` (`UniPCMultistepScheduler`) | **`12.0`** | **`5.0`** | Crucial — omitting causes under-sharpened or stiff outputs |
| `boundary_ratio` (MoE split) | `0.875` | `0.900` | High-noise → low-noise expert handoff |
| `guidance_scale` (high-noise expert) | **`4.0`** | **`3.5`** | Diffusers primary CFG |
| `guidance_scale_2` (low-noise expert) | **`3.0`** | **`3.5`** | Official `sample_guide_scale` tuple is `(low, high)` = `(3.0, 4.0)` for T2V |
| `torch_dtype` | `bfloat16` (DiT) / `float32` (VAE) | `bfloat16` (DiT) / `float32` (VAE) | Keep VAE in `float32` to prevent banding/NaNs |

## 2. Official Default Negative Prompt (`shared_config.py`)

Wan 2.2's `UMT5-XXL` negative conditioning is tuned against this exact Chinese baseline:

```text
色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走
```

Append only concise, deduplicated shot-specific exclusions (e.g., `, text, watermark, logo`) when needed. Do not strip this baseline unless performing an explicit A/B ablation.

## 3. Scheduler Setup in Diffusers

```python
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

flow_shift = 5.0 if is_i2v else 12.0
pipe.scheduler = UniPCMultistepScheduler.from_config(
    pipe.scheduler.config,
    flow_shift=flow_shift,
)
```

Check `inspect.signature(pipe.__call__)` before passing `guidance_scale_2` or `boundary_ratio` across Diffusers versions so the worker degrades gracefully instead of crashing on older builds.

## 4. `TI2V-5B` Note (Legacy Draft Only)

Only use `Wan-AI/Wan2.2-TI2V-5B-Diffusers` for ultra-cheap throwaway motion drafts, never as the benchmark for Wan 2.2 quality. Its native spec is `720p`, `24fps`, `50` steps, `guidance_scale=5.0`. Do NOT use `quanhaol/Wan2.2-TI2V-5B-Turbo` (missing `config.json`).
