# Wan 2.2 Guardrails, Known Bugs & Commercial License Matrix

## 1. Known Engineering Bugs (Prevent by Construction)

- **EXIF orientation inversion ([Wan2.2 #415](https://github.com/Wan-Video/Wan2.2/issues/415)):** Always call `PIL.ImageOps.exif_transpose(img)` before resizing/decoding user-supplied images for I2V.
- **Silent 0-byte MP4 export ([Wan2.2 #416](https://github.com/Wan-Video/Wan2.2/issues/416)):** Always verify exported MP4 is non-empty (>1 KB) and passes `ffprobe` video-stream validation before returning or saving.
- **53.6 GB dual-expert VRAM barrier:** Standard concurrent loading keeps both high-noise and low-noise 14B experts (~27B total) in VRAM simultaneously. Use `pipe.to("cuda")` only on ≥65 GB VRAM GPUs (`A100-80GB`, `H100`); use `enable_model_cpu_offload()` / sequential expert offloading on smaller GPUs.
- **Meta-device `float32` buffer bloat:** Never hydrate DiT weights under `torch.device("meta")` without explicit `bfloat16` dtype context.
- **UMT5-XXL token ceiling:** Text encoder truncates beyond **512 tokens**. Keep T2V prompts ≤200 words and I2V prompts ≤100 words.
- **32-pixel spatial alignment & `4k+1` frames:** Round `width`/`height` down to multiples of `32` (`704×1280` for 9:16) and ensure `(num_frames - 1) % 4 == 0` (`33, 49, 65, 81`).
- **ASS caption scaling:** Always set `PlayResX` and `PlayResY` to the actual output clip dimensions, never hardcoded `480×832`.

## 2. Commercial-Safe License Matrix (Verified 2026-12-27)

### Safe for Commercial SaaS & Open-Source Redistribution (`Apache-2.0` / `MIT` / `BSD-3`)
- Video: `Wan2.2-T2V-A14B`, `Wan2.2-I2V-A14B`, `Wan2.2-TI2V-5B`, `Wan2.2-Animate-14B`, `Wan2.2-S2V-14B` (`Apache-2.0`)
- Speed/control: `ModelTC/LightX2V` (`Apache-2.0`), `ali-vilab/VACE` (`Apache-2.0`), `kijai/ComfyUI-WanVideoWrapper` (`Apache-2.0`)
- Keyframes/editing: `Tongyi-MAI/Z-Image-Turbo` (`Apache-2.0`), `Qwen/Qwen-Image` v1 (`Apache-2.0`), `Qwen/Qwen-Image-Edit` v1 (`Apache-2.0`), `FLUX.1-schnell` (`Apache-2.0`)
- LoRA training: `ostris/ai-toolkit` (`MIT`)
- Post-finish: `OpenImagingLab/FlashVSR` (`Apache-2.0`), `ByteDance-Seed/SeedVR` / `SeedVR2` (`Apache-2.0`), `hzwer/Practical-RIFE` (`MIT`), `xinntao/Real-ESRGAN` (`BSD-3-Clause`)
- Audio/TTS: `Qwen3-TTS` (`Apache-2.0`), `Orpheus` (`Apache-2.0`), `Dia` (`Apache-2.0`), `Kokoro-82M` (`Apache-2.0`), `Chatterbox` (`MIT` — embeds invisible PerTH watermark)

### Avoid / Flag Before Commercial Use
- **`FLUX.1-dev`:** Non-commercial license (requires paid BFL agreement for self-hosting).
- **`Qwen-Image-2.1`:** Qwen Research License (non-commercial — do NOT confuse with `Qwen/Qwen-Image` v1 which is `Apache-2.0`).
- **`MMAudio v2`:** MIT code, **but `CC-BY-NC 4.0` weights** (non-commercial!).
- **`F5-TTS` / `Fish Speech`:** Non-commercial weights.
- **`ComfyUI-Wan-SVI2Pro-FLF`:** `GPL-3.0` (copyleft).
- **`reverb256/wan2gp-mcp-server` / `kohya-ss/musubi-tuner`:** No license file detected (cannot redistribute code cleanly).
