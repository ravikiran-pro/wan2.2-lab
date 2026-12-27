# Seamless Long-Form Video (1–5 Minutes) & Continuity

## 1. Native Limit & Drift Reality

- **Native single-pass ceiling:** `Wan2.2-A14B` generates **`81` frames (~5.06s @ 16fps)** per call.
- **Why naive chaining fails:** Extracting a lossy JPEG from an H.264 MP4 and feeding it back into `I2V` causes **VAE + codec generational loss**, color/contrast shift, plastic skin, and identity drift — typically visible within **20–40 seconds (4–8 chains)**.

## 2. Recommended Strategy for 1–5 Minute Films

1. **Primary backbone — Editorial multi-shot cuts:** Plan independent 3–5s shots anchored to one shared Creative Bible + character/location reference sheets (`Z-Image-Turbo` / `Qwen-Image` v1 + `Qwen-Image-Edit` v1, all `Apache-2.0`). Hard cuts mimic real filmmaking and completely reset error accumulation.
2. **Bounded continuous handoffs (max 2–4 segments per continuous take):**
   - Save `frames[-1]` directly as a **lossless uncompressed PNG** *before* H.264 MP4 encoding.
   - Feed that raw PNG as `image` into the next `I2V-A14B` pass (with a **dynamic-only** prompt).
   - **Drop duplicated `frame 0`** on segments `2..N` when concatenating to prevent 1-frame seam stutter.
   - Run **`ColorMatch`** (LAB / `mkl` covariance match against the anchor frame or prior segment end-frame) **conditionally** — measured on Gate 2, a raw pre-encode PNG continuation already had `seam_luma_delta = 0.67`, and unconditional clip-mean LAB matching widened it to `3.40`. Only apply `ColorMatch` when `seam_luma_delta > 4.0` or across hard scene cuts.
3. **Planned transitions — Native `FLF2V`:** Use `Wan2.2-I2V-A14B` first-last-frame conditioning (`t=0` and `t=1` locked inside diffusion) to bridge two approved keyframes cleanly.
4. **Locked recurring cast (multi-video channels):** Train a lightweight character LoRA once via [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit) (`MIT`) instead of fighting prompt drift across dozens of shots.
5. **Reference/edit control:** [`ali-vilab/VACE`](https://github.com/ali-vilab/VACE) (`Apache-2.0`) or `Wan2.2-Animate-14B` (`Apache-2.0`). *(Note: `SVI 2 Pro` offers Error Recycling but is `GPL-3.0` — check copyleft impact before closed commercial use.)*

## 3. Layer 6 Post-Finish Pipeline (The "YouTube Polish" Layer)

Native `704×1280 @ 16fps` clips should pass through:
1. **Color stabilization:** `mkl` / Reinhard LAB color match across shots of the same scene.
2. **Video super-resolution:** [`OpenImagingLab/FlashVSR`](https://github.com/OpenImagingLab/FlashVSR) (`Apache-2.0`, 1-step streaming) or [`ByteDance-Seed/SeedVR`](https://github.com/ByteDance-Seed/SeedVR) (`SeedVR2`, `Apache-2.0`).
3. **Motion interpolation:** [`hzwer/Practical-RIFE`](https://github.com/hzwer/Practical-RIFE) (`MIT`) to convert `16fps → 24fps` or `30fps` cleanly (never naive `ffmpeg` frame duplication).
4. **Audio-first/video-first sync:**
   - Narrated/cinematic shots (`t2v`/`i2v`/`flf2v`): **lock final clips first**, then size TTS narration, SFX, and resolution-matched ASS captions (`PlayResX/Y = output width/height`) to the real timeline.
   - Talking close-ups (`s2v`): **approve `.wav` first**, then drive `Wan2.2-S2V-14B`.
