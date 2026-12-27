---
name: wan22
description: Plan, prompt, validate, render, upscale, voice, and benchmark videos with Alibaba Wan 2.2-A14B (T2V-A14B, I2V-A14B, FLF2V, S2V-14B) including multi-shot continuity, Qwen3-TTS sync, verbatim captions, and FlashVSR/RIFE finishing. Use when creating, improving, debugging, or reviewing Wan 2.2 prompts, Diffusers configs, Modal/Hugging Face/Kaggle video pipelines, AI short films, or multi-agent video workflows.
license: Apache-2.0
compatibility: Core rules and prompt validation require zero dependencies. Optional clip QA needs ffprobe/ffmpeg; optional rendering uses Modal + Wan 2.2-A14B Diffusers.
metadata:
  author: ravikiran-pro
  version: "1.1.0"
  repository: "https://github.com/ravikiran-pro/wan2.2-lab"
---

# Wan 2.2-A14B Production Skill

Evidence-backed, app-agnostic guide built from official `Wan-Video/Wan2.2` configs, 94 empirical prompt analyses, and measured H100/A100 benchmark iterations (`6.70 → 7.84 → 8.52 → 8.81 / 10`).

## 1. Mode Selection (Never Mix Modes or Silently Fall Back)

Declare one explicit mode per shot **before** writing prompts or generating keyframes:

| Mode | Model | Best For | Prompt Rule |
| --- | --- | --- | --- |
| `t2v` | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | Nature, space/cosmos, architecture, b-roll, claymation, one-off shots with no recurring face | 60-200w prose, ≤4 leading aesthetic tags (`references/prompt-taxonomy.md`) |
| `i2v` | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Recurring named characters, locked wardrobe/props, user photos, real products | **≤100w dynamic-only**: omit static appearance already visible in the keyframe |
| `flf2v` | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` (start+end) | Planned transition connecting two approved frames (`t=0` and `t=1`) | Describe only transition path, motion tempo, and camera bridge |
| `s2v` | `Wan-AI/Wan2.2-S2V-14B` | Single-speaker close-up requiring lip-sync | **Audio-first**: approve one speaker `.wav` per clip (shot/reverse-shot for dialogue) |

**Hard guard:** Apply any forced `i2v` mode **before** keyframe generation, and raise an error if `i2v`/`flf2v` lacks `image_b64` (never silently fall back to `t2v`).

## 2. Official Parameters & Cost-Speed Tradeoff

Full configs and negative prompt baseline: `references/render-params.md` and `references/speed-and-motion.md`.

- **`t2v` (`T2V-A14B`):** `40` steps, `flow_shift=12.0`, `boundary=0.875`, `guidance_scale=4.0`, `guidance_scale_2=3.0`, `81f` (`~5.06s @ 16fps`), `704×1280` (9:16) or `1280×720` (16:9).
- **`i2v` / `flf2v` (`I2V-A14B`):** `40` steps, `flow_shift=5.0`, `boundary=0.900`, `guidance_scale=3.5`, `guidance_scale_2=3.5`, `81f` (`~5.06s @ 16fps`).
- **`balanced_8step` LightX2V LoRA** (`h=0.45, l=1.0`, `cfg=1.0/1.0`): ~5× cheaper (`~$0.15-$0.18` warm/5s on H100), but **measurably dampens motion** (`Motion Δ`: `7.65` T2V vs `3.25` mixed vs `1.65` forced-I2V romantic). Use `20`-step or `40`-step no-LoRA when maximum natural physics matters.
- **Native audio:** `T2V-A14B`, `I2V-A14B`, and `TI2V-5B` output **silent video only**.

## 3. Core Prompt Rules

1. **One shot = ~5s = 1 main action + 1 dominant camera move.** Split `"and then"` chains into separate shots. Match shot count natively: `15s → 3`, `20s → 4`, `30s → 6`, `60s → 12`.
2. **T2V:** Lead with ≤4 controlled tags (*Time, Light Source, Light Intensity, Color Tone, Light Angle, Shot Size, Angle, Composition*). Omit static angle when moving the camera. For 2D/anime/claymation, put the style tag **first** and drop live-action lighting tags.
3. **I2V:** **Never** paste static wardrobe sheets or palettes into `video_prompt`. Keep them in `image_prompt` only; write motion, speed adverbs, expression shift, camera move, and ambient physics in `video_prompt`.
4. **No literary fluff or text.** Ban *"stunning"*, *"masterpiece"*, *"full of vitality"*. Put all exclusions in `negative_prompt` (keep Wan 2.2's default baseline intact). Exclude readable signage/logos and add typography in post.
5. **Voiceover pacing (5s shots):** Target **7-11 spoken words per shot (max 13)** so unhurried narration finishes cleanly inside the clip without spilling across cuts.

## 4. Long-Form Continuity, Audio & Finishing (1-5 Minutes)

Full details: `references/continuity-and-long.md` and `references/empirical-lessons.md`.

- **Character lock:** Generate a master casting portrait (`Qwen-Image-Edit`, `Apache-2.0`) matched to the target aspect ratio (`704×1280` for `9:16`, `1280×720` for `16:9`) and generate keyframes **only for `i2v`/`flf2v` shots** (`i2v_only=true`, skipping `t2v` shots to save GPU time and cost).
- **Seamless chaining:** Cap continuous last-frame chains to **2-4 segments max**. Extract continuation frames as **lossless raw PNG from `frames[-1]` before H.264 encode** (achieved **`0.0` seam luma delta** on `S07→S08`). Never split chained pairs across GPU batches. Drop duplicated `frame 0` when stitching.
- **Conditional `ColorMatch`:** Apply LAB/MKL color matching **only** across cuts with `seam_luma_delta > 4.0` (blind application worsens clean `0.67` seams).
- **Post-finish:** Upscale 2× with **`FlashVSR v1.1`** (`1408×2560` or `2560×1440` 2K, `+$0.09/clip`, pad `+8` frames to prevent tail trim) and interpolate `16 → 24fps` with **`Practical-RIFE`** (`~$0.001-$0.006/clip`).
- **Audio & captions (video-first):**
  1. Fit narration to real shot durations using gentle `ffmpeg atempo <= 1.25` (never hard-slice mid-word).
  2. Lock speaker identity with **`Qwen3-TTS CustomVoice`** (`Ryan` / `Serena`) — never call `VoiceDesign` independently per shot (causes gender/timbre drift).
  3. In `ffmpeg -filter_complex`, use **`asplit=2[vo_sc][vo_mix]`**, match **`aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo`** on both inputs before `sidechaincompress`, and set **`amix=...:normalize=0,alimiter=limit=0.95`** (avoids silent drops and `-6 dB` loudness loss). Never silently swallow mux errors.
  4. **Never** burn raw small-Whisper transcripts as captions (causes typos like *"haired them"*). Align verbatim script text to each scene's RMS active-speech window and break phrases at scene cuts. Scale ASS styles on `min(w/480, h/832)` with `WrapStyle: 0`.

## 5. Honest Model Ceilings

- **Shines at:** Nature/wildlife, space/cosmos, architectural/rainy cinema, fluid/fire/fog physics, claymation/miniatures, product b-roll (`T2V` / single-subject `I2V`).
- **Known limits:** No native audio or live multi-speaker dialogue in `T2V`/`I2V`; `S2V-14B` is single-speaker per clip; macro multi-hand prop swaps (chopsticks, passing cups) occasionally morph.

## 6. Pre-GPU & Post-Render QA Checklists

- **Pre-GPU:** explicit mode, `image_b64` verified for `i2v`, word budget (`60-200w` T2V / `≤100w` I2V), 1 camera move, no double periods (`..`), EXIF transposed (#415), `UMT5-XXL ≤ 512` tokens, 7-11w VO per 5s shot.
- **Post-render:** valid MP4 & `ffprobe` video+audio streams (#416), `mean_volume` audible (`~ -16 to -21 dB`, `max ~ -1 dB`), `black_ratio < 0.05`, `frozen_pair_ratio < 0.15`, captions frame-checked, **measured metrics strictly separated from subjective scores**.

## Reference Modules

| File | Contents |
| --- | --- |
| `references/empirical-lessons.md` | Real measured benchmark data (`6.70 → 8.81/10`), cost telemetry, and every bug/fix learned in production |
| `references/prompt-taxonomy.md` | Official `system_prompt.py` tag vocabulary + 94-prompt empirical patterns + T2V/I2V examples |
| `references/render-params.md` | Exact `T2V-A14B` / `I2V-A14B` Diffusers defaults & official default negative prompt |
| `references/speed-and-motion.md` | `LightX2V` 4-step stiffness trap vs tuned 8-step and 20/40-step settings |
| `references/continuity-and-long.md` | Raw handoff, `FLF2V`, conditional `ColorMatch`, `VACE`, `FlashVSR`/`Practical-RIFE` |
| `references/guardrails.md` | Known Wan 2.2 bugs (#415, #416, VRAM/offload), validation rules, commercial license matrix |
