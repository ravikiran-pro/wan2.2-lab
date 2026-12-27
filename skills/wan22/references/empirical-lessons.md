# Empirical Lessons & Verified Benchmarks (`wan2.2-lab`)

All numbers below come directly from reproducible runs logged under `output/benchmarks/registry.json` (`wan22-1.0.0`, `Modal H100 / A100-80GB / A10`). Measured metrics are strictly separated from subjective reviewer scores.

## Benchmark Progression

| Run | Mode / Post-Finish | Output | Wall (s) | Est. Cost | Motion Δ | Black / Frozen | Score (/10) | Key Lesson |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gate1_t2v_a14b` | `T2V-A14B` (`balanced_8step`) | `704×1280@16fps`, `5.06s` | `234.6` | `$0.28` cold | `7.65` | `0% / 0%` | Gate OK | Base `T2V` produces high natural motion & rain reflections |
| `gate3_mini_short` | `T2V` + `RIFE` + `VoiceDesign` | `704×1280@24fps`, `15.1s` | — | — | — | `0% / 0%` | `6.70` | `VoiceDesign` switched gender mid-video; `WrapStyle:2` clipped captions |
| `cyberpunk_20s_v1` | `6×3s` `I2V` + `RIFE` + `CustomVoice` | `704×1280@24fps`, `19.0s` | `1994` | `$1.02` | `1.44` | `0% / 0.6%` | `7.84` | `6×3s` cut sentences mid-word; low motion; 704p soft |
| `cyberpunk_20s_v2` | `4×5s` mixed + `FlashVSR v1.1` + `RIFE` + `atempo` | `1408×2560@24fps`, `19.2s` | `2361` | `$1.39` | `3.25` | `0% / 0%` | `8.52` (Approved) | Native 5s cadence + `FlashVSR` 2× jumped visual quality & motion (+126%) |
| `romantic_60s_v1` | `12×5s` forced `I2V` + `FlashVSR` + `RIFE` + `Ryan` VO | `1408×2560@24fps`, `57.5s` | `4923` | `$3.23` | `1.65` | `0% / 1.5%` | `8.81` (Approved) | Locked 2 actors across 60s; `S07→S08` chain seam `Δ=0.0`; fixed audio & captions |
| `return_60s_v1` | `12×5s` 16:9 hybrid (`8 T2V + 4 I2V`) + `S01–S02 FlashVSR` + local `1080p24` | `1920×1080@24fps`, `64.5s` | `326` post | `n/a ($0.225 post*)` | `2.31` | `1.1% / 16.6%` | `8.97` (Approved) | Post-rendered title card killed garbled AI text; infinite DoF orbital prompt fixed miniature Earth; `$0.00` local finish |

*`return_60s_v1` raw UI pass was uninstrumented; post-finish stopped after `S01–S02` `FlashVSR v1.1` (`$0.225`) and normalized `S03–S12` locally to `1920×1080@24fps` (`$0.00`). Black ratio `1.1%` reflects the intentional fade-to-black on the `3.6s` `RETURN` end card; frozen ratio `16.6%` reflects the held title card and slow night-sky shots.

## Top Prompting Lessons From `return_60s_v1` (16:9 Widescreen)

- **Never put `"title"` or `"end title"` in positive video prompts.** Wan 2.2 hallucinated garbled glyphs on `S12`; render title cards cleanly in `ffmpeg` post over the last frame.
- **Avoid `"shallow depth of field"` + `"city lights"` on orbital Earth shots.** It produced a miniature toy globe above a skyline; `"infinite depth of field, extreme wide horizontal view filmed from high Earth orbit"` fixed it immediately.
- **Avoid `"cool light travels across face"` directionals on portraits.** It painted a harsh white spotlight patch; use `"even warm amber room light balanced against soft cool blue dusk"`.
- **Avoid `"filaments ... travel along length"` on nebulae.** Wan 2.2 drew glowing wire/network webs; describe diffused dust clouds and natural starlight instead.

## Top 10 Production Bugs Caught & Fixed

1. **Silent `I2V → T2V` fallback:** Keyframe generation ran before `--force-mode i2v`, leaving `image_b64` empty so the worker silently fell back to T2V. **Fix:** Apply `force_mode` before keyframes and raise an error if `i2v`/`flf2v` lacks `image_b64` (unless `continuity_from_prev=True`).
2. **Silent `ffmpeg` audio drop:** Reusing `[vo]` inside `sidechaincompress` and `amix` without `asplit=2` (plus mono `24kHz` vs stereo `48kHz` layout mismatch) failed `ffmpeg`, and a silent fallback copied muted video. **Fix:** `asplit=2[vo_sc][vo_mix]`, matching `aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo`, `normalize=0,alimiter=limit=0.95`, and raise on non-zero exit.
3. **ASR caption typos:** Raw `faster-whisper` `tiny.en` burned typos (*"We missed that as"*, *"camel coat, haired them"*). **Fix:** Align verbatim ground-truth script words to each scene's RMS active-speech window and break phrases at scene boundaries.
4. **Voice gender/timbre drift:** Calling `Qwen3-TTS VoiceDesign` independently per shot randomized voice identity. **Fix:** Lock one `CustomVoice` speaker (`Ryan` / `Serena`) across the entire project and match speaker gender to script POV (`I` / `her` vs `she` / `his`).
5. **Mid-sentence voice truncation:** Hard-slicing `samples[:frames]` on `3.3s` slots clipped lines. **Fix:** Use native 5s shot cadence, target 7-11 spoken words per shot, and apply gentle `ffmpeg atempo <= 1.25` when slightly long.
6. **Blind `ColorMatch` hurting clean seams:** `ColorMatch` degraded a `0.67` raw-PNG continuation seam to `3.40`. **Fix:** Apply `ColorMatch` only when `seam_luma_delta > 4.0`.
7. **Horizontal caption clipping:** `WrapStyle: 2` + oversized fonts clipped narrow 9:16 frames. **Fix:** `WrapStyle: 0`, scale dynamically against `min(w/480, h/832)`, `margin_lr=48`, bold outline/shadow, `80ms` fade, `max_chars=21`.
8. **Multi-shot LoRA adapter crash:** Re-loading LightX2V adapters on a cached pipeline threw `Adapter name already in use`. **Fix:** Track `_wan22_lora_tag` and skip reload when unchanged (call `unload_lora_weights()` before switching tiers).
9. **A100-80GB 40-step VAE decode OOM:** Dual-14B MoE hit `77.8 / 79.3 GiB` during `vae.decode()`. **Fix:** Always call `vae.enable_tiling()` + `enable_model_cpu_offload()` and commit downloaded weights immediately after loading.
10. **FlashVSR tail-frame trim:** `FlashVSR v1.1` trimmed `81 → 77` frames. **Fix:** Pad `+8` tail frames before inference, pass `context_tensor=posi_prompt.pth` explicitly, and compile `block_sparse_attn` with `BLOCK_SPARSE_ATTN_CUDA_ARCHS=80` + `setuptools<81`.

## Multi-Agent Workflow Blueprint

```
intake -> brief -> creative_bible (locked_visual_tokens, negative_prompt, audio POV)
       -> research -> write_script -> script_critic
       -> build_scenes (native 5s cadence, explicit mode=i2v|t2v, 7-11w VO, dynamic-only I2V prompt)
       -> scene_critic -> keyframes (Qwen-Image-Edit master anchor, i2v only)
       -> render (batch_size=6, never split continuity_from_prev pairs)
       -> post_finish (conditional ColorMatch Δ>4.0 -> FlashVSR 2x -> Practical-RIFE 24fps)
       -> video-first TTS (Qwen3-TTS CustomVoice locked speaker, atempo <=1.25)
       -> stereo loudnorm mux (asplit=2, normalize=0) -> verbatim RMS-aligned ASS captions
       -> deterministic clip_qa + ffprobe/volumedetect + subjective review
```
