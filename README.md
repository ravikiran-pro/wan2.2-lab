![wan2.2-lab](assets/hero-banner.jpg)

# wan2.2-lab

[![CI](https://github.com/ravikiran-pro/wan2.2-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ravikiran-pro/wan2.2-lab/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Live Demos](https://img.shields.io/badge/Demos-GitHub%20Pages-f59e0b.svg)](https://ravikiran-pro.github.io/wan2.2-lab/)

An experimental video studio for **Wan 2.2-A14B**. Plan a sequence of shots, generate clips from text or reference images, then add narration and captions. The project includes a FastAPI web interface, a LangGraph workflow, a standalone MCP server and a reusable agent skill.

[Watch the demos](https://opensource.arkalabs.xyz/wan2.2-lab/#demos) · [Compare benchmark runs](#benchmarks) · [Contribute an experiment](#contributing)

**Start without a GPU.** After setup, the offline CLI example below runs the planning workflow with fixtures. Generating new video with the main render pipeline requires GPU access and can incur charges.

## Quickstart

Requires Python 3.11+, `ffmpeg`, and an `XAI_API_KEY` for Grok-backed script/research/critic steps. Use `--offline` on the CLI to test without an API key.

```bash
git clone https://github.com/ravikiran-pro/wan2.2-lab.git
cd wan2.2-lab
./scripts/setup-reels.sh
cp .env.example .env
# Add XAI_API_KEY=your-key to .env

./scripts/studio.sh
# Open http://127.0.0.1:4317
```

Run the CLI directly:

```bash
# Offline fixture run (no API key required)
.venv/bin/python -m reel_workflow "Earth before dawn" --seconds 60 --offline

# Live Grok planning run
.venv/bin/python -m reel_workflow "Earth before dawn" --seconds 60

# Automated test suite
.venv/bin/python -m unittest discover -s tests -v
```

## Benchmarks

[![RETURN — Somewhere in the Universe preview (click for full 1080p video with stereo audio)](assets/return-preview.gif)](https://ravikiran-pro.github.io/wan2.2-lab/#demos)

*Click the animated preview above to stream full-resolution `1080p24` and `2K` videos with stereo audio on the [GitHub Pages showcase](https://ravikiran-pro.github.io/wan2.2-lab/#demos), or download `return_60s_v1_final.mp4` directly from [Releases v1.0.0](https://github.com/ravikiran-pro/wan2.2-lab/releases/download/v1.0.0/return_60s_v1_final.mp4).*

![wan2.2-lab benchmark chart](assets/benchmarks-chart.png)

Measured metrics (resolution, FPS, motion delta, seam delta, GPU seconds, estimated USD cost) are strictly separated from subjective reviewer scores in `output/benchmarks/registry.json`. Demo videos are hosted as [v1.0.0 release assets](https://github.com/ravikiran-pro/wan2.2-lab/releases/tag/v1.0.0) so git clones stay small.

| Run | Profile | Output | Est. Cost | Score | Demo Video |
| --- | --- | --- | ---: | ---: | --- |
| `return_60s_v1` | Hybrid `16:9` (`8 T2V + 4 I2V-A14B`), `Qwen-Image-Edit`, `S01–S02 FlashVSR/RIFE`, local `1080p24`, `Qwen3-TTS Ryan`, `space_drone` | `1920x1080` @ `24fps`, `64.5s` | `$0.225` post* | `8.97 / 10` | [Watch / Download (54 MB)](https://github.com/ravikiran-pro/wan2.2-lab/releases/download/v1.0.0/return_60s_v1_final.mp4) |
| `romantic_60s_v1` | Forced `I2V-A14B` (`balanced_8step`), `Qwen-Image-Edit`, `FlashVSR v1.1`, `RIFE`, `Qwen3-TTS Ryan` | `1408x2560` @ `24fps`, `57.5s` | `$3.23` | `8.81 / 10` | [Watch / Download (76 MB)](https://github.com/ravikiran-pro/wan2.2-lab/releases/download/v1.0.0/romantic_60s_v1_final.mp4) |
| `cyberpunk_20s_v2` | Mixed `I2V`/`T2V-A14B` (`balanced_8step`), `FlashVSR v1.1`, `RIFE`, `Qwen3-TTS` | `1408x2560` @ `24fps`, `19.2s` | `$1.39` | `8.52 / 10` | [Watch / Download (34 MB)](https://github.com/ravikiran-pro/wan2.2-lab/releases/download/v1.0.0/cyberpunk_20s_v2_final.mp4) |

\*`return_60s_v1` raw UI pass was not auto-instrumented; post-finish stopped after `S01–S02` `FlashVSR v1.1` (`$0.225`) and normalized `S03–S12` locally to `1920x1080@24fps` (`$0.00`).

Key measured findings:
- `return_60s_v1`: 12/12 clip success (5 prompted re-rolls for framing/text hygiene), `S08->S09` locked actress seam `Δ=0.40`, `Motion Δ=2.31`, `-19.7 dB` mean / `-1.0 dB` peak stereo audio, 22 verbatim widescreen captions, and a post-rendered `3.6s` `RETURN` end card (`1.1%` black ratio from final fade-out).
- `romantic_60s_v1`: 12/12 clip success (0 retries), `S07->S08` lossless raw-PNG chain seam `Δ=0.0`, `0%` black frames, `-20.6 dB` mean / `-1.1 dB` peak stereo audio with verbatim RMS-aligned captions.
- `cyberpunk_20s_v2`: 4/4 clip success (0 retries), `Motion Δ=3.25` (+126% over `v1`), `0%/0%` black/frozen frames, `-17.1 dB` mean / `-1.1 dB` peak stereo audio.
- Full local logs and intermediate renders load inside the Studio UI under **Saved benchmark history**.

## GPU Setup

### Modal (recommended)

Modal runs full `Wan2.2-A14B` weights on `H100` or `A100-80GB` GPUs. Downloaded weights cache on the shared `shorts-wan-cache` volume across deploys.

```bash
.venv/bin/modal setup
.venv/bin/modal deploy modal_app/wan_video.py    # T2V-A14B & I2V-A14B (H100 / A100-80GB / L4)
.venv/bin/modal deploy modal_app/image_gen.py    # Qwen-Image-Edit keyframes (A100-80GB)
.venv/bin/modal deploy modal_app/post_finish.py  # FlashVSR v1.1 + Practical-RIFE + ColorMatch
.venv/bin/modal deploy modal_app/tts_qwen.py     # Qwen3-TTS-12Hz-1.7B CustomVoice (L4/A10)
```

Measured H100 warm clip cost (`balanced_8step`):
- `I2V-A14B` / `T2V-A14B` (~5s, `704x1280@16fps`): `~$0.15-$0.18` (`~130-145s`)
- `FlashVSR v1.1` 2x upscale: `~$0.09/clip`
- `Practical-RIFE` (`16 -> 24fps`): `~$0.001-$0.006/clip`
- `Qwen3-TTS 1.7B` batch (12 shots): `~$0.02`

### Kaggle (free `2xT4` drafts)

Full unquantized `Wan2.2-A14B` needs ~40-80 GB VRAM, so Kaggle's free `T4` GPUs (`16 GB` each) target `Wan2.2-TI2V-5B` drafts rather than full `A14B` with `FlashVSR`.

```bash
export KAGGLE_API_TOKEN=your-token
# Or save to ~/.kaggle/access_token with chmod 600
kaggle quota
```

In the Studio UI, choose `Kaggle T4 · Wan2.2-5B (free legacy draft)` under Video generation.

### Hugging Face (weights, Spaces, and Endpoints)

All active runtime weights live publicly on Hugging Face under Apache-2.0 or MIT:

- Video: `Wan-AI/Wan2.2-T2V-A14B-Diffusers`, `Wan-AI/Wan2.2-I2V-A14B-Diffusers`
- Distillation LoRA: `lightx2v/Wan2.2-Distill-Loras`
- Keyframes: `Qwen/Qwen-Image`, `Qwen/Qwen-Image-Edit`
- Upscale and FPS: `JunhaoZhuang/FlashVSR-v1.1`, `MonsterMMORPG/Practical-RIFE`
- Narration: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`

Set `HF_TOKEN` to speed up downloads when running locally, on Hugging Face Spaces (`A10G`/`A100`), or on Inference Endpoints:

```bash
export HF_TOKEN=hf_xxx
```

Official `Wan2.2-A14B` Diffusers defaults (`flow_shift`, `guidance_scale_2`, `boundary_ratio`, negative prompt baseline) are documented in [render-params.md](skills/wan22/references/render-params.md).

## Web UI Workflow

Open `http://127.0.0.1:4317` after `./scripts/studio.sh`:

1. Click **New workflow**, set a name, topic, shot fields, and duration (`15s`-`120s`, native 5-second cadence: `20s -> 4`, `60s -> 12`).
2. Review the Creative Bible, script, critic notes, and per-scene mode (`i2v` for recurring characters/props, `t2v` for nature/space/b-roll).
3. For `i2v` projects, click **Generate consistent keyframes (Modal Qwen)**.
4. Under **Voiceover, ambience & captions**, pick `Qwen3-TTS 1.7B` (`Ryan` or `Serena`) or free local `Kokoro 82M`, select procedural ambience (`Auto`, `Nature wind & ocean`, `Space cosmic drone`, `Rain + warm pad`, `Night rain`, or `None`), and generate.
5. Under **Video generation**, pick the render profile (`H100 balanced 8-step`, `H100 20-step no-LoRA`, `A100 40-step gold`, or `L4 5B / Kaggle T4`), aspect ratio (`9:16` or `16:9`), and post-finish checkboxes (`FlashVSR v1.1 2x`, `Practical-RIFE 24fps`, conditional `ColorMatch`).

Saved runs from `output/benchmarks/` appear directly below **Your workflows** with inline video players, score badges, cost metadata, and completed graph steps. Live execution logs stream to the terminal running `./scripts/studio.sh`.

## Standalone `wan22` Skill and MCP Server

`skills/wan22/` and `reel_workflow/wan22_mcp.py` run standalone with no dependency on the web app, `.env`, or Modal credentials (Modal is only imported if you call `wan22_render_clip`).

```bash
# Install the Wan 2.2 skill into Claude Code, Antigravity, Cursor, or Codex
npx -y skills add ravikiran-pro/wan2.2-lab --skill wan22

# Or copy directly with git sparse-checkout
git clone --depth 1 --filter=blob:none --sparse https://github.com/ravikiran-pro/wan2.2-lab.git /tmp/wan22-skill
cd /tmp/wan22-skill && git sparse-checkout set skills/wan22
cp -r skills/wan22 ~/.agents/skills/wan22
```

MCP stdio configuration (works from any working directory; keep the `.venv/bin/python` path):

```json
{
  "mcpServers": {
    "wan22": {
      "command": "/path/to/wan2.2-lab/.venv/bin/python",
      "args": ["/path/to/wan2.2-lab/reel_workflow/wan22_mcp.py"]
    }
  }
}
```

Tools exposed by `wan22_mcp.py`: `wan22_get_skill`, `wan22_validate_prompt`, `wan22_build_i2v_prompt`, `wan22_compose_negative`, `wan22_preflight_spec`, `wan22_inspect_clip`, and optional `wan22_render_clip`.

Skill modules:
- `SKILL.md`: mode routing (`t2v`, `i2v`, `flf2v`, `s2v`), prompt rules, and pre-GPU QA checklists
- `references/empirical-lessons.md`: measured benchmarks (`6.70 -> 8.81/10`), cost telemetry, and top 10 production bug fixes
- `references/prompt-taxonomy.md`: official Wan 2.2 tag vocabulary and 94-prompt empirical patterns
- `references/render-params.md`: Diffusers defaults and default negative prompt
- `references/speed-and-motion.md`: `LightX2V` 4-step stiffness trap vs tuned 8-step and 20/40-step settings
- `references/continuity-and-long.md`: lossless raw-PNG handoff, conditional `ColorMatch`, `FlashVSR`, `RIFE`
- `references/guardrails.md`: known Wan 2.2 issues (`#415`, `#416`, VRAM offload) and license matrix

## Planning Models (Grok and Alternatives)

- Default planner: Grok (`grok-4.7` via `XAI_API_KEY` in `reel_workflow/llm.py`) handles intake, brief, web-search research, scriptwriting, critic loops, and scene breakdown.
- Original fiction option: `modal_fiction` runs `Qwen2.5-7B-Instruct-AWQ` on Modal (`modal_app/story_planner.py`) without external research calls.
- Offline mode: `--offline` uses local fixture output for smoke testing with no API key.

## Project Structure

- `assets/`: README hero banner and benchmark chart PNG
- `skills/wan22/`: standalone Wan 2.2-A14B agent skill (`npx skills add` root discovery)
- `reel_workflow/web.py`: FastAPI backend, run controls, and `/api/benchmarks` disk history endpoints
- `reel_workflow/static/`: browser UI (`index.html`, `app.js`, `app.css`)
- `reel_workflow/graph.py`: LangGraph multi-agent workflow and critic rewrite loops
- `reel_workflow/modal_video.py`: Modal orchestration, profiles, aspect ratios, and post-finish chaining
- `reel_workflow/audio_mix.py`: `Qwen3-TTS`/`Kokoro` synthesis, ducked stereo ambience (`-16 LUFS`), and verbatim RMS-aligned ASS captions
- `reel_workflow/wan22_mcp.py`: standalone Apache-2.0 MCP server
- `modal_app/`: deployable Modal GPU workers (`wan_video.py`, `image_gen.py`, `post_finish.py`, `tts_qwen.py`, `story_planner.py`)
- `scripts/`: setup, Studio launcher, and end-to-end benchmark runner
- `tests/`: automated unit tests (`33` tests)

## Limitations

- `Wan2.2-T2V-A14B` and `Wan2.2-I2V-A14B` generate silent video only; narration and ambience are mixed in post.
- Simultaneous multi-speaker dialogue inside a single frame is not supported (`Wan2.2-S2V-14B` drives one speaking face per shot).
- Complex macro hand-to-prop interactions (chopsticks, passing paper cups) can occasionally morph.
- `balanced_8step` (`LightX2V` LoRA) reduces GPU cost roughly 5x but dampens motion compared to `h100_a14b_20step` or `a100_a14b` (40 steps, no LoRA).
- `Wan 2.2-A14B` works best on atmospheric cinema, nature/wildlife, space/cosmos, sweeping architecture, rain/fire/fog physics, stylized claymation, and product b-roll.

## Contributing

One open question is how to keep motion natural when one shot continues into the next. Try comparing two versions of the same transition. Start one from the previous clip’s final frame and the other from a fresh reference image. Keep the prompt, seed and render profile fixed where possible.

Share a short side-by-side clip or a few frames in a [GitHub issue](https://github.com/ravikiran-pro/wan2.2-lab/issues/new). Include the model, render settings and what changed in the character’s appearance or movement. Label cost estimates separately from measured GPU time.

No GPU? Try the offline quickstart and report any missing steps with your OS, Python version and the error message. Remove credentials from logs before posting.

## License

Code is licensed under the [Apache License 2.0](LICENSE). Active runtime models use commercial-friendly permissive licenses: `Wan2.2` (Apache-2.0), `LightX2V` (Apache-2.0), `Qwen-Image` / `Qwen-Image-Edit` (Apache-2.0), `FlashVSR` (Apache-2.0), `Practical-RIFE` (MIT), `Qwen3-TTS` (Apache-2.0), and `Kokoro-82M` (Apache-2.0). Non-commercial weights (`MMAudio v2`, `FLUX.1-dev`) and `GPL-3.0` repos are excluded from the default pipeline.
