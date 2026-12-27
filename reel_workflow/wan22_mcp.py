"""Standalone, app-agnostic Wan 2.2-A14B MCP Server (Apache-2.0).

Exposes validated Wan 2.2 skills, prompt engineering rules, render preflight,
optional Modal execution helpers, and post-render clip QA over MCP stdio.
Runs standalone from any working directory without .env, web UI, or GPU credentials.

Run directly:
    python /path/to/wan2.2-lab/reel_workflow/wan22_mcp.py
    python -m reel_workflow.wan22_mcp
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

# Allow standalone execution from any working directory (e.g. MCP stdio clients).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mcp.server.mcpserver import MCPServer

from reel_workflow.clip_qa import inspect_clip, seam_luma_delta
from reel_workflow.skills import load_skill_with_refs
from reel_workflow.wan_prompts import (
    compose_negative_prompt,
    detect_camera_moves,
    make_i2v_motion_prompt,
    validate_wan_prompt,
)

mcp = MCPServer("wan22-a14b")

GPU_RATES_PER_SEC = {
    "H100": 0.001192,
    "A100-80GB": 0.000747,
    "A10G": 0.000275,
    "L4": 0.000206,
}


@mcp.tool()
def wan22_get_skill(sections: str = "all") -> str:
    """Return the unified Wan 2.2-A14B SKILL.md and optional reference modules.

    Args:
        sections: 'all', 'core', or comma-separated reference names
                  (prompt-taxonomy, render-params, speed-and-motion, continuity-and-long, guardrails).
    """
    raw = (sections or "all").strip().lower()
    if raw == "all":
        return load_skill_with_refs("wan22")
    if raw == "core":
        return load_skill_with_refs("wan22", [])
    refs = [part.strip() for part in raw.split(",") if part.strip()]
    return load_skill_with_refs("wan22", refs)


@mcp.tool()
def wan22_validate_prompt(prompt: str, mode: str = "t2v") -> str:
    """Validate a prompt against official Wan 2.2-A14B rules for t2v, i2v, or flf2v."""
    issues = validate_wan_prompt(prompt, mode=mode)
    return json.dumps(
        {
            "ok": not issues,
            "mode": mode,
            "word_count": len((prompt or "").split()),
            "camera_moves_detected": detect_camera_moves(prompt),
            "issues": issues,
        },
        indent=2,
    )


@mcp.tool()
def wan22_build_i2v_prompt(action: str, framing_and_camera: str, environment_motion: str = "") -> str:
    """Construct a clean dynamic-only I2V-A14B motion prompt (strips static bloat & double punctuation)."""
    prompt = make_i2v_motion_prompt(action, framing_and_camera, environment_motion)
    issues = validate_wan_prompt(prompt, mode="i2v")
    return json.dumps({"prompt": prompt, "ok": not issues, "issues": issues}, indent=2)


@mcp.tool()
def wan22_compose_negative(custom_negative: str = "", extra_exclusions: str = "") -> str:
    """Compose a deduplicated negative prompt preserving Wan 2.2's tuned official baseline."""
    return compose_negative_prompt(custom_negative, extra_exclusions)


@mcp.tool()
def wan22_preflight_spec(
    mode: str = "t2v",
    width: int = 704,
    height: int = 1280,
    num_frames: int = 81,
    steps: int = 40,
    gpu: str = "A100-80GB",
) -> str:
    """Validate dimensions/frame alignment and return official A14B parameters & estimated cost."""
    is_i2v = mode.lower() in {"i2v", "flf2v"}
    w = max(256, (int(width) // 32) * 32)
    h = max(256, (int(height) // 32) * 32)
    f = max(17, int(num_frames))
    if (f - 1) % 4 != 0:
        f = ((f - 1) // 4) * 4 + 1
    warnings = []
    if w != width or h != height:
        warnings.append(f"Adjusted dimensions from {width}x{height} to 32-aligned {w}x{h}.")
    if f != num_frames:
        warnings.append(f"Adjusted num_frames from {num_frames} to 4k+1 compliant {f}.")
    if steps < 30:
        warnings.append(f"steps={steps} is below Wan 2.2 base sweet spot (40); use only with tuned LightX2V LoRA.")
    spec: dict[str, Any] = {
        "mode": mode.lower(),
        "model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers" if is_i2v else "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "width": w,
        "height": h,
        "num_frames": f,
        "fps": 16,
        "duration_seconds": round(f / 16.0, 2),
        "num_inference_steps": int(steps),
        "flow_shift": 5.0 if is_i2v else 12.0,
        "boundary_ratio": 0.900 if is_i2v else 0.875,
        "guidance_scale": 3.5 if is_i2v else 4.0,
        "guidance_scale_2": 3.5 if is_i2v else 3.0,
        "gpu": gpu,
        "gpu_rate_per_sec_usd": GPU_RATES_PER_SEC.get(gpu, GPU_RATES_PER_SEC["A100-80GB"]),
        "warnings": warnings,
    }
    return json.dumps(spec, indent=2)


@mcp.tool()
def wan22_inspect_clip(clip_path: str, expected_duration: float = 0.0, prev_clip_path: str = "") -> str:
    """Run deterministic QA (0-byte, streams, black/frozen frames, optional seam luminance jump)."""
    report = inspect_clip(Path(clip_path), expected_duration=expected_duration or None)
    if prev_clip_path:
        report["seam_luma_delta"] = seam_luma_delta(Path(prev_clip_path), Path(clip_path))
    return json.dumps(report, indent=2)


@mcp.tool()
def wan22_render_clip(
    prompt: str,
    output_mp4: str,
    mode: str = "t2v",
    image_path: str = "",
    negative_prompt: str = "",
    steps: int = 8,
    lora_tier: str = "balanced_8step",
    gpu: str = "H100",
    seed: int = 42,
    width: int = 704,
    height: int = 1280,
    num_frames: int = 81,
) -> str:
    """Validate prompt and render a single Wan 2.2-A14B clip via deployed Modal shorts-wan-video.

    All other tools in this MCP server run locally with zero GPU or Modal credentials.
    """
    issues = validate_wan_prompt(prompt, mode=mode)
    if issues:
        return json.dumps({"ok": False, "stage": "prompt_validation", "issues": issues}, indent=2)

    try:
        import modal
    except ImportError:
        return json.dumps(
            {
                "ok": False,
                "stage": "dependency_check",
                "issues": ["Optional dependency 'modal' is not installed. Run: pip install modal && modal setup"],
            },
            indent=2,
        )

    is_i2v = mode.lower() in {"i2v", "flf2v"}
    use_lora = lora_tier if lora_tier in {"balanced_8step", "none"} else "balanced_8step"
    cfg_val = 1.0 if use_lora == "balanced_8step" else (3.5 if is_i2v else 4.0)
    cfg2_val = 1.0 if use_lora == "balanced_8step" else (3.5 if is_i2v else 3.0)
    scene: dict[str, Any] = {
        "id": Path(output_mp4).stem,
        "mode": mode.lower(),
        "prompt": prompt,
        "negative_prompt": compose_negative_prompt(negative_prompt),
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "fps": 16,
        "num_inference_steps": steps,
        "flow_shift": 5.0 if is_i2v else 12.0,
        "guidance_scale": cfg_val,
        "guidance_scale_2": cfg2_val,
        "boundary_ratio": 0.900 if is_i2v else 0.875,
        "lora_tier": use_lora,
        "seed": seed,
    }
    if is_i2v:
        img_file = Path(image_path)
        if not img_file.is_file():
            return json.dumps({"ok": False, "stage": "input_check", "issues": [f"Missing image_path: {image_path}"]}, indent=2)
        scene["image_b64"] = base64.b64encode(img_file.read_bytes()).decode("ascii")

    fn_name = "render_h100_a14b" if gpu.upper().startswith("H100") else "render_a100_a14b"
    fn = modal.Function.from_name("shorts-wan-video", fn_name)
    res = fn.remote([scene])[0]
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(res["mp4_b64"]))
    last_png = ""
    if res.get("last_frame_png_b64"):
        png_path = out_path.with_name(f"{out_path.stem}_last.png")
        png_path.write_bytes(base64.b64decode(res["last_frame_png_b64"]))
        last_png = str(png_path)
    qa = inspect_clip(out_path)
    return json.dumps(
        {
            "ok": qa["ok"],
            "output_mp4": str(out_path),
            "last_frame_png": last_png,
            "metrics": res.get("metrics", {}),
            "qa": qa,
        },
        indent=2,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
