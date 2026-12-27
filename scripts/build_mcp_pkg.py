#!/usr/bin/env python3
"""Build a standalone, zero-bloat PyPI wheel + sdist for `wan22-mcp` from the single-source repo files."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "dist" / "_wan22_mcp_src"
OUT_DIST = ROOT / "dist"
VERSION = "1.0.0"

PYPROJECT = f"""[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "wan22-mcp"
version = "{VERSION}"
description = "Standalone Apache-2.0 MCP server and skill for Alibaba Wan 2.2-A14B (T2V/I2V)."
readme = "README.md"
license = {{ text = "Apache-2.0" }}
requires-python = ">=3.11"
authors = [{{ name = "ravikiran-pro" }}]
keywords = ["mcp", "wan22", "wan-2.2", "ai-video", "t2v", "i2v", "prompt-engineering"]
dependencies = [
  "mcp>=2.0",
  "pydantic>=2",
]

[project.urls]
Homepage = "https://ravikiran-pro.github.io/wan2.2-lab/"
Repository = "https://github.com/ravikiran-pro/wan2.2-lab"
Issues = "https://github.com/ravikiran-pro/wan2.2-lab/issues"

[project.scripts]
wan22-mcp = "wan22_mcp.server:main"

[tool.hatch.build.targets.wheel]
packages = ["src/wan22_mcp"]

[tool.hatch.build.targets.sdist]
include = ["pyproject.toml", "README.md", "LICENSE", "src/"]
"""

PKG_README = f"""# wan22-mcp

mcp-name: io.github.ravikiran-pro/wan22-mcp

Standalone Apache-2.0 MCP server and reusable skill for Alibaba **Wan 2.2-A14B** (`T2V-A14B` and `I2V-A14B`).
Part of **[wan2.2-lab](https://github.com/ravikiran-pro/wan2.2-lab)** — live demos at https://ravikiran-pro.github.io/wan2.2-lab/.

Runs over local stdio with **zero GPU, `.env`, or web-app dependencies** (Modal is imported lazily only if you call `wan22_render_clip`).

## Quickstart (`uvx`)

```json
{{
  "mcpServers": {{
    "wan22": {{
      "command": "uvx",
      "args": ["wan22-mcp"]
    }}
  }}
}}
```

## Tools (7)
- `wan22_get_skill` — loads the full `wan22` skill + empirical lessons and references
- `wan22_validate_prompt` — checks prompts against Wan 2.2-A14B constraints
- `wan22_build_i2v_prompt` — builds dynamic-only motion prompts for `I2V-A14B`
- `wan22_compose_negative` — composes baseline + task-specific negative prompts
- `wan22_preflight_spec` — checks resolution, frame count (`4n+1`), FPS, steps, CFG, and `flow_shift`
- `wan22_inspect_clip` — runs deterministic `ffprobe`/`ffmpeg` QA (requires `ffmpeg` on `PATH`)
- `wan22_render_clip` — optional Modal GPU render (requires `modal` + deployed `shorts-wan-video`)

License: Apache-2.0.
"""


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    pkg_dir = STAGE / "src" / "wan22_mcp"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIST.mkdir(parents=True, exist_ok=True)

    # Copy single-source modules into standalone package namespace
    shutil.copy2(ROOT / "LICENSE", STAGE / "LICENSE")
    (STAGE / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (STAGE / "README.md").write_text(PKG_README, encoding="utf-8")
    (pkg_dir / "__init__.py").write_text(f'__version__ = "{VERSION}"\n', encoding="utf-8")

    # Copy pure standalone helper modules unchanged
    for mod in ("wan_prompts.py", "clip_qa.py", "skills.py"):
        src_text = (ROOT / "reel_workflow" / mod).read_text(encoding="utf-8")
        if mod == "skills.py":
            # Point ROOT_SKILLS_DIR at bundled `wan22_mcp/skills`
            src_text = src_text.replace(
                'ROOT_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"',
                'ROOT_SKILLS_DIR = Path(__file__).resolve().parent / "skills"',
            )
        (pkg_dir / mod).write_text(src_text, encoding="utf-8")

    # Copy server module & rewrite relative package imports to `wan22_mcp`
    server_text = (ROOT / "reel_workflow" / "wan22_mcp.py").read_text(encoding="utf-8")
    server_text = server_text.replace("from reel_workflow.", "from wan22_mcp.")
    (pkg_dir / "server.py").write_text(server_text, encoding="utf-8")

    # Bundle standalone `skills/wan22/` reference docs inside the wheel
    shutil.copytree(ROOT / "skills" / "wan22", pkg_dir / "skills" / "wan22")

    # Build wheel + sdist via `uv build`
    uv = shutil.which("uv")
    if not uv:
        sys.exit("uv is required to build wan22-mcp (https://docs.astral.sh/uv/)")
    subprocess.run([uv, "build", "--out-dir", str(OUT_DIST)], cwd=str(STAGE), check=True)
    shutil.rmtree(STAGE, ignore_errors=True)
    print("\nBuilt artifacts in dist/:")
    for p in sorted(OUT_DIST.glob("wan22_mcp-*")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
