from __future__ import annotations

import json
import re
from pathlib import Path

from reel_workflow.graph import WorkflowState
from reel_workflow.policy import script_text
from reel_workflow.schemas import ScenePack, ScriptDraft


def slugify(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug[:60] or "short"


def write_package(state: WorkflowState, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    script = ScriptDraft.model_validate(state["script"]) if state.get("script") else None
    scenes = ScenePack.model_validate(state["scenes"]) if state.get("scenes") else None

    (root / "package.json").write_text(
        json.dumps(
            {
                "topic": state.get("topic"),
                "planner": state.get("planner", "grok"),
                "status": state.get("status"),
                "offline": state.get("offline"),
                "duration_seconds": state.get("duration_seconds"),
                "brief": state.get("brief"),
                "creative_bible": state.get("creative_bible"),
                "research": state.get("research"),
                "script": state.get("script"),
                "script_critic": state.get("script_critic"),
                "scenes": state.get("scenes"),
                "scene_critic": state.get("scene_critic"),
                "errors": state.get("errors") or [],
                "next_step": "Review the script and scenes. Video generation is not part of this package.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if script:
        lines = [
            f"# {script.title}",
            "",
            f"Hook: {script.hook}",
            f"Payoff: {script.payoff}",
            "",
            "## Spoken script",
            "",
        ]
        for line in script.lines:
            claim = f" [{', '.join(line.claim_ids)}]" if line.claim_ids else ""
            lines.append(f"- ({line.role}) {line.text}{claim}")
        lines.extend(["", "## Description", "", script.description, "", " ".join(f"#{tag}" for tag in script.hashtags)])
        (root / "script.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (root / "script.txt").write_text(script_text(script) + "\n", encoding="utf-8")

    if scenes:
        rows = [
            "# Scene sheet",
            "",
            "| # | Start | Sec | Role | Voiceover | On-screen text | Shot | Visual |",
            "|---|---:|---:|---|---|---|---|---|",
        ]
        for scene in scenes.scenes:
            rows.append(
                "| {n} | {start} | {dur} | {role} | {vo} | {text} | {shot} | {visual} |".format(
                    n=scene.number,
                    start=scene.start_second,
                    dur=scene.duration_seconds,
                    role=scene.role,
                    vo=scene.voiceover.replace("|", "/"),
                    text=scene.on_screen_text.replace("|", "/"),
                    shot=scene.shot.replace("|", "/"),
                    visual=scene.visual.replace("|", "/"),
                )
            )
        (root / "scenes.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (root / "scenes.json").write_text(scenes.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if state.get("creative_bible"):
        (root / "creative_bible.json").write_text(json.dumps(state["creative_bible"], indent=2) + "\n", encoding="utf-8")

    return root
