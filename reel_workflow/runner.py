from __future__ import annotations

import json
import time
from pathlib import Path
from collections.abc import Callable, Iterator

from contextlib import nullcontext
from reel_workflow.fiction import planner_session
from reel_workflow.graph import (
    brief_node,
    build_scenes_node,
    intake_node,
    needs_human_node,
    package_node,
    ready_node,
    research_node,
    route_after_scenes,
    route_after_script,
    scene_critic_node,
    script_critic_node,
    visual_node,
    write_script_node,
)

NODES = {
    "intake": intake_node,
    "brief": brief_node,
    "research": research_node,
    "write_script": write_script_node,
    "script_critic": script_critic_node,
    "build_scenes": build_scenes_node,
    "visuals": visual_node,
    "scene_critic": scene_critic_node,
    "ready": ready_node,
    "needs_human": needs_human_node,
    "package": package_node,
}

AFTER = {
    "intake": "brief",
    "brief": "research",
    "research": "write_script",
    "write_script": "script_critic",
    "build_scenes": "visuals",
    "visuals": "scene_critic",
    "ready": "package",
    "needs_human": "package",
    "package": "",
}


def successor(node: str, state: dict) -> str:
    if node == "script_critic":
        return route_after_script(state)
    if node == "scene_critic":
        return route_after_scenes(state)
    return AFTER.get(node, "")


def next_node(last_node: str, state: dict) -> str:
    if not last_node:
        return "intake"
    return successor(last_node, state)


def iter_workflow(
    state: dict,
    start: str = "intake",
    should_pause: Callable[[], bool] | None = None,
) -> Iterator[tuple[str, dict]]:
    node = start
    current = dict(state)
    use_modal = state.get("planner") == "modal_fiction" and not state.get("offline")
    def record_stage(stage, status, elapsed=0.0):
        if not use_modal or not current.get("output_dir"):
            return
        path = Path(current["output_dir"]) / "planning-events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"time": time.time(), "stage": stage, "status": status,
                                  "elapsed_seconds": round(elapsed, 2)}) + "\n")

    with planner_session() if use_modal else nullcontext():
        while node:
            if should_pause and should_pause():
                return
            started = time.monotonic()
            record_stage(node, "started")
            try:
                patch = NODES[node](current)
            except Exception:
                record_stage(node, "failed", time.monotonic() - started)
                raise
            record_stage(node, "completed", time.monotonic() - started)
            current.update(patch)
            yield node, dict(current)
            if should_pause and should_pause():
                return
            node = successor(node, current)
