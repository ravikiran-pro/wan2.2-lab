from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reel_workflow.env import load_env
from reel_workflow.graph import run_workflow
from reel_workflow.llm import api_key
from reel_workflow.package import slugify, write_package
from reel_workflow.policy import script_text
from reel_workflow.schemas import ScenePack, ScriptDraft


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a YouTube Shorts script and scene pack from a topic."
    )
    parser.add_argument("topic", help="Topic for the Short")
    parser.add_argument("--seconds", type=int, default=40, help="Target length, 15 to 120")
    parser.add_argument("--images", action="store_true", help="Generate a 9:16 still for each scene")
    parser.add_argument("--offline", action="store_true", help="Run fixture agents without calling Grok")
    parser.add_argument("--out", default="output", help="Output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    if args.seconds < 15 or args.seconds > 120:
        print("seconds must be between 15 and 120", file=sys.stderr)
        return 2

    offline_mode = args.offline or not api_key()
    if offline_mode and not args.offline:
        print("XAI_API_KEY is not set. Add it to .env or the environment. Running offline fixture mode.", file=sys.stderr)
    if args.images and offline_mode:
        print("Image generation needs a Grok key. Continuing with prompts only.", file=sys.stderr)

    out_root = Path(args.out) / slugify(args.topic)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        state = run_workflow(
            topic=args.topic,
            duration_seconds=args.seconds,
            offline_mode=offline_mode,
            generate_images=args.images and not offline_mode,
            output_dir=str(out_root),
        )
    except Exception as exc:
        print(f"Workflow failed: {exc}", file=sys.stderr)
        return 1
    write_package(state, out_root)

    print(f"Status: {state.get('status')}")
    print(f"Mode: {'offline' if offline_mode else 'grok'}")
    if state.get("script"):
        script = ScriptDraft.model_validate(state["script"])
        print(f"Title: {script.title}")
        print(f"Script: {script_text(script)}")
    if state.get("scenes"):
        scenes = ScenePack.model_validate(state["scenes"])
        print(f"Scenes: {len(scenes.scenes)} totaling {scenes.total_seconds}s")
    else:
        print("Scenes: not generated")
    print(f"Package: {out_root}")
    if state.get("errors"):
        print("Notes:")
        for error in state["errors"]:
            print(f"- {error}")
    return 0 if state.get("status") == "awaiting_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
