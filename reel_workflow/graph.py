from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from reel_workflow import fiction, offline
from reel_workflow.images import generate_still
from reel_workflow.llm import research_with_search, structured
from reel_workflow.policy import (
    deterministic_scene_issues,
    deterministic_script_issues,
    merge_critic,
    script_text,
    split_negative_instructions,
)
from reel_workflow.schemas import Brief, CreativeBible, CriticReport, ResearchPack, ScenePack, ScriptDraft
from reel_workflow.skills import load_skill, load_skill_with_refs, load_upstream, skill_prompt
from reel_workflow.timing import target_scene_count, word_budget
from reel_workflow.wan_prompts import compose_negative_prompt, validate_wan_prompt

MAX_REVISIONS = 3


class WorkflowState(TypedDict, total=False):
    topic: str
    planner: Literal["grok", "modal_fiction"]
    workflow_name: str
    subject: str
    action: str
    setting: str
    shot_type: str
    camera_move: str
    lighting: str
    style: str
    avoid: str
    duration_seconds: int
    offline: bool
    generate_images: bool
    output_dir: str
    story: dict
    brief: dict
    creative_bible: dict
    research: dict
    script: dict
    script_critic: dict
    scenes: dict
    scene_critic: dict
    revision_count: int
    scene_revision_count: int
    status: str
    errors: list[str]


class WorkflowInput(TypedDict, total=False):
    topic: str
    planner: Literal["grok", "modal_fiction"]
    workflow_name: str
    subject: str
    action: str
    setting: str
    shot_type: str
    camera_move: str
    lighting: str
    style: str
    avoid: str
    duration_seconds: int
    generate_images: bool
    offline: bool


def _brief(state: WorkflowState) -> Brief:
    return Brief.model_validate(state["brief"])


def _creative_bible(state: WorkflowState) -> CreativeBible | None:
    raw = state.get("creative_bible")
    if not raw:
        return None
    return CreativeBible.model_validate(raw)


def creative_bible_block(state: WorkflowState) -> str:
    bible = _creative_bible(state)
    if not bible:
        return ""
    return f"Creative Bible (immutable visual & audio continuity contract):\n{bible.model_dump_json(indent=2)}"


def _research(state: WorkflowState) -> ResearchPack:
    return ResearchPack.model_validate(state["research"])


def _script(state: WorkflowState) -> ScriptDraft:
    return ScriptDraft.model_validate(state["script"])


def _scenes(state: WorkflowState) -> ScenePack:
    return ScenePack.model_validate(state["scenes"])


def direction_block(state: WorkflowState) -> str:
    fields = [
        ("Subject", state.get("subject")),
        ("Action", state.get("action")),
        ("Setting", state.get("setting")),
        ("Shot type", state.get("shot_type")),
        ("Camera move", state.get("camera_move")),
        ("Lighting", state.get("lighting")),
        ("Style", state.get("style")),
        ("Leave out", state.get("avoid")),
    ]
    lines = [f"{label}: {str(value).strip()}" for label, value in fields if str(value or "").strip()]
    if not lines:
        return "Shot direction: none supplied. Infer a concrete subject, one action, setting, shot type, one camera move, lighting, and style from the topic."
    return "Shot direction:\n" + "\n".join(lines)


def intake_node(state: WorkflowState) -> dict:
    from pathlib import Path

    from reel_workflow.llm import api_key
    from reel_workflow.package import slugify

    topic = str(state.get("topic") or "").strip()
    if not topic:
        raise ValueError("Type a topic before running the workflow.")
    duration = int(state.get("duration_seconds") or 40)
    duration = min(120, max(15, duration))
    fiction_mode = state.get("planner") == "modal_fiction"
    offline_mode = bool(state.get("offline")) or (not fiction_mode and not api_key())
    output_dir = state.get("output_dir") or str(Path("output") / slugify(topic))
    return {
        "topic": topic,
        "workflow_name": str(state.get("workflow_name") or "").strip(),
        "subject": str(state.get("subject") or "").strip(),
        "action": str(state.get("action") or "").strip(),
        "setting": str(state.get("setting") or "").strip(),
        "shot_type": str(state.get("shot_type") or "").strip(),
        "camera_move": str(state.get("camera_move") or "").strip(),
        "lighting": str(state.get("lighting") or "").strip(),
        "style": str(state.get("style") or "").strip(),
        "avoid": str(state.get("avoid") or "").strip(),
        "duration_seconds": duration,
        "offline": offline_mode,
        "generate_images": bool(state.get("generate_images")) and not offline_mode and not fiction_mode,
        "output_dir": output_dir,
        "errors": list(state.get("errors") or []),
        "status": "running",
        "revision_count": 0,
        "scene_revision_count": 0,
    }


def brief_node(state: WorkflowState) -> dict:
    if state.get("planner") == "modal_fiction" and not state.get("offline"):
        return fiction.brief(state, direction_block(state))
    topic = state["topic"]
    duration = int(state.get("duration_seconds") or 40)
    if state.get("offline"):
        brief = offline.offline_brief(topic, duration)
        bible = offline.offline_creative_bible(topic, duration)
    else:
        brief = structured(
            Brief,
            skill_prompt(
                "Create a YouTube Shorts brief. Keep one audience, one promise, and one original angle.",
                "Adapt tone and angle strictly to the user's topic and instructions — never force an unrelated niche or format.",
                load_upstream("youtube-shorts"),
                load_upstream("faceless-shorts-script"),
            ),
            f"Topic: {topic}\nTarget duration seconds: {duration}\nPlatform: youtube_shorts\n{direction_block(state)}",
        )
        brief.duration_seconds = duration
        brief.topic = topic
        bible = structured(
            CreativeBible,
            skill_prompt(
                "Create a cohesive, reusable Creative Bible tailored strictly to this topic and user instructions.",
                "Never hardcode or assume a specific niche. Infer genre, tone, visual_style, color_palette, lighting_arc, continuity_mode, locations, and audio direction from the topic.",
                "If the topic has recurring character(s) or key object(s), create EntitySheet entries with concrete, immutable locked_visual_tokens (age, ethnicity/appearance, hair, exact wardrobe, colors, texture, distinctive props) so every downstream image and video prompt stays visually identical. Leave entities empty only for pure abstract/no-subject explainers.",
                "Put ALL unwanted elements in negative_prompt ONLY. Never place negative phrasing inside positive visual descriptions.",
                "Choose audio.voice_id from Kokoro voices (bm_george = calm deep authoritative British male, bm_fable = warm storytelling British male, af_heart = rich expressive warm female, am_michael = clear modern American male, af_bella = crisp engaging female). Choose speaking_speed (0.85-0.95 contemplative/story, 1.0-1.10 brisk explainer), music_mood, and caption_style (minimal_serif, clean_sans, or bold_kinetic) to fit the inferred genre.",
                "Respect user-supplied shot direction fields above everything else.",
            ),
            f"Topic: {topic}\nBrief: {brief.model_dump_json()}\n{direction_block(state)}",
            temperature=0.35,
        )
        if state.get("avoid"):
            _, merged_neg = split_negative_instructions("", avoid=str(state.get("avoid") or ""), base_negative=bible.negative_prompt)
            bible.negative_prompt = merged_neg
    return {
        "brief": brief.model_dump(),
        "creative_bible": bible.model_dump(),
        "revision_count": 0,
        "scene_revision_count": 0,
    }


def research_node(state: WorkflowState) -> dict:
    if state.get("planner") == "modal_fiction" and not state.get("offline"):
        return {"research": ResearchPack(summary="Original fiction based on the supplied brief.", sources=[], claims=[]).model_dump()}
    brief = _brief(state)
    bible = _creative_bible(state)
    genre_hint = bible.genre if bible else "general"
    if state.get("offline"):
        pack = offline.offline_research(brief.topic)
    else:
        notes = research_with_search(
            skill_prompt(
                "Research this Shorts topic dynamically according to its genre and intent. Return concrete material and source URLs. Do not write a script.",
                "For factual/news/explainer topics, gather verified data, mechanisms, and dates. For narrative, reflective, philosophical, artistic, or historical topics, gather primary texts, authentic quotes/ideas, cultural context, and concrete visual metaphors/symbols that elevate the story.",
                load_upstream("fact-check"),
                "Also check the current YouTube pages named by the policy skill: support.google.com/youtube/answer/1311392 and support.google.com/youtube/answer/87047.",
                load_upstream("shorts-policy-check"),
            ),
            f"Topic: {brief.topic}\nGenre: {genre_hint}\nAngle: {brief.angle}\nAudience: {brief.audience}\n{creative_bible_block(state)}",
        )
        pack = structured(
            ResearchPack,
            skill_prompt(
                "Turn research notes into a summary, sources, and claims. Mark each claim verified, weak, or rejected.",
                "Use verified only when a source supports the exact claim. Use weak when evidence is incomplete. Use rejected when a source contradicts the claim or the claim has no source.",
                load_upstream("fact-check"),
            ),
            notes,
        )
    return {"research": pack.model_dump()}


def write_script_node(state: WorkflowState) -> dict:
    if state.get("planner") == "modal_fiction" and not state.get("offline"):
        return fiction.write(state, direction_block(state))
    brief = _brief(state)
    research = _research(state)
    verified = [claim.model_dump() for claim in research.claims if claim.status == "verified"]
    feedback = ""
    if state.get("script_critic"):
        feedback = "\n".join(state["script_critic"].get("feedback") or [])
    revision = int(state.get("revision_count") or 0) + 1
    if state.get("offline"):
        script = offline.offline_script(brief.topic, brief.duration_seconds)
    else:
        script = structured(
            ScriptDraft,
            skill_prompt(
                load_skill("shorts-script"),
                load_skill("monetization"),
                load_upstream("youtube-shorts"),
                load_upstream("faceless-shorts-script"),
                "Match rhythm, voice, vocabulary, and emotional depth strictly to the Creative Bible's genre and tone — never force a cookie-cutter formula that fights the topic.",
                "Cover every core lens, contrast, or arc beat explicitly requested in the brief/topic without exceeding the word budget. When revision feedback is provided, directly fix every actionable point.",
            ),
            (
                f"Brief: {brief.model_dump_json()}\n"
                f"{creative_bible_block(state)}\n"
                f"{direction_block(state)}\n"
                f"Word budget: {word_budget(brief.duration_seconds)}\n"
                f"Verified claims: {verified}\n"
                f"Research summary: {research.summary}\n"
                f"Revision feedback: {feedback or 'none'}"
            ),
            temperature=0.6,
        )
    return {"script": script.model_dump(), "revision_count": revision}


def script_critic_node(state: WorkflowState) -> dict:
    if state.get("planner") == "modal_fiction" and not state.get("offline"):
        return fiction.review(state)
    brief = _brief(state)
    research = _research(state) if state.get("research") else None
    verified = [claim.model_dump() for claim in research.claims if claim.status == "verified"] if research else []
    script = _script(state)
    issues = deterministic_script_issues(script, brief.duration_seconds)
    if state.get("offline"):
        report = offline.offline_critic(approved=not issues)
    else:
        report = structured(
            CriticReport,
            skill_prompt(
                "You did not write this script. Review it fresh. Score it from 1 to 10. Approve only if it is original, emotionally or intellectually compelling for its genre, clear, grounded, and safe to review.",
                "Judge depth relative to the target duration and word budget; do not demand lecture-length exposition that would break a Short's pacing.",
                load_skill("monetization"),
                load_upstream("script-evaluator"),
                load_upstream("pre-publish-gate"),
                load_upstream("shorts-policy-check"),
                load_upstream("fact-check"),
                load_upstream("youtube-shorts"),
                load_upstream("faceless-shorts-script"),
            ),
            (
                f"Brief: {brief.model_dump_json()}\n"
                f"Word budget: {word_budget(brief.duration_seconds)}\n"
                f"Verified claims: {verified}\n"
                f"{creative_bible_block(state)}\n"
                f"Script: {script.model_dump_json()}\n"
                f"Deterministic issues: {issues or 'none'}"
            ),
        )
    merged = merge_critic(report, issues)
    status = "script_approved" if merged.approved else "script_rewrite"
    return {"script_critic": merged.model_dump(), "status": status}


def route_after_script(state: WorkflowState) -> Literal["write_script", "build_scenes", "needs_human"]:
    critic = state.get("script_critic") or {}
    if critic.get("approved") or state.get("status") == "manual_script_review":
        return "build_scenes"
    if int(state.get("revision_count") or 0) >= MAX_REVISIONS:
        return "needs_human"
    return "write_script"


def build_scenes_node(state: WorkflowState) -> dict:
    if state.get("planner") == "modal_fiction" and not state.get("offline"):
        return fiction.scenes(state)
    brief = _brief(state)
    bible = _creative_bible(state)
    script = _script(state)
    feedback = ""
    if state.get("scene_critic"):
        feedback = "\n".join(state["scene_critic"].get("feedback") or [])
    revision = int(state.get("scene_revision_count") or 0) + 1
    if state.get("offline"):
        pack = offline.offline_scenes(script, brief.duration_seconds)
    else:
        pack = structured(
            ScenePack,
            skill_prompt(
                load_skill("scene-breakdown"),
                load_skill("visual-prompts"),
                load_skill("shot-brief"),
                load_skill_with_refs("wan22", ["prompt-taxonomy", "render-params"]),
                "MODE ROUTING (mandatory): Set scene.mode='i2v' for EVERY shot featuring a recurring named character, specific recurring outfit/prop, user-supplied image, or real product so identity stays locked via keyframes across cuts. Set scene.mode='t2v' ONLY for pure establishing landscapes, abstract b-roll, or one-off anonymous shots with no recurring face/product lock. Set scene.mode='flf2v' for planned start->end transitions; set scene.mode='s2v' ONLY for rare close-up talking lip-sync.",
                "T2V PROMPT RULE: For mode='t2v', write 80-120 words of flowing cinematic prose with at most 4 leading aesthetic tags (style tag FIRST and no live-action light tags for 2D/stylized art). Describe concrete physical action progression, ambient motion, and ONE dominant camera move.",
                "I2V PROMPT RULE: For mode='i2v' or 'flf2v', put ALL static appearance/wardrobe/locked_visual_tokens inside scene.image_prompt ONLY. Keep scene.video_prompt <=100 words and STRICTLY DYNAMIC-ONLY (motion, expression shift, camera move, ambient motion — zero static character-sheet dumps). Avoid 'holds still' or static-pose wording; specify clear visible motion amplitude.",
                "VOICEOVER PACING RULE: For a 5-second shot, target 7-11 spoken words (never exceed 13 words) so unhurried cinematic narration finishes cleanly inside the clip without spilling across cuts.",
                "NEGATIVE PROMPT RULE (mandatory): Put ALL exclusions ONLY inside scene.negative_prompt. NEVER write 'Leave out', 'avoid', or 'no X' inside positive image_prompt or video_prompt.",
                "Populate scene.entity_ids with the IDs of entities visible in that shot. Set scene.continuity_from_prev=true ONLY when directly continuing the previous clip's final frame in the exact same space (max 2-4 segments).",
            ),
            (
                f"Target seconds: {brief.duration_seconds}\n"
                f"{creative_bible_block(state)}\n"
                f"{direction_block(state)}\n"
                f"Target scene count: {target_scene_count(brief.duration_seconds)}\n"
                f"Script: {script.model_dump_json()}\n"
                f"Spoken text: {script_text(script)}\n"
                f"Revision feedback: {feedback or 'none'}"
            ),
            temperature=0.5,
        )
    base_neg = bible.negative_prompt if bible else ""
    avoid = str(state.get("avoid") or "")
    cleaned_scenes = []
    for scene in pack.scenes:
        img_pos, neg_a = split_negative_instructions(scene.image_prompt, avoid=avoid, base_negative=scene.negative_prompt or base_neg)
        vid_pos, neg_b = split_negative_instructions(scene.video_prompt, avoid=avoid, base_negative=neg_a)
        cleaned_scenes.append(
            scene.model_copy(
                update={
                    "image_prompt": img_pos,
                    "video_prompt": vid_pos,
                    "negative_prompt": compose_negative_prompt(neg_b),
                }
            )
        )
    pack = ScenePack(scenes=cleaned_scenes, total_seconds=round(sum(s.duration_seconds for s in cleaned_scenes), 1))
    return {"scenes": pack.model_dump(), "scene_revision_count": revision}


def visual_node(state: WorkflowState) -> dict:
    pack = _scenes(state)
    output_dir = state.get("output_dir") or ""
    errors = list(state.get("errors") or [])
    if state.get("generate_images") and not state.get("offline") and output_dir:
        from pathlib import Path

        still_dir = Path(output_dir) / "stills"
        updated = []
        for scene in pack.scenes:
            prompt = scene.image_prompt or scene.visual
            dest = still_dir / f"scene-{scene.number:02d}.png"
            try:
                path = generate_still(prompt, dest)
                scene = scene.model_copy(update={"still_path": path, "image_prompt": prompt})
            except Exception as exc:  # keep the scene pack even if one still fails
                errors.append(f"Scene {scene.number} still failed: {exc}")
                scene = scene.model_copy(update={"image_prompt": prompt})
            updated.append(scene)
        pack = ScenePack(scenes=updated, total_seconds=pack.total_seconds)
    return {"scenes": pack.model_dump(), "errors": errors}


def scene_critic_node(state: WorkflowState) -> dict:
    brief = _brief(state)
    pack = _scenes(state)
    fiction_mode = state.get("planner") == "modal_fiction" and not state.get("offline")
    issues = deterministic_scene_issues(pack, brief.duration_seconds, allow_silence=fiction_mode)
    if not state.get("offline"):
        for sc in pack.scenes:
            prompt_to_check = sc.video_prompt or sc.visual
            if prompt_to_check:
                for w_issue in validate_wan_prompt(prompt_to_check, mode=sc.mode):
                    issues.append(f"Scene {sc.number} ({sc.mode}): {w_issue}")
    if fiction_mode and state.get("status") == "manual_script_review":
        feedback = state["script_critic"]["feedback"] + issues
        return {"scene_critic": {"approved": False, "feedback": feedback}, "status": "manual_scene_review"}
    if fiction_mode:
        report = CriticReport.model_validate(state["script_critic"])
    elif state.get("offline"):
        report = offline.offline_critic(approved=not issues)
    else:
        report = structured(
            CriticReport,
            skill_prompt(
                "You did not build this scene pack. Review it fresh. Approve only if timings, hook frame, captions, Wan 2.2 prompt rules (mode split, 1 action, 1 camera move, no static bloat in I2V), visual continuity against the Creative Bible, and sound-off readability are strong.",
                load_skill("scene-breakdown"),
                load_skill_with_refs("wan22", ["guardrails"]),
                load_upstream("pre-publish-gate"),
            ),
            f"{creative_bible_block(state)}\nScenes: {pack.model_dump_json()}\nDeterministic issues: {issues or 'none'}",
        )
    merged = merge_critic(report, issues)
    status = "scenes_approved" if merged.approved else "scene_rewrite"
    return {"scene_critic": merged.model_dump(), "status": status}


def route_after_scenes(state: WorkflowState) -> Literal["build_scenes", "ready", "needs_human"]:
    critic = state.get("scene_critic") or {}
    if critic.get("approved"):
        return "ready"
    if state.get("status") == "manual_scene_review" or int(state.get("scene_revision_count") or 0) >= MAX_REVISIONS:
        return "needs_human"
    return "build_scenes"


def ready_node(state: WorkflowState) -> dict:
    return {"status": "awaiting_review"}


def needs_human_node(state: WorkflowState) -> dict:
    return {"status": "needs_human"}


def package_node(state: WorkflowState) -> dict:
    from pathlib import Path

    from reel_workflow.package import write_package

    root = Path(state.get("output_dir") or "output/short")
    write_package(state, root)
    return {"output_dir": str(root)}


def build_graph():
    graph = StateGraph(WorkflowState, input_schema=WorkflowInput)
    graph.add_node("intake", intake_node)
    graph.add_node("brief", brief_node)
    graph.add_node("research", research_node)
    graph.add_node("write_script", write_script_node)
    graph.add_node("script_critic", script_critic_node)
    graph.add_node("build_scenes", build_scenes_node)
    graph.add_node("visuals", visual_node)
    graph.add_node("scene_critic", scene_critic_node)
    graph.add_node("ready", ready_node)
    graph.add_node("needs_human", needs_human_node)
    graph.add_node("package", package_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "brief")
    graph.add_edge("brief", "research")
    graph.add_edge("research", "write_script")
    graph.add_edge("write_script", "script_critic")
    graph.add_conditional_edges(
        "script_critic",
        route_after_script,
        {
            "write_script": "write_script",
            "build_scenes": "build_scenes",
            "needs_human": "needs_human",
        },
    )
    graph.add_edge("build_scenes", "visuals")
    graph.add_edge("visuals", "scene_critic")
    graph.add_conditional_edges(
        "scene_critic",
        route_after_scenes,
        {
            "build_scenes": "build_scenes",
            "ready": "ready",
            "needs_human": "needs_human",
        },
    )
    graph.add_edge("ready", "package")
    graph.add_edge("needs_human", "package")
    graph.add_edge("package", END)
    return graph.compile()


graph = build_graph()


def run_workflow(
    topic: str,
    duration_seconds: int = 40,
    offline_mode: bool = False,
    generate_images: bool = False,
    output_dir: str = "",
) -> WorkflowState:
    payload: WorkflowInput = {
        "topic": topic,
        "duration_seconds": duration_seconds,
        "offline": offline_mode,
        "generate_images": generate_images,
    }
    state = graph.invoke(payload)
    if output_dir:
        from pathlib import Path

        from reel_workflow.package import write_package

        write_package(state, Path(output_dir))
        state["output_dir"] = output_dir
    return state
