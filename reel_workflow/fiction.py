"""Plan original fiction in short, individually reviewable shots."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil
from typing import Annotated, Literal

from pydantic import BaseModel, Field, create_model

from reel_workflow.audio_mix import SUPPORTED_VOICES
from reel_workflow.policy import merge_critic, split_negative_instructions
from reel_workflow.schemas import (
    Brief,
    ContinuityMode,
    CreativeBible,
    CriticReport,
    EntityKind,
    Scene,
    ScenePack,
    ScriptDraft,
    ScriptLine,
)
from reel_workflow.skills import load_skill, load_skill_with_refs
from reel_workflow.wan_prompts import compose_negative_prompt, make_i2v_motion_prompt

_worker = ContextVar("story_worker", default=None)

_SILENT_TOKENS = {"none", "n/a", "na", "null", "silent", "silence", "[silence]", "(silence)", "no dialogue", "-", "[]", "{}"}
_TIMED_BLOCK_RE = re.compile(r"(?m)^\s*(\d+)\s*[–-]\s*(\d+)\s*s\b[.:]?\s*")
_SPEAKER_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z\s]{0,24}):\s*(.+)$")
_CHUNK_SIZE = 4
_MAX_REVISIONS = 3


def _voice_menu() -> str:
    return "; ".join(f"{vid} ({desc})" for vid, desc in SUPPORTED_VOICES.items())


def _slug_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    return cleaned or "entity"


def _strip_quotes(text: str) -> str:
    text = text.strip()
    while len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "'" and text[-1] == "'")
        or (text[0] == "“" and text[-1] == "”")
        or (text[0] == "‘" and text[-1] == "’")
    ):
        text = text[1:-1].strip()
    return text


def _clean_dialogue(raw: str, speaker_names: dict[str, str] | None = None) -> tuple[str, str]:
    """Return (clean_line, inferred_speaker_id)."""
    text = (raw or "").strip()
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return "", ""
        text = _strip_quotes(inner)
    text = _strip_quotes(text)
    if not text or text.lower().strip(" .[]()") in _SILENT_TOKENS:
        return "", ""
    inferred_speaker = ""
    match = _SPEAKER_PREFIX_RE.match(text)
    if match:
        prefix, body = match.group(1).strip(), match.group(2).strip()
        # Only strip prefix when it looks like a character label (or matches a known entity name/id).
        slug = _slug_id(prefix)
        known = speaker_names or {}
        if slug in known:
            inferred_speaker = known[slug]
            text = _strip_quotes(body)
        elif prefix.lower() in {"narrator", "conductor", "voice", "speaker"} or body[:1] in {'"', "'", "“", "‘"}:
            text = _strip_quotes(body)
    if not text or text.lower().strip(" .[]()") in _SILENT_TOKENS:
        return "", ""
    return text, inferred_speaker


def _slice_timed_section(topic: str, t0: int, t1: int) -> str:
    """When a brief uses explicit time-range paragraphs (e.g. '0–20s. ...'), return the preamble plus overlapping block(s)."""
    matches = list(_TIMED_BLOCK_RE.finditer(topic))
    if len(matches) < 2:
        return topic
    preamble = topic[: matches[0].start()].strip()
    selected: list[str] = []
    for idx, match in enumerate(matches):
        start_s, end_s = int(match.group(1)), int(match.group(2))
        block_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(topic)
        if end_s > t0 and start_s < t1:
            selected.append(topic[match.start() : block_end].strip())
    if not selected:
        return topic
    parts = [p for p in [preamble, *selected] if p]
    return "\n\n".join(parts)


def _pick_voice(preferred: str, used: set[str]) -> str:
    if preferred in SUPPORTED_VOICES and preferred not in used:
        return preferred
    # Keep gender family aligned when resolving duplicates.
    if preferred.startswith(("af_", "bf_")):
        same = next((v for v in SUPPORTED_VOICES if v.startswith(("af_", "bf_")) and v not in used), None)
        if same:
            return same
    if preferred.startswith(("am_", "bm_")):
        same = next((v for v in SUPPORTED_VOICES if v.startswith(("am_", "bm_")) and v not in used), None)
        if same:
            return same
    return next((v for v in SUPPORTED_VOICES if v not in used), "bm_george")


@contextmanager
def planner_session():
    from modal import enable_output

    from modal_app.story_planner import Planner, app

    with enable_output(), app.run():
        token = _worker.set(Planner())
        try:
            yield
        finally:
            _worker.reset(token)


class PlannerOutputLimit(ValueError):
    pass


def generate(schema, system, user, *, max_tokens=8000):
    worker = _worker.get()
    if worker is None:
        with planner_session():
            return generate(schema, system, user, max_tokens=max_tokens)
    raw = worker.draft.remote(schema.model_json_schema(), system, user, max_tokens)
    if raw is None:
        raise PlannerOutputLimit("Story planner output exceeded its token limit.")
    return schema.model_validate_json(raw)


class FictionCriticReport(CriticReport):
    feedback: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=3)


class FictionEntitySheet(BaseModel):
    id: str = Field(description="Short lowercase slug ID, e.g. mira, dev, conductor, cake_tin.")
    name: str = Field(description="Display name of the character or prop.")
    kind: EntityKind = "person"
    locked_visual_tokens: str = Field(description="Immutable concrete appearance: age, hair, outfit, colors, key prop details.")
    role_in_story: str = ""
    voice_id: str = Field(default="", description="One voice ID for speaking characters, empty string for props.")


class FictionBible(CreativeBible):
    continuity_mode: ContinuityMode = "multi_entity"
    entities: list[FictionEntitySheet] = Field(min_length=1)
    locations: list[str] = Field(min_length=1)


class ShotBeat(BaseModel):
    entity_ids: list[str]
    first_frame: str
    action_and_end_frame: str
    framing_and_camera: str
    speaker_id: str = ""
    dialogue: str = ""


class Story(BaseModel):
    title: str
    premise: str
    shots: list[ShotBeat] = Field(min_length=1)


def _chunk_schema(
    chunk_len: int,
    entity_ids: list[str],
    speaker_ids: list[str],
    include_header: bool,
):
    entity_item_type = Literal[tuple(entity_ids)] if entity_ids else str
    speaker_type = Literal[tuple(["", *speaker_ids])] if speaker_ids else str
    # Keep string fields unbounded so xgrammar compiles fast; repetition_penalty + max_tokens bound output.
    beat_cls = create_model(
        "ConstrainedShotBeat",
        entity_ids=(list[entity_item_type], Field(default_factory=list, max_length=min(5, len(entity_ids)) if entity_ids else 5)),
        first_frame=(str, Field(min_length=1)),
        action_and_end_frame=(str, Field(min_length=1)),
        framing_and_camera=(str, Field(min_length=1)),
        speaker_id=(speaker_type, ""),
        dialogue=(str, Field(default="", description='Spoken line (max 8 words), or empty string "" for silent shots.')),
    )
    fields: dict = {
        "shots": (list[beat_cls], Field(min_length=chunk_len, max_length=chunk_len)),
    }
    if include_header:
        fields["title"] = (str, Field(min_length=1))
        fields["premise"] = (str, Field(min_length=1))
    return create_model("StoryChunk", **fields)


def brief(state, direction):
    topic, seconds = state["topic"], state["duration_seconds"]
    prompt = (
        "Build the cast, key props, locations, and visual bible for this original film. "
        "Include EVERY named character as kind='person' (never leave entities empty), plus any "
        "important recurring prop as kind='object'. Use short lowercase slug IDs (e.g. mira, dev). "
        f"Assign each speaking character a DISTINCT voice_id matching their gender and tone from: {_voice_menu()}. "
        "Use empty string \"\" for voice_id on non-person entities.\n"
        f"{topic}\n{direction}"
    )
    raw = generate(FictionBible, load_skill_with_refs("wan22", ["prompt-taxonomy"]) + "\n\n" + load_skill("fiction-direction"), prompt, max_tokens=2048)
    bible = CreativeBible.model_validate(raw.model_dump())

    # Retry once if the model somehow returned only props/environments and no characters.
    if not any(e.kind == "person" for e in bible.entities):
        raw = generate(
            FictionBible,
            load_skill("fiction-direction"),
            "Your previous bible had no person entities. List every character from the story as kind='person' "
            f"with locked_visual_tokens and a distinct voice_id from: {_voice_menu()}.\n{topic}\n{direction}",
            max_tokens=2048,
        )
        bible = CreativeBible.model_validate(raw.model_dump())
    if not any(e.kind == "person" for e in bible.entities):
        raise ValueError("Story planner could not extract any characters for the Creative Bible.")

    used: set[str] = set()
    seen_ids: set[str] = set()
    person_count = 0
    for entity in bible.entities:
        base_id = _slug_id(entity.id or entity.name)
        candidate = base_id
        suffix = 2
        while candidate in seen_ids:
            candidate = f"{base_id}_{suffix}"
            suffix += 1
        entity.id = candidate
        seen_ids.add(candidate)
        if entity.kind != "person":
            entity.voice_id = ""
            continue
        person_count += 1
        entity.voice_id = _pick_voice(entity.voice_id, used)
        used.add(entity.voice_id)

    if person_count >= 2:
        bible.continuity_mode = "multi_entity"
    if state.get("avoid"):
        _, merged_neg = split_negative_instructions("", avoid=str(state.get("avoid") or ""), base_negative=bible.negative_prompt)
        bible.negative_prompt = merged_neg

    brief_obj = Brief(
        topic=topic,
        audience="short-film viewers",
        promise="Deliver the requested story",
        angle=bible.tone,
        duration_seconds=seconds,
    )
    return {"brief": brief_obj.model_dump(), "creative_bible": bible.model_dump()}


def _build_shot_chunks(total_shots: int, duration_seconds: int) -> list[tuple[int, int, int, int]]:
    chunks: list[tuple[int, int, int, int]] = []
    per_shot = duration_seconds / total_shots
    idx = 0
    while idx < total_shots:
        end = min(total_shots, idx + _CHUNK_SIZE)
        t0 = round(idx * per_shot)
        t1 = round(end * per_shot)
        chunks.append((idx + 1, end, t0, t1))
        idx = end
    return chunks


def _sanitize_beat(
    raw: BaseModel,
    valid_entities: set[str],
    valid_speakers: set[str],
    speaker_names: dict[str, str] | None = None,
) -> ShotBeat:
    data = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
    dialogue, inferred = _clean_dialogue(str(data.get("dialogue") or ""), speaker_names=speaker_names)
    speaker_id = str(data.get("speaker_id") or "").strip()
    if not dialogue:
        speaker_id = ""
    else:
        if not speaker_id and inferred:
            speaker_id = inferred
        if speaker_id not in valid_speakers:
            slug = _slug_id(speaker_id)
            speaker_id = slug if slug in valid_speakers else speaker_id

    entity_ids: list[str] = []
    for eid in data.get("entity_ids") or []:
        key = str(eid).strip()
        if key not in valid_entities:
            slug = _slug_id(key)
            key = slug if slug in valid_entities else key
        if key and key not in entity_ids:
            entity_ids.append(key)

    return ShotBeat(
        entity_ids=entity_ids,
        first_frame=str(data.get("first_frame") or "").strip(),
        action_and_end_frame=str(data.get("action_and_end_frame") or "").strip(),
        framing_and_camera=str(data.get("framing_and_camera") or "").strip(),
        speaker_id=speaker_id,
        dialogue=dialogue,
    )


def _cast_summary(bible: CreativeBible) -> str:
    rows = []
    for e in bible.entities:
        voice = f", voice={e.voice_id}" if e.voice_id else ""
        rows.append(f"- {e.id} ({e.name}, {e.kind}{voice}): {e.locked_visual_tokens}")
    return "\n".join(rows)


def _write_chunked(state, direction, bible: CreativeBible, count: int) -> Story:
    valid_entities = [e.id for e in bible.entities]
    valid_entity_set = set(valid_entities)
    valid_speakers = [e.id for e in bible.entities if e.kind == "person" and e.voice_id in SUPPORTED_VOICES]
    valid_speaker_set = set(valid_speakers)
    speaker_names = {}
    for e in bible.entities:
        if e.id in valid_speaker_set:
            speaker_names[_slug_id(e.id)] = e.id
            speaker_names[_slug_id(e.name)] = e.id
    feedback = (state.get("script_critic") or {}).get("feedback", [])
    prev_story = state.get("story") or {}
    prev_shots = prev_story.get("shots") or []
    cast_text = _cast_summary(bible)
    locations_text = ", ".join(bible.locations)
    chunks = _build_shot_chunks(count, state["duration_seconds"])

    title = str(prev_story.get("title") or "").strip()
    premise = str(prev_story.get("premise") or "").strip()
    collected: list[ShotBeat] = []

    for chunk_idx, (s_start, s_end, t0, t1) in enumerate(chunks):
        chunk_len = s_end - s_start + 1
        include_header = chunk_idx == 0
        schema = _chunk_schema(chunk_len, valid_entities, valid_speakers, include_header=include_header)
        prev_end = collected[-1].action_and_end_frame if collected else "Film opens here."
        used_lines = [s.dialogue for s in collected if s.dialogue]
        window_topic = _slice_timed_section(state["topic"], t0, t1)
        prev_segment = prev_shots[s_start - 1 : s_end]
        user = (
            f"Write EXACTLY {chunk_len} ordered shots: shots {s_start}–{s_end} "
            f"(covering ONLY {t0}–{t1}s of a {state['duration_seconds']}s, {count}-shot film).\n"
            "Rules:\n"
            "- Stage ONLY the beats and lines for this {t0}–{t1}s window. Spread them naturally across the {chunk_len} shots.\n"
            "- Do NOT repeat any line already spoken.\n"
            "- At most ONE spoken line per shot, maximum 8 words.\n"
            "- Put ONLY the raw spoken words in dialogue (no speaker name, no quotes, no brackets).\n"
            "- For silent shots, set dialogue=\"\" and speaker_id=\"\" (NEVER write None, N/A, or []).\n"
            "- For spoken shots, set speaker_id to the exact person ID speaking (never empty string).\n"
            "- Every entity_id must come from the cast/props list below.\n"
            f"\nStory brief for this window:\n{window_topic}\n\nDirection:\n{direction}\n"
            f"\nCast & props:\n{cast_text}\nLocations: {locations_text}\n"
            f"Previous shot ended on: {prev_end}\n"
            f"Already spoken (do NOT repeat): {' | '.join(used_lines) or 'none'}\n"
            + (f"Previous draft for this window: {json.dumps(prev_segment)}\n" if prev_segment else "")
            + (f"Requested fixes: {feedback}\n" if feedback else "")
        ).replace("{t0}", str(t0)).replace("{t1}", str(t1)).replace("{chunk_len}", str(chunk_len))
        try:
            result = generate(schema, load_skill("fiction-direction"), user, max_tokens=1600)
        except PlannerOutputLimit:
            result = generate(
                schema,
                load_skill("fiction-direction"),
                user + "\nBe extremely concise (under 15 words per visual field).",
                max_tokens=2000,
            )
        if include_header:
            title = str(getattr(result, "title", "") or title or "Untitled Film").strip()
            premise = str(getattr(result, "premise", "") or premise or state["topic"][:160]).strip()
        for raw_beat in result.shots:
            collected.append(_sanitize_beat(raw_beat, valid_entity_set, valid_speaker_set, speaker_names=speaker_names))

    return Story(title=title or "Untitled Film", premise=premise or state["topic"][:160], shots=collected)


def write(state, direction):
    count = ceil(state["duration_seconds"] / 5)
    bible = CreativeBible.model_validate(state["creative_bible"])
    story = _write_chunked(state, direction, bible, count)
    lines = [
        ScriptLine(role=role(i, len(story.shots)), text=s.dialogue, speaker_id=s.speaker_id)
        for i, s in enumerate(story.shots)
    ]
    script = ScriptDraft(
        title=story.title,
        hook=story.shots[0].first_frame,
        payoff=story.shots[-1].action_and_end_frame,
        lines=lines,
        description=story.premise,
    )
    return {
        "story": story.model_dump(),
        "script": script.model_dump(),
        "revision_count": state.get("revision_count", 0) + 1,
    }


def role(index, count):
    if index == 0:
        return "hook"
    return "ending" if index == count - 1 else "beat"


def review(state):
    story = Story.model_validate(state["story"])
    bible = CreativeBible.model_validate(state["creative_bible"])
    entities = {e.id: e for e in bible.entities}
    issues = []
    count = ceil(state["duration_seconds"] / 5)
    if len(story.shots) != count:
        issues.append(f"Supply exactly {count} shots. Received {len(story.shots)}.")
    for i, shot in enumerate(story.shots, start=1):
        if set(shot.entity_ids) - entities.keys():
            issues.append(f"Shot {i} references an unknown cast or prop ID.")
        if shot.dialogue and (
            shot.speaker_id not in entities
            or entities[shot.speaker_id].kind != "person"
            or entities[shot.speaker_id].voice_id not in SUPPORTED_VOICES
        ):
            issues.append(f"Assign shot {i} a speaker with a supported cast voice.")
        if len(shot.dialogue.split()) > 8:
            issues.append(f"Shorten shot {i} to eight spoken words.")
        if not all(s.strip() for s in (shot.first_frame, shot.action_and_end_frame, shot.framing_and_camera)):
            issues.append(f"Complete the opening frame, action and framing for shot {i}.")

    # Skip spending a critic call when deterministic structural checks already failed.
    if len(issues) > 2:
        return {
            "script_critic": {
                "approved": False,
                "hook_score": 5,
                "clarity_score": 5,
                "originality_score": 5,
                "pacing_score": 5,
                "monetization_risk": "low",
                "feedback": issues[:6],
            },
            "status": "script_rewrite",
        }

    try:
        report = generate(
            FictionCriticReport,
            "Review a short fiction screenplay for tension, specificity, emotional arc, visual variety, "
            "and continuity. Silent beats are intentional. Return only the requested scores and up to three "
            "one-sentence changes, each naming a shot. Use an empty feedback list if no changes are needed.",
            f"Story request: {state['topic']}\nShot plan: {story.model_dump_json()}",
            max_tokens=768,
        )
    except PlannerOutputLimit:
        feedback = issues + ["The automated critic exceeded its output limit. Review this draft manually."]
        if issues:
            return {"script_critic": {"approved": False, "feedback": feedback}, "status": "script_rewrite"}
        return {"script_critic": {"approved": False, "feedback": feedback}, "status": "manual_script_review"}
    report = merge_critic(CriticReport.model_validate(report.model_dump()), issues)
    if report.approved:
        return {"script_critic": report.model_dump(), "status": "script_approved"}
    # On the final revision, if the script is structurally valid, still build timed scenes for human review.
    if not issues and int(state.get("revision_count") or 0) >= _MAX_REVISIONS:
        return {"script_critic": report.model_dump(), "status": "manual_script_review"}
    return {"script_critic": report.model_dump(), "status": "script_rewrite"}


def scenes(state):
    story = Story.model_validate(state["story"])
    bible = CreativeBible.model_validate(state["creative_bible"])
    entities = {e.id: e for e in bible.entities}
    shots = []
    for i, beat in enumerate(story.shots):
        start = round(i * state["duration_seconds"] / len(story.shots), 2)
        end = round((i + 1) * state["duration_seconds"] / len(story.shots), 2)
        cast = " ".join(
            f"{entities[k].name}: {entities[k].locked_visual_tokens}."
            for k in beat.entity_ids
            if k in entities
        )
        # image_prompt carries full static appearance for Qwen-Image-Edit / Z-Image-Turbo keyframes.
        image_prompt = f"{bible.visual_style}. {bible.color_palette}. {beat.first_frame} {cast} {beat.framing_and_camera}".strip()
        # video_prompt for I2V-A14B MUST be dynamic-only (no static sheet dump, no duplicated framing/double periods).
        video_prompt = make_i2v_motion_prompt(beat.action_and_end_frame, beat.framing_and_camera)
        shots.append(
            Scene(
                number=i + 1,
                start_second=start,
                duration_seconds=round(end - start, 2),
                role=role(i, len(story.shots)),
                mode="i2v",
                voiceover=beat.dialogue,
                speaker_id=beat.speaker_id,
                on_screen_text="",
                shot=beat.framing_and_camera,
                visual=beat.action_and_end_frame,
                entity_ids=beat.entity_ids,
                image_prompt=image_prompt,
                video_prompt=video_prompt,
                negative_prompt=compose_negative_prompt(bible.negative_prompt),
            )
        )
    return {
        "scenes": ScenePack(scenes=shots, total_seconds=state["duration_seconds"]).model_dump(),
        "scene_revision_count": state.get("scene_revision_count", 0) + 1,
    }
