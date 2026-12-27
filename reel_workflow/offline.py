from __future__ import annotations

from reel_workflow.schemas import (
    AudioDirection,
    Brief,
    Claim,
    CreativeBible,
    CriticReport,
    ResearchPack,
    Scene,
    ScenePack,
    ScriptDraft,
    ScriptLine,
    Source,
)
from reel_workflow.timing import target_scene_count, word_budget, word_count


def offline_creative_bible(topic: str, duration_seconds: int) -> CreativeBible:
    return CreativeBible(
        genre="explainer",
        tone="clear, grounded, concise",
        visual_style="natural light, shallow depth of field, 35mm film grain",
        color_palette="warm neutral highlights, deep charcoal shadows",
        lighting_arc="steady natural key light shifting subtly warmer toward the payoff",
        continuity_mode="single_subject",
        entities=[],
        locations=[f"minimal real-world setting suited to {topic}"],
        negative_prompt="text, subtitles, watermark, logo, blurry, distorted, low quality, deformed, extra limbs",
        audio=AudioDirection(
            voice_id="bm_george",
            speaking_speed=1.0,
            music_mood="subtle ambient pulse",
            caption_style="clean_sans",
        ),
    )


def offline_brief(topic: str, duration_seconds: int) -> Brief:
    return Brief(
        topic=topic,
        audience="People who watch Shorts with the sound on or off",
        promise=f"A clear, original take on {topic}",
        angle=f"The overlooked mechanism behind {topic}",
        duration_seconds=duration_seconds,
    )


def offline_research(topic: str) -> ResearchPack:
    return ResearchPack(
        summary=(
            f"Offline research notes for {topic}. "
            "These notes are fixtures for pipeline checks, not live sources."
        ),
        sources=[
            Source(
                title="YouTube Shorts monetization policies",
                url="https://support.google.com/youtube/answer/12504220",
                note="Official Shorts monetization rules.",
            ),
            Source(
                title="YouTube channel monetization policies",
                url="https://support.google.com/youtube/answer/1311392",
                note="Originality and reused-content rules.",
            ),
        ],
        claims=[
            Claim(
                id="c1",
                text="YouTube Shorts can run up to three minutes.",
                status="verified",
                source_url="https://support.google.com/youtube/answer/15424877",
            ),
            Claim(
                id="c2",
                text="Reused clips without original commentary are not eligible for Shorts revenue.",
                status="verified",
                source_url="https://support.google.com/youtube/answer/12504220",
            ),
            Claim(
                id="c3",
                text=f"{topic} is automatically viral.",
                status="rejected",
                reason="No source supports a guaranteed outcome.",
            ),
        ],
    )


def _short_topic(topic: str, limit: int = 6) -> str:
    words = topic.split()
    if len(words) <= limit:
        return topic
    return " ".join(words[:limit])


def offline_script(topic: str, duration_seconds: int) -> ScriptDraft:
    subject = _short_topic(topic)
    hook = f"The hidden cost inside {subject}"
    if len(hook.split()) > 12:
        hook = "The hidden cost nobody counts"
    lines = [
        ScriptLine(role="hook", text=hook, claim_ids=[]),
        ScriptLine(
            role="setup",
            text=f"Most Shorts about {subject} repeat the same tip and never show the mechanism.",
            claim_ids=[],
        ),
        ScriptLine(
            role="beat",
            text="Shorts can run up to three minutes, but attention is decided in the first seconds.",
            claim_ids=["c1"],
        ),
        ScriptLine(
            role="beat",
            text="A reused clip with no original commentary does not qualify for Shorts revenue.",
            claim_ids=["c2"],
        ),
        ScriptLine(
            role="rehook",
            text="So what actually makes this topic worth a Short?",
            claim_ids=[],
        ),
        ScriptLine(
            role="twist",
            text="The useful part is the specific mechanism, told in your own words, with a source.",
            claim_ids=[],
        ),
        ScriptLine(
            role="payoff",
            text="Show the mechanism, cite the source, and cut as soon as the payoff lands.",
            claim_ids=[],
        ),
    ]
    budget = word_budget(duration_seconds)
    extras = [
        ScriptLine(
            role="beat",
            text=f"For {subject}, the useful detail is the mechanism a viewer can repeat, not a vague tip.",
            claim_ids=[],
        ),
        ScriptLine(
            role="beat",
            text="Name the constraint, show the consequence, and keep every sentence moving forward.",
            claim_ids=[],
        ),
        ScriptLine(
            role="beat",
            text="If a line does not change what the viewer knows, cut it before the payoff.",
            claim_ids=[],
        ),
    ]
    payoff = lines[-1]
    pool = lines[:-1] + extras
    kept = [lines[0]]
    limit = budget + 4
    for line in pool[1:]:
        candidate = kept + [line, payoff]
        if word_count(" ".join(item.text for item in candidate)) > limit:
            continue
        kept.append(line)
    kept.append(payoff)
    filler = ScriptLine(
        role="beat",
        text=f"One concrete detail about {subject} is stronger than a generic warning.",
        claim_ids=[],
    )
    while word_count(" ".join(item.text for item in kept)) < max(18, budget - 25) and len(kept) < max(10, target_scene_count(duration_seconds)):
        candidate = kept[:-1] + [filler, payoff]
        if word_count(" ".join(item.text for item in candidate)) > limit:
            break
        kept.insert(len(kept) - 1, filler)
    lines = kept
    return ScriptDraft(
        title=f"{topic}: the mechanism",
        hook=hook,
        payoff=lines[-1].text,
        lines=lines,
        description=f"An original Short on {topic}, with sources and a scene plan.",
        hashtags=["shorts", "youtubeshorts"],
    )


def offline_critic(approved: bool = True) -> CriticReport:
    return CriticReport(
        approved=approved,
        hook_score=8,
        clarity_score=8,
        originality_score=7,
        pacing_score=8,
        monetization_risk="low",
        feedback=[],
    )


def offline_scenes(script: ScriptDraft, duration_seconds: int) -> ScenePack:
    lines = list(script.lines)
    target = min(max(target_scene_count(duration_seconds), 3), max(len(lines), 1))
    groups: list[list] = [[line] for line in lines]
    while len(groups) > target:
        # Merge the shortest neighboring pair so every spoken line stays in a scene.
        merge_at = min(range(len(groups) - 1), key=lambda index: len(groups[index]) + len(groups[index + 1]))
        groups[merge_at] = groups[merge_at] + groups[merge_at + 1]
        del groups[merge_at + 1]
    base = round(duration_seconds / len(groups), 1)
    scenes: list[Scene] = []
    start = 0.0
    for index, group in enumerate(groups, start=1):
        duration = base if index < len(groups) else round(duration_seconds - start, 1)
        voiceover = " ".join(line.text for line in group)
        role = group[0].role
        scenes.append(
            Scene(
                number=index,
                start_second=round(start, 1),
                duration_seconds=duration,
                role=role,
                voiceover=voiceover,
                on_screen_text=" ".join(voiceover.split()[:5]),
                shot="close-up",
                visual=f"Vertical frame showing the beat: {role}",
                image_prompt=(
                    f"Vertical 9:16 cinematic still, close-up, {role} beat about "
                    f"{script.title}, natural light, shallow depth of field"
                ),
                video_prompt=(
                    f"Close-up, locked camera. {role} beat about {script.title}. "
                    "Natural light, vertical 9:16, soft film grain."
                ),
                negative_prompt="text, subtitles, watermark, logo, blurry, distorted, low quality",
            )
        )
        start += duration
    return ScenePack(scenes=scenes, total_seconds=round(sum(s.duration_seconds for s in scenes), 1))
