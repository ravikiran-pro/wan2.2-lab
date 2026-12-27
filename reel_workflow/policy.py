from __future__ import annotations

import re

from reel_workflow.schemas import CriticReport, ScenePack, ScriptDraft
from reel_workflow.timing import estimate_seconds, word_budget, word_count

_NEGATIVE_SENTENCE_RE = re.compile(
    r"(?:^|[.!?]\s*)((?:leave out|avoid|exclude|do not include|don't include|no readable text|no logos?|no captions?|no subtitles?)[^.!?]*[.!?]?)",
    re.IGNORECASE,
)


def split_negative_instructions(prompt: str, avoid: str = "", base_negative: str = "") -> tuple[str, str]:
    """Remove negative clauses from a positive prompt and merge them into negative_prompt."""
    extracted: list[str] = []
    cleaned = prompt or ""

    def _strip(match: re.Match[str]) -> str:
        clause = match.group(1).strip().rstrip(".!?")
        clause = re.sub(r"^(?:leave out|avoid|exclude|do not include|don't include)\s+", "", clause, flags=re.IGNORECASE)
        if clause:
            extracted.append(clause)
        return " "

    cleaned = _NEGATIVE_SENTENCE_RE.sub(_strip, cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;")

    neg_parts: list[str] = []
    seen: set[str] = set()
    for raw in [base_negative, avoid, *extracted]:
        for piece in re.split(r"[,;]+", raw or ""):
            item = re.sub(r"^(?:no|not|without|avoid|leave out)\s+", "", piece.strip(), flags=re.IGNORECASE)
            item = re.sub(r"\s+", " ", item).strip(" .")
            key = item.lower()
            if item and key not in seen:
                seen.add(key)
                neg_parts.append(item)
    return cleaned, ", ".join(neg_parts)

BANNED_PHRASES = (
    "like and subscribe",
    "smash that like",
    "guaranteed income",
    "get rich",
    " doctors hate",
)


def script_text(script: ScriptDraft) -> str:
    return " ".join(line.text.strip() for line in script.lines if line.text.strip())


def deterministic_script_issues(script: ScriptDraft, duration_seconds: int) -> list[str]:
    issues: list[str] = []
    text = script_text(script)
    words = word_count(text)
    budget = word_budget(duration_seconds)
    if not script.lines or script.lines[0].role != "hook":
        issues.append("The first line must be the hook.")
    if word_count(script.hook) > 12:
        issues.append("The hook must stay under 12 words.")
    if words > budget + 8:
        issues.append(f"Script is {words} words; budget is about {budget}.")
    if words < max(18, int(budget * 0.55)):
        issues.append(f"Script is too thin at {words} words for {duration_seconds}s.")
    lowered = text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            issues.append(f"Remove banned phrase: {phrase.strip()}.")
    if script.lines and script.lines[-1].role not in {"payoff", "ending"}:
        issues.append("End on the payoff, not a leftover setup line.")
    estimated = estimate_seconds(text)
    if estimated > duration_seconds + 6:
        issues.append(f"Spoken length is about {estimated}s, over the {duration_seconds}s target.")
    return issues


def deterministic_scene_issues(pack: ScenePack, duration_seconds: int, *, allow_silence: bool = False) -> list[str]:
    issues: list[str] = []
    if not pack.scenes:
        return ["Scene pack is empty."]
    total = round(sum(scene.duration_seconds for scene in pack.scenes), 1)
    if abs(total - duration_seconds) > 2:
        issues.append(f"Scene durations total {total}s; target is {duration_seconds}s.")
    for scene in pack.scenes:
        if scene.duration_seconds <= 0 or scene.duration_seconds > 15:
            issues.append(f"Scene {scene.number} duration must be between 0 and 15 seconds.")
        if not allow_silence and not scene.voiceover.strip():
            issues.append(f"Scene {scene.number} is missing voiceover.")
        if not scene.visual.strip():
            issues.append(f"Scene {scene.number} is missing a visual.")
        if len(scene.on_screen_text.split()) > 8:
            issues.append(f"Scene {scene.number} on-screen text is too long.")
    if pack.scenes[0].role != "hook":
        issues.append("Scene 1 must carry the hook.")
    return issues


def merge_critic(report: CriticReport, issues: list[str]) -> CriticReport:
    feedback = list(report.feedback)
    for issue in issues:
        if issue not in feedback:
            feedback.append(issue)
    approved = report.approved and not issues and report.monetization_risk != "high"
    if report.hook_score < 6 or report.originality_score < 6:
        approved = False
        if report.hook_score < 6:
            feedback.append("Hook score is below 6.")
        if report.originality_score < 6:
            feedback.append("Originality score is below 6.")
    return report.model_copy(update={"approved": approved, "feedback": feedback})
