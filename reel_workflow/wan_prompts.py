"""Deterministic Wan 2.2 prompt validation and negative prompt composition.

Grounded in Wan-Video/Wan2.2 system_prompt.py and shared_config.py.
"""

from __future__ import annotations

import re

OFFICIAL_NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

_CAMERA_MOVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("push_in", re.compile(r"\b(push(?:es|ing)?\s+in|dolly\s+in|zoom(?:s|ing)?\s+in)\b", re.I)),
    ("pull_back", re.compile(r"\b(pull(?:s|ing)?\s+(?:back|out)|dolly\s+(?:back|out)|zoom(?:s|ing)?\s+out)\b", re.I)),
    ("pan_left", re.compile(r"\b(pan(?:s|ning)?\s+left|moves?\s+to\s+the\s+left|tracks?\s+left)\b", re.I)),
    ("pan_right", re.compile(r"\b(pan(?:s|ning)?\s+right|moves?\s+to\s+the\s+right|tracks?\s+right)\b", re.I)),
    ("tilt_up", re.compile(r"\b(tilt(?:s|ing)?\s+up)\b", re.I)),
    ("tilt_down", re.compile(r"\b(tilt(?:s|ing)?\s+down)\b", re.I)),
    ("orbit", re.compile(r"\b(orbit(?:s|ing)?|arc\s+shot|arcs?\s+around)\b", re.I)),
    ("track_follow", re.compile(r"\b(track(?:s|ing)?\s+forward|following\s+shot|camera\s+follows)\b", re.I)),
    ("crane", re.compile(r"\b(crane(?:s|ing)?\s+(?:up|down))\b", re.I)),
    ("static", re.compile(r"\b(static\s+camera|locked(?:-off)?\s+camera|fixed\s+camera)\b", re.I)),
]

_MOOD_FLUFF_RE = re.compile(
    r"\b(full of dynamism|sense of vitality|stunning masterpiece|breathtaking beauty|evokes a poetic|highlight(?:s|ing) a formal atmosphere)\b",
    re.I,
)

_STATIC_DUMP_RE = re.compile(r"(?:^|[.;]\s+)[A-Z][A-Za-z0-9 _-]{1,22}:\s+\d{2}yo\b|locked_visual_tokens", re.I)
_DOUBLE_PUNCT_RE = re.compile(r"\.\.|,,|;\.|,\.")
_COMPOUND_AND_THEN_RE = re.compile(r"\band\s+then\b", re.I)
_MOTION_VERB_RE = re.compile(
    r"\b(walk(?:s|ing)?|turn(?:s|ing)?|lift(?:s|ing)?|look(?:s|ing)?|drift(?:s|ing)?|fall(?:s|ing)?|"
    r"curl(?:s|ing)?|slide(?:s|ing)?|ripple(?:s|ing)?|blink(?:s|ing)?|smil(?:e|es|ing)|nod(?:s|ding)?|"
    r"run(?:s|ning)?|leap(?:s|ing)?|pour(?:s|ing)?|pull(?:s|ing)?|push(?:es|ing)?|pan(?:s|ning)?|"
    r"tilt(?:s|ing)?|track(?:s|ing)?|arc(?:s|ing)?|orbit(?:s|ing)?|sway(?:s|ing)?|flutter(?:s|ing)?|"
    r"flicker(?:s|ing)?|step(?:s|ping)?|hop(?:s|ping)?|move(?:s|ing)?|open(?:s|ing)?|clos(?:e|es|ing)|"
    r"rise(?:s|ing)?|flow(?:s|ing)?|glow(?:s|ing)?|sweep(?:s|ing)?|shift(?:s|ing)?|unfold(?:s|ing)?|"
    r"punch(?:es|ing)?|glance(?:s|d|ing)?|lean(?:s|ing)?|reach(?:es|ing)?|lower(?:s|ing)?|rais(?:e|es|ing)|"
    r"exhal(?:e|es|ing)|sigh(?:s|ing)?|speak(?:s|ing)?|whisper(?:s|ing)?|breath(?:e|es|ing)|"
    r"frown(?:s|ing)?|wav(?:e|es|ing)|grab(?:s|bing)?|drop(?:s|ping)?|plac(?:e|es|ing)|stir(?:s|ring)?|"
    r"watch(?:es|ing)?|listen(?:s|ing)?|read(?:s|ing)?|writ(?:e|es|ing))\b",
    re.I,
)


def detect_camera_moves(prompt: str) -> list[str]:
    text = prompt or ""
    found = [name for name, pat in _CAMERA_MOVE_PATTERNS if pat.search(text)]
    return found


def validate_wan_prompt(prompt: str, mode: str = "t2v") -> list[str]:
    """Return concrete Wan 2.2 compliance issues (empty list means pass)."""
    issues: list[str] = []
    text = (prompt or "").strip()
    if not text:
        return ["Prompt is empty."]

    words = text.split()
    wc = len(words)
    clean_mode = (mode or "t2v").lower()

    if _DOUBLE_PUNCT_RE.search(text):
        issues.append("Prompt contains malformed doubled punctuation (e.g. '..' or ',,').")

    if _MOOD_FLUFF_RE.search(text):
        issues.append("Remove abstract mood fluff; describe concrete physical motion, light, and texture.")

    if _COMPOUND_AND_THEN_RE.search(text):
        issues.append("Avoid chaining multiple actions with 'and then' in one ~5s shot; split into two shots.")

    moves = detect_camera_moves(text)
    non_static_moves = [m for m in moves if m != "static"]
    if "static" in moves and non_static_moves:
        issues.append(f"Conflicting camera instructions: static mixed with {non_static_moves}.")
    elif len(non_static_moves) > 1:
        issues.append(f"Multiple competing camera moves ({', '.join(non_static_moves)}); keep 1 dominant move per 5s shot.")

    if not _MOTION_VERB_RE.search(text):
        issues.append("Prompt lacks explicit physical motion or camera movement verbs.")

    if clean_mode == "t2v":
        if wc < 45:
            issues.append(f"T2V prompt is under-specified ({wc} words); aim for 60–140 words.")
        elif wc > 200:
            issues.append(f"T2V prompt is too long ({wc} words); keep under 200 words (UMT5 512-token limit).")
    elif clean_mode in {"i2v", "flf2v"}:
        if wc > 100:
            issues.append(f"I2V prompt exceeds official 100-word limit ({wc} words); keep dynamic-only.")
        if _STATIC_DUMP_RE.search(text):
            issues.append("I2V prompt contains static character-sheet token dumps; keep static appearance in image_prompt only.")

    return issues


def compose_negative_prompt(custom_negative: str = "", extra_exclusions: str = "") -> str:
    """Keep Wan 2.2's tuned official Chinese negative baseline and append deduplicated extras."""
    parts = [OFFICIAL_NEG_PROMPT]
    seen: set[str] = set()
    for raw in (custom_negative, extra_exclusions):
        for piece in re.split(r"[,;]+", raw or ""):
            item = piece.strip(" .")
            if not item:
                continue
            if item == OFFICIAL_NEG_PROMPT or OFFICIAL_NEG_PROMPT[:10] in item:
                continue
            key = item.lower()
            if key not in seen:
                seen.add(key)
                parts.append(item)
    return ", ".join(parts)


def make_i2v_motion_prompt(
    action: str,
    framing_and_camera: str,
    environment_motion: str = "",
) -> str:
    """Build a clean, dynamic-only I2V prompt with zero static sheet dumps or double periods."""
    segments: list[str] = []
    for raw in (framing_and_camera, action, environment_motion):
        cleaned = re.sub(r"\s+", " ", (raw or "").strip()).strip(" .;")
        if cleaned and cleaned.lower() not in {s.lower() for s in segments}:
            segments.append(f"{cleaned}.")
    return " ".join(segments)
