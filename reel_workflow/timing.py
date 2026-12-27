from __future__ import annotations

WORDS_PER_SECOND = 2.4


def word_count(text: str) -> int:
    return len([part for part in text.replace("—", " ").split() if part])


def word_budget(duration_seconds: int) -> int:
    return max(24, round(duration_seconds * WORDS_PER_SECOND))


def estimate_seconds(text: str) -> float:
    return round(word_count(text) / WORDS_PER_SECOND, 1)


def target_scene_count(duration_seconds: int) -> int:
    # Align shot count with Wan 2.2-A14B native ~5s clip cadence (e.g. 20s -> 4, 60s -> 12, 120s -> 24).
    return max(3, (int(duration_seconds) + 2) // 5)
