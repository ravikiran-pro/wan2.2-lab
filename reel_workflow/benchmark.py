"""Versioned benchmark logging and evaluation schema for Wan 2.2 pipeline iterations.

Clearly separates measured metrics (timing, cost, dimensions, luma/motion stats, retries)
from subjective reviewer scores (cinematic quality, storytelling, identity, prompt adherence, audio sync).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SKILL_VERSION = "wan22-1.0.0"


class MeasuredMetrics(BaseModel):
    total_wall_seconds: float = 0.0
    video_gpu_seconds: float = 0.0
    post_gpu_seconds: float = 0.0
    tts_gpu_seconds: float = 0.0
    est_video_cost_usd: float = 0.0
    est_post_cost_usd: float = 0.0
    est_tts_cost_usd: float = 0.0
    est_total_cost_usd: float = 0.0
    clips_requested: int = 0
    clips_succeeded: int = 0
    success_rate: float = 0.0
    retries: int = 0
    regenerations: int = 0
    final_width: int = 0
    final_height: int = 0
    final_fps: str = ""
    final_duration_seconds: float = 0.0
    final_bytes: int = 0
    avg_motion_delta: float = 0.0
    black_frame_ratio: float = 0.0
    frozen_pair_ratio: float = 0.0
    seam_luma_deltas: list[float] = Field(default_factory=list)


class ReviewerScores(BaseModel):
    cinematic_quality: float = Field(ge=0.0, le=10.0)
    storytelling: float = Field(ge=0.0, le=10.0)
    character_consistency: float = Field(ge=0.0, le=10.0)
    temporal_coherence: float = Field(ge=0.0, le=10.0)
    transitions: float = Field(ge=0.0, le=10.0)
    motion_naturalness: float = Field(ge=0.0, le=10.0)
    artifact_freedom: float = Field(ge=0.0, le=10.0)
    prompt_adherence: float = Field(ge=0.0, le=10.0)
    audio_sync: float = Field(ge=0.0, le=10.0)
    overall_weighted: float = Field(ge=0.0, le=10.0)
    approved: bool = False
    findings: list[str] = Field(default_factory=list)
    root_causes: list[str] = Field(default_factory=list)
    improvements_applied: list[str] = Field(default_factory=list)


class BenchmarkEntry(BaseModel):
    run_id: str
    iteration: str
    timestamp: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    skill_version: str = SKILL_VERSION
    story_id: str
    model_profile: str
    config: dict[str, Any] = Field(default_factory=dict)
    measured: MeasuredMetrics = Field(default_factory=MeasuredMetrics)
    subjective_review: ReviewerScores | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)


class RunLogger:
    """Append-only structured JSONL logger for end-to-end pipeline observability."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "execution_log.jsonl"

    def log(self, stage: str, payload: dict[str, Any]) -> None:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": stage,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_weighted_score(scores: dict[str, float]) -> float:
    weights = {
        "cinematic_quality": 0.16,
        "storytelling": 0.12,
        "character_consistency": 0.14,
        "temporal_coherence": 0.12,
        "transitions": 0.08,
        "motion_naturalness": 0.12,
        "artifact_freedom": 0.10,
        "prompt_adherence": 0.08,
        "audio_sync": 0.08,
    }
    total = sum(float(scores.get(k, 0.0)) * w for k, w in weights.items())
    return round(total, 2)


def record_benchmark(registry_path: Path, entry: BenchmarkEntry) -> None:
    """Persist a versioned benchmark record to JSON + append to summary markdown table."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if registry_path.is_file():
        rows = json.loads(registry_path.read_text(encoding="utf-8"))
    # Replace if same run_id+iteration re-recorded, otherwise append.
    rows = [r for r in rows if not (r.get("run_id") == entry.run_id and r.get("iteration") == entry.iteration)]
    rows.append(entry.model_dump())
    registry_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_path = registry_path.with_suffix(".md")
    lines = [
        "# Wan 2.2-A14B Pipeline Benchmark History",
        "",
        "> Measured metrics (runtime, GPU cost, QA stats) are strictly separated from subjective reviewer scores (0–10).",
        "",
        "| Run | Iter | Skill | Profile | Clips OK | Retries | GPU Cost (est) | Wall (s) | Final Spec | Motion Δ | Black/Frozen | Reviewer Score | Approved |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        m = r.get("measured") or {}
        s = r.get("subjective_review") or {}
        spec = f"{m.get('final_width', 0)}x{m.get('final_height', 0)}@{m.get('final_fps', '')}"
        bf = f"{m.get('black_frame_ratio', 0):.0%}/{m.get('frozen_pair_ratio', 0):.0%}"
        rev = f"{s.get('overall_weighted', '—')}" if s else "pending"
        app = "YES" if s.get("approved") else ("NO" if s else "pending")
        lines.append(
            f"| {r['run_id']} | {r['iteration']} | {r['skill_version']} | {r['model_profile']} "
            f"| {m.get('clips_succeeded', 0)}/{m.get('clips_requested', 0)} | {m.get('retries', 0)} "
            f"| ${m.get('est_total_cost_usd', 0):.3f} | {m.get('total_wall_seconds', 0):.1f} "
            f"| {spec} | {m.get('avg_motion_delta', 0):.2f} | {bf} | {rev} | {app} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
