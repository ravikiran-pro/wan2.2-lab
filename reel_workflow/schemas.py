from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ClaimStatus = Literal["verified", "weak", "rejected"]
BeatRole = Literal["hook", "setup", "beat", "rehook", "twist", "payoff", "ending"]
EntityKind = Literal["person", "animal", "object", "environment", "abstract"]
ContinuityMode = Literal["single_subject", "multi_entity", "anthology_visuals", "continuous_chain"]
CaptionStyle = Literal["minimal_serif", "clean_sans", "bold_kinetic"]
RenderMode = Literal["t2v", "i2v", "flf2v", "s2v"]
TTSProvider = Literal["qwen3_tts", "kokoro"]


class EntitySheet(BaseModel):
    id: str
    name: str
    kind: EntityKind = "person"
    locked_visual_tokens: str
    role_in_story: str = ""
    voice_id: str = ""


class AudioDirection(BaseModel):
    voice_id: str = "bm_george"
    voice_description: str = ""
    tts_provider: TTSProvider = "qwen3_tts"
    speaking_speed: float = Field(default=0.95, ge=0.75, le=1.35)
    music_mood: str = "none"
    caption_style: CaptionStyle = "clean_sans"


class CreativeBible(BaseModel):
    genre: str
    tone: str
    visual_style: str
    color_palette: str
    lighting_arc: str
    continuity_mode: ContinuityMode = "single_subject"
    entities: list[EntitySheet] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    negative_prompt: str = "text, subtitles, watermark, logo, blurry, distorted, low quality, deformed, extra limbs"
    audio: AudioDirection = Field(default_factory=AudioDirection)


class Brief(BaseModel):
    topic: str
    audience: str
    promise: str
    angle: str
    duration_seconds: int = Field(ge=15, le=120)
    platform: str = "youtube_shorts"


class Source(BaseModel):
    title: str
    url: str
    note: str = ""


class Claim(BaseModel):
    id: str
    text: str
    status: ClaimStatus
    source_url: str = ""
    reason: str = ""


class ResearchPack(BaseModel):
    summary: str
    sources: list[Source]
    claims: list[Claim]


class ScriptLine(BaseModel):
    role: BeatRole
    text: str
    speaker_id: str = ""
    claim_ids: list[str] = Field(default_factory=list)


class ScriptDraft(BaseModel):
    title: str
    hook: str
    payoff: str
    lines: list[ScriptLine]
    description: str
    hashtags: list[str] = Field(default_factory=list)


class CriticReport(BaseModel):
    approved: bool
    hook_score: int = Field(ge=1, le=10)
    clarity_score: int = Field(ge=1, le=10)
    originality_score: int = Field(ge=1, le=10)
    pacing_score: int = Field(ge=1, le=10)
    monetization_risk: Literal["low", "medium", "high"]
    feedback: list[str] = Field(default_factory=list)


class Scene(BaseModel):
    number: int
    start_second: float
    duration_seconds: float
    role: BeatRole
    speaker_id: str = ""
    voiceover: str
    on_screen_text: str
    shot: str
    visual: str
    image_prompt: str = ""
    video_prompt: str = ""
    negative_prompt: str = ""
    entity_ids: list[str] = Field(default_factory=list)
    continuity_from_prev: bool = False
    still_path: str = ""
    end_still_path: str = ""
    last_frame_path: str = ""
    audio_path: str = ""
    audio_duration_seconds: float = 0.0
    clip_path: str = ""
    clip_version: int = 0
    mode: RenderMode = "t2v"
    render_metrics: dict = Field(default_factory=dict)


class ShotRecord(BaseModel):
    number: int
    mode: RenderMode = "t2v"
    start_second: float = 0.0
    duration_seconds: float = 0.0
    fps: int = 16
    width: int = 704
    height: int = 1280
    clip_path: str = ""
    clip_version: int = 0
    last_frame_path: str = ""
    qa_ok: bool = False
    qa_issues: list[str] = Field(default_factory=list)
    est_gpu_cost_usd: float = 0.0


class Timeline(BaseModel):
    width: int = 704
    height: int = 1280
    fps: int = 24
    total_seconds: float = 0.0
    shots: list[ShotRecord] = Field(default_factory=list)


class ScenePack(BaseModel):
    scenes: list[Scene]
    total_seconds: float
