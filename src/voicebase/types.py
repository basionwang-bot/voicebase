from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Consent(BaseModel):
    registration: bool = False
    personal_context: bool = False
    evaluation_retention: bool = False
    training: bool = False
    cloning: bool = False


class SessionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    application_id: str = Field(default="local-demo", min_length=1, max_length=80)
    agent_name: str = Field(default="助手", min_length=1, max_length=24)
    sample_rate: Literal[16000] = 16000
    min_identity_speech_s: float = Field(default=1.5, ge=1.5, le=5)
    identity_threshold: float = Field(default=0.65, ge=0, le=1)
    identity_margin: float = Field(default=0.08, ge=0, le=1)
    silence_ms: int = Field(default=500, ge=200, le=2000)
    max_turn_s: float = Field(default=30, ge=5, le=60)
    retain_evaluation: bool = False


class ContextRef(BaseModel):
    application_id: str
    speaker_id: str
    profile_version: int


class SpeechEvent(BaseModel):
    session_id: str
    application_id: str
    turn_id: str
    revision: int = 1
    start_s: float
    end_s: float
    speaker_id: str | None = None
    speaker_label: str = "未确认"
    anonymous_speaker: int | None = None
    transcript: str = ""
    identity_state: Literal["candidate", "confirmed", "unknown"] = "unknown"
    identity_score: float | None = None
    identity_margin: float | None = None
    addressed_to_agent: Literal["yes", "no", "uncertain"] = "uncertain"
    turn_state: Literal["open", "complete", "retracted"] = "open"
    overlap: bool = False
    context_ref: ContextRef | None = None
    reasons: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model_revisions: dict[str, str] = Field(default_factory=dict)
    evidence: Literal["real_audio", "protocol_fixture"] = "real_audio"


class Profile(BaseModel):
    application_id: str
    speaker_id: str
    label: str
    version: int
    embedding_model: str
    preferences: str = ""
    consent: Consent


class ComponentStatus(BaseModel):
    name: str
    state: Literal["ready", "missing", "error", "loading"]
    detail: str = ""
    revision: str = ""
    warmup_ms: float | None = None
