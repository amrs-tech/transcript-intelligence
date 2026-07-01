from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Utterance(BaseModel):
    call_id: str
    utterance_id: str
    speaker_id: str | None = None
    speaker_name: str | None = None
    speaker_role: str | None = None
    speaker_is_customer_like: bool = False
    start_time: str | float | None = None
    end_time: str | float | None = None
    timestamp_text: str | None = None
    text: str
    word_count: int = 0


class CallRecord(BaseModel):
    call_id: str
    source_folder: str
    meeting_title: str | None = None
    meeting_date: str | None = None
    meeting_start_time: str | None = None
    meeting_end_time: str | None = None
    duration_seconds: float | None = None
    participant_count: int = 0
    speaker_count: int = 0
    speakers: str = ""
    speaker_roles: str = ""
    raw_summary: str | None = None
    transcript_text: str = ""
    analysis_text: str = ""
    word_count: int = 0
    utterance_count: int = 0
    has_transcript: bool = False
    has_summary: bool = False
    has_speaker_metadata: bool = False
    has_events: bool = False
    raw_file_list: str = ""
    parse_warnings: list[str] = Field(default_factory=list)


class CallTypeResult(BaseModel):
    call_type: str
    confidence: float
    evidence: list[str] = Field(default_factory=list)
    method: str = "rules"


class TopicAssignment(BaseModel):
    primary_topic: str
    primary_topic_label: str
    secondary_topics: list[str] = Field(default_factory=list)
    confidence: float
    evidence: list[str] = Field(default_factory=list)
    cluster_id: int | None = None
    method: str = "taxonomy_tfidf"


class SentimentResult(BaseModel):
    label: str
    score: float
    confidence: float
    evidence: list[str] = Field(default_factory=list)
    start: float | None = None
    middle: float | None = None
    end: float | None = None
    recovery_score: float | None = None


class RiskResult(BaseModel):
    risk_score: float
    risk_level: str
    risk_reasons: list[str] = Field(default_factory=list)
    recommended_owner: str = "Support"
    recommended_next_action: str = "Review call and assign an accountable follow-up owner."


class InsightItem(BaseModel):
    call_id: str
    text: str
    evidence: str = ""
    owner: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class GeminiCallAnalysis(BaseModel):
    call_type: str
    call_type_confidence: float
    call_type_evidence: list[str] = Field(default_factory=list)
    primary_topic: str
    primary_topic_label: str
    secondary_topics: list[str] = Field(default_factory=list)
    topic_confidence: float
    topic_evidence: list[str] = Field(default_factory=list)
    overall_sentiment_label: str
    overall_sentiment_score: float
    sentiment_confidence: float
    sentiment_evidence: list[str] = Field(default_factory=list)
    risk_score: float
    risk_level: str
    risk_reasons: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    feature_requests: list[str] = Field(default_factory=list)
    escalation_flag: bool = False
    escalation_evidence: list[str] = Field(default_factory=list)
    recommended_owner: str
    recommended_next_action: str
    reasoning_summary: str
    needs_review: bool = False


class GeminiBatchItem(GeminiCallAnalysis):
    call_id: str


class GeminiBatchAnalysis(BaseModel):
    items: list[GeminiBatchItem] = Field(default_factory=list)
