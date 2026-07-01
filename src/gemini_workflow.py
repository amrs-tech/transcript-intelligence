from __future__ import annotations

import json
import os
import time
from typing import Any

import pandas as pd
from tqdm import tqdm

from .call_type_hints import strong_call_type_hint
from .insight_extraction import aggregate_escalations, aggregate_feature_requests
from .llm_client import LLMClient
from .preprocess import truncate_for_llm
from .schemas import GeminiBatchAnalysis, GeminiCallAnalysis
from .sentiment import build_sentiment_summary
from .topic_modeling import build_topic_summary
from .utils import dump_json, project_path


def run_gemini_workflow(calls_df: pd.DataFrame, taxonomy: dict[str, Any], config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    client = LLMClient(config)
    client.require_enabled()
    runtime = config.get("runtime", {})
    max_chars = int(runtime.get("max_transcript_chars_for_llm", 12000))
    batch_size = _env_int("LLM_BATCH_SIZE", int(runtime.get("llm_batch_size", 5)))
    max_batch_chars = _env_int("LLM_MAX_BATCH_CHARS", int(runtime.get("llm_max_batch_chars", 45000)))
    request_sleep_seconds = _env_float("LLM_REQUEST_SLEEP_SECONDS", float(runtime.get("llm_request_sleep_seconds", 2.0)))
    rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    escalation_rows: list[dict[str, Any]] = []
    total_calls = len(calls_df)
    batches = _build_batches(calls_df, taxonomy, max_chars, batch_size, max_batch_chars)
    progress_path = project_path("outputs/tables/gemini_progress.json")
    dump_json(
        progress_path,
        {
            "status": "running",
            "workflow": "gemini",
            "completed_calls": 0,
            "total_calls": total_calls,
            "total_batches": len(batches),
            "batch_size": batch_size,
            "max_batch_chars": max_batch_chars,
            "last_call_id": "",
            "message": "Gemini workflow started with prompt batching.",
        },
    )

    completed_calls = 0
    iterator = tqdm(batches, total=len(batches), desc="Gemini batches", unit="batch")
    for batch_index, batch in enumerate(iterator, start=1):
        batch_call_ids = [str(call.get("call_id", "")) for call in batch["calls"]]
        iterator.set_postfix_str(f"{batch_index}/{len(batches)} calls={len(batch['calls'])}")
        request_batch = {
            "taxonomy": batch["taxonomy"],
            "calls": [{key: value for key, value in call.items() if key != "_source_call"} for call in batch["calls"]],
        }
        batch_result = client.complete_json("gemini_batch_call_analysis.md", request_batch, GeminiBatchAnalysis)
        result_by_call_id = _validated_batch_items(batch_result, batch_call_ids)

        for call_payload in batch["calls"]:
            call = call_payload["_source_call"]
            call_id = str(call.get("call_id", ""))
            result = result_by_call_id.get(call_id)
            if result is None:
                single_payload = _build_payload(call, taxonomy, max_chars)
                result = client.complete_json("gemini_call_analysis.md", single_payload, GeminiCallAnalysis)
            if result is None:
                result = _fallback_result(call)
            _append_result_rows(result, call, rows, action_rows, feature_rows, escalation_rows)

        completed_calls += len(batch["calls"])
        dump_json(
            progress_path,
            {
                "status": "running",
                "workflow": "gemini",
                "completed_calls": completed_calls,
                "total_calls": total_calls,
                "completed_batches": batch_index,
                "total_batches": len(batches),
                "batch_size": batch_size,
                "max_batch_chars": max_batch_chars,
                "percent_complete": round(completed_calls / max(1, total_calls) * 100, 1),
                "last_call_id": batch_call_ids[-1] if batch_call_ids else "",
                "message": "Gemini workflow is processing batched calls.",
            },
        )
        if request_sleep_seconds > 0 and batch_index < len(batches):
            time.sleep(request_sleep_seconds)

    enriched = pd.DataFrame(rows)
    action_items = pd.DataFrame(action_rows, columns=["call_id", "action_item", "owner_hint", "evidence", "status_hint", "workflow"])
    feature_mentions = pd.DataFrame(feature_rows, columns=["call_id", "feature_or_gap", "evidence", "sentiment", "workflow"])
    escalations = pd.DataFrame(escalation_rows, columns=["call_id", "escalation_theme", "severity_hint", "related_topics", "evidence", "workflow"])
    dump_json(
        progress_path,
        {
            "status": "completed",
            "workflow": "gemini",
            "completed_calls": total_calls,
            "total_calls": total_calls,
            "percent_complete": 100.0,
            "last_call_id": str(calls_df.iloc[-1].get("call_id", "")) if total_calls else "",
            "message": "Gemini workflow completed and outputs are being saved.",
        },
    )
    return {
        "calls": enriched,
        "topic_summary": build_topic_summary(enriched),
        "sentiment_summary": build_sentiment_summary(enriched),
        "action_items": action_items,
        "feature_requests": feature_mentions,
        "top_feature_requests": aggregate_feature_requests(feature_mentions),
        "escalations": escalations,
        "escalation_themes": aggregate_escalations(escalations),
        "high_risk_calls": _high_risk_calls(enriched),
    }


def _build_payload(call: pd.Series, taxonomy: dict[str, Any], max_chars: int) -> dict[str, Any]:
    payload = _build_call_payload(call, max_chars)
    payload["taxonomy"] = _taxonomy_payload(taxonomy)
    return payload


def _taxonomy_payload(taxonomy: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": theme.get("id"),
            "label": theme.get("label"),
            "stakeholder_owner": theme.get("stakeholder_owner"),
            "keywords": theme.get("keywords", [])[:12],
        }
        for theme in taxonomy.get("themes", [])
    ]


def _build_call_payload(call: pd.Series, max_chars: int) -> dict[str, Any]:
    call_type_hint, call_type_hint_reason = strong_call_type_hint(str(call.get("meeting_title", "")))
    return {
        "call_id": call.get("call_id"),
        "meeting_title": call.get("meeting_title"),
        "meeting_date": call.get("meeting_date"),
        "speaker_count": call.get("speaker_count"),
        "participant_count": call.get("participant_count"),
        "raw_summary": call.get("raw_summary", ""),
        "transcript_excerpt": truncate_for_llm(call.get("transcript_text", ""), max_chars),
        "metadata_call_type_hint": call_type_hint,
        "metadata_call_type_hint_reason": call_type_hint_reason,
    }


def _build_batches(
    calls_df: pd.DataFrame,
    taxonomy: dict[str, Any],
    max_chars: int,
    batch_size: int,
    max_batch_chars: int,
) -> list[dict[str, Any]]:
    batch_size = max(1, batch_size)
    max_batch_chars = max(8000, max_batch_chars)
    taxonomy_payload = _taxonomy_payload(taxonomy)
    batches: list[dict[str, Any]] = []
    current_calls: list[dict[str, Any]] = []
    current_chars = 0

    for _, call in calls_df.iterrows():
        payload = _build_call_payload(call, max_chars)
        payload["_source_call"] = call
        payload_chars = len(json.dumps({key: value for key, value in payload.items() if key != "_source_call"}, default=str))
        if current_calls and (len(current_calls) >= batch_size or current_chars + payload_chars > max_batch_chars):
            batches.append({"taxonomy": taxonomy_payload, "calls": current_calls})
            current_calls = []
            current_chars = 0
        current_calls.append(payload)
        current_chars += payload_chars

    if current_calls:
        batches.append({"taxonomy": taxonomy_payload, "calls": current_calls})
    return batches


def _validated_batch_items(batch_result: GeminiBatchAnalysis | None, expected_call_ids: list[str]) -> dict[str, GeminiCallAnalysis]:
    if batch_result is None:
        return {}
    expected = set(expected_call_ids)
    result_by_call_id: dict[str, GeminiCallAnalysis] = {}
    for item in batch_result.items:
        if item.call_id not in expected:
            continue
        data = item.model_dump()
        call_id = data.pop("call_id")
        result_by_call_id[call_id] = GeminiCallAnalysis.model_validate(data)
    if set(result_by_call_id) != expected:
        return {}
    return result_by_call_id


def _append_result_rows(
    result: GeminiCallAnalysis,
    call: pd.Series,
    rows: list[dict[str, Any]],
    action_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    escalation_rows: list[dict[str, Any]],
) -> None:
    result = _apply_call_type_guardrail(result, call)
    data = _normalize_result(result.model_dump())
    data.update(
        {
            "call_id": call["call_id"],
            "source_folder": call.get("source_folder", ""),
            "meeting_title": call.get("meeting_title", ""),
            "word_count": call.get("word_count", 0),
            "speaker_count": call.get("speaker_count", 0),
            "sentiment_start": None,
            "sentiment_middle": None,
            "sentiment_end": None,
            "sentiment_recovery_score": None,
            "workflow": "gemini",
        }
    )
    data["call_type_method"] = "gemini_batched_structured_json"
    data["topic_method"] = "gemini_batched_structured_json_with_taxonomy_guardrails"
    data["call_type_evidence"] = " | ".join(data.get("call_type_evidence", []))
    data["topic_evidence"] = " | ".join(data.get("topic_evidence", []))
    data["sentiment_evidence"] = " | ".join(data.get("sentiment_evidence", []))
    data["risk_reasons"] = " | ".join(data.get("risk_reasons", []))
    data["secondary_topics"] = " | ".join(data.get("secondary_topics", []))
    data["escalation_evidence"] = " | ".join(data.get("escalation_evidence", []))
    data["action_item_count"] = len(result.action_items)
    data["feature_request_count"] = len(result.feature_requests)
    rows.append(data)

    for item in result.action_items:
        action_rows.append(
            {
                "call_id": call["call_id"],
                "action_item": item,
                "owner_hint": result.recommended_owner,
                "evidence": item,
                "status_hint": "open",
                "workflow": "gemini",
            }
        )
    for item in result.feature_requests:
        feature_rows.append(
            {
                "call_id": call["call_id"],
                "feature_or_gap": item[:90],
                "evidence": item,
                "sentiment": result.overall_sentiment_score,
                "workflow": "gemini",
            }
        )
    if result.escalation_flag:
        escalation_rows.append(
            {
                "call_id": call["call_id"],
                "escalation_theme": result.primary_topic_label,
                "severity_hint": result.risk_level,
                "related_topics": " | ".join(result.secondary_topics),
                "evidence": " | ".join(result.escalation_evidence or result.risk_reasons),
                "workflow": "gemini",
            }
        )


def _normalize_result(data: dict[str, Any]) -> dict[str, Any]:
    data["call_type_confidence"] = _clamp(data.get("call_type_confidence", 0.0), 0.0, 1.0)
    data["topic_confidence"] = _clamp(data.get("topic_confidence", 0.0), 0.0, 1.0)
    data["sentiment_confidence"] = _clamp(data.get("sentiment_confidence", 0.0), 0.0, 1.0)
    data["overall_sentiment_score"] = _clamp(data.get("overall_sentiment_score", 0.0), -1.0, 1.0)
    data["risk_score"] = _clamp(data.get("risk_score", 0.0), 0.0, 1.0)
    return data


def _clamp(value: Any, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = low
    return round(max(low, min(high, number)), 3)


def _fallback_result(call: pd.Series) -> GeminiCallAnalysis:
    call_type_hint, call_type_hint_reason = strong_call_type_hint(str(call.get("meeting_title", "")))
    if call_type_hint:
        return GeminiCallAnalysis(
            call_type=call_type_hint,
            call_type_confidence=0.82,
            call_type_evidence=[call_type_hint_reason],
            primary_topic="needs_review",
            primary_topic_label="Needs review",
            secondary_topics=[],
            topic_confidence=0.0,
            topic_evidence=["Gemini analysis failed or returned invalid JSON"],
            overall_sentiment_label="neutral",
            overall_sentiment_score=0.0,
            sentiment_confidence=0.0,
            sentiment_evidence=[],
            risk_score=0.0,
            risk_level="low",
            risk_reasons=["Gemini analysis unavailable; call type recovered from high-precision metadata hint"],
            action_items=[],
            feature_requests=[],
            escalation_flag=False,
            escalation_evidence=[],
            recommended_owner="Analyst",
            recommended_next_action="Review manually because Gemini analysis was unavailable.",
            reasoning_summary=f"Gemini branch failed validation; call type recovered from metadata guardrail: {call_type_hint_reason}",
            needs_review=True,
        )
    return GeminiCallAnalysis(
        call_type="unknown_or_mixed",
        call_type_confidence=0.0,
        call_type_evidence=["Gemini analysis failed or returned invalid JSON"],
        primary_topic="needs_review",
        primary_topic_label="Needs review",
        secondary_topics=[],
        topic_confidence=0.0,
        topic_evidence=["Gemini analysis failed or returned invalid JSON"],
        overall_sentiment_label="neutral",
        overall_sentiment_score=0.0,
        sentiment_confidence=0.0,
        sentiment_evidence=[],
        risk_score=0.0,
        risk_level="low",
        risk_reasons=["Gemini analysis unavailable"],
        action_items=[],
        feature_requests=[],
        escalation_flag=False,
        escalation_evidence=[],
        recommended_owner="Analyst",
        recommended_next_action="Review manually because Gemini analysis was unavailable.",
        reasoning_summary="Gemini branch could not produce a validated result.",
        needs_review=True,
    )


def _apply_call_type_guardrail(result: GeminiCallAnalysis, call: pd.Series) -> GeminiCallAnalysis:
    call_type_hint, call_type_hint_reason = strong_call_type_hint(str(call.get("meeting_title", "")))
    if not call_type_hint or result.call_type == call_type_hint:
        result.call_type_confidence = _calibrate_confidence(result.call_type_confidence, result.needs_review)
        return result

    original = result.call_type
    result.call_type = call_type_hint
    result.call_type_confidence = 0.88 if not result.needs_review else 0.72
    result.call_type_evidence = [call_type_hint_reason, *result.call_type_evidence[:2]]
    result.reasoning_summary = (
        f"Call type overridden from {original} to {call_type_hint} by metadata guardrail. "
        f"{result.reasoning_summary}"
    )
    result.needs_review = True
    return result


def _calibrate_confidence(confidence: float, needs_review: bool) -> float:
    confidence = _clamp(confidence, 0.0, 1.0)
    if needs_review:
        return min(confidence, 0.7)
    if confidence >= 0.99:
        return 0.92
    return confidence


def _high_risk_calls(calls_df: pd.DataFrame) -> pd.DataFrame:
    if calls_df.empty:
        return pd.DataFrame()
    rows = calls_df[calls_df["risk_level"] == "high"].copy()
    if rows.empty:
        rows = calls_df.sort_values("risk_score", ascending=False).head(10).copy()
    columns = [
        "call_id",
        "meeting_title",
        "call_type",
        "primary_topic_label",
        "risk_score",
        "risk_level",
        "risk_reasons",
        "sentiment_evidence",
        "recommended_owner",
        "recommended_next_action",
    ]
    return rows[[column for column in columns if column in rows.columns]].rename(columns={"sentiment_evidence": "evidence"})


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default
