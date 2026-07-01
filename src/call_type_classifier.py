from __future__ import annotations

from collections import Counter

import pandas as pd

from .utils import normalize_ws


CALL_TYPE_KEYWORDS = {
    "support": ["support", "case", "ticket", "issue", "error", "bug", "not working", "troubleshoot", "incident", "escalation", "broken"],
    "external_account": ["renewal", "adoption", "account", "customer success", "feedback", "roadmap", "contract", "qbr", "value", "pricing"],
    "internal": ["sprint", "standup", "architecture", "deployment", "engineering", "planning", "release", "dependency", "internal", "backlog"],
}


def classify_call_type(row: pd.Series) -> dict[str, object]:
    text = normalize_ws(f"{row.get('meeting_title', '')} {row.get('raw_summary', '')} {row.get('analysis_text', '')}").lower()
    scores: Counter[str] = Counter()
    evidence: dict[str, list[str]] = {label: [] for label in CALL_TYPE_KEYWORDS}
    for label, keywords in CALL_TYPE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                scores[label] += 2 if keyword in str(row.get("meeting_title", "")).lower() else 1
                if len(evidence[label]) < 4:
                    evidence[label].append(keyword)
    if not scores:
        return {
            "call_type": "unknown_or_mixed",
            "call_type_confidence": 0.25,
            "call_type_evidence": "insufficient call type signals",
            "call_type_method": "rules_fallback",
        }
    top, top_score = scores.most_common(1)[0]
    second_score = scores.most_common(2)[1][1] if len(scores) > 1 else 0
    if top_score == second_score and top_score < 4:
        label = "unknown_or_mixed"
        confidence = 0.35
    else:
        label = top
        confidence = min(0.95, 0.45 + (top_score - second_score) / max(6, top_score + second_score))
    return {
        "call_type": label,
        "call_type_confidence": round(float(confidence), 2),
        "call_type_evidence": " | ".join(evidence.get(top, [])) or "keyword rules",
        "call_type_method": "metadata_title_transcript_rules",
    }


def enrich_call_types(calls_df: pd.DataFrame) -> pd.DataFrame:
    if calls_df.empty:
        return calls_df
    results = calls_df.apply(classify_call_type, axis=1, result_type="expand")
    return pd.concat([calls_df.reset_index(drop=True), results.reset_index(drop=True)], axis=1)
