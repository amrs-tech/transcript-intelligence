from __future__ import annotations

from collections import Counter, defaultdict
import re

import pandas as pd


ACTION_PATTERNS = ["follow up", "send", "share", "schedule", "create", "open", "review", "confirm", "escalate", "update", "plan"]
FEATURE_PATTERNS = ["feature", "request", "would like", "missing", "roadmap", "enhancement", "gap", "undocumented", "need a way"]
ESCALATION_PATTERNS = ["escalate", "escalation", "blocked", "urgent", "tier", "engineering", "follow up", "incident"]


def extract_all_insights(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    action_items = extract_action_items(calls_df, utterances_df)
    feature_requests = extract_feature_requests(calls_df, utterances_df)
    escalations = extract_escalations(calls_df, utterances_df)
    calls = calls_df.copy()
    calls["action_item_count"] = calls["call_id"].map(action_items.groupby("call_id").size()).fillna(0).astype(int)
    calls["feature_request_count"] = calls["call_id"].map(feature_requests.groupby("call_id").size()).fillna(0).astype(int)
    calls["escalation_flag"] = calls["call_id"].isin(escalations["call_id"] if not escalations.empty else [])
    return calls, action_items, feature_requests, escalations


def extract_action_items(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, call in calls_df.iterrows():
        summary = str(call.get("raw_summary", ""))
        summary_items = re.split(r"\s\|\s|;|\n", summary)
        candidates = [item for item in summary_items if any(pattern in item.lower() for pattern in ACTION_PATTERNS)]
        call_utts = utterances_df[utterances_df["call_id"] == call["call_id"]] if not utterances_df.empty else pd.DataFrame()
        for _, utt in call_utts.iterrows():
            text = str(utt.get("text", ""))
            if any(pattern in text.lower() for pattern in ACTION_PATTERNS) and len(candidates) < 8:
                candidates.append(text)
        for idx, item in enumerate(candidates[:8]):
            rows.append(
                {
                    "call_id": call["call_id"],
                    "action_item": item.strip()[:300],
                    "owner_hint": _owner_hint(item),
                    "evidence": item.strip()[:300],
                    "status_hint": "open",
                }
            )
    return pd.DataFrame(rows, columns=["call_id", "action_item", "owner_hint", "evidence", "status_hint"])


def extract_feature_requests(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> pd.DataFrame:
    mentions = []
    for _, call in calls_df.iterrows():
        texts = [str(call.get("raw_summary", ""))]
        if not utterances_df.empty:
            texts.extend(utterances_df.loc[utterances_df["call_id"] == call["call_id"], "text"].fillna("").astype(str).tolist())
        for text in texts:
            lower = text.lower()
            if any(pattern in lower for pattern in FEATURE_PATTERNS):
                mentions.append(
                    {
                        "call_id": call["call_id"],
                        "feature_or_gap": _short_theme(text),
                        "evidence": text[:280],
                        "sentiment": call.get("overall_sentiment_score", 0),
                    }
                )
    return pd.DataFrame(mentions, columns=["call_id", "feature_or_gap", "evidence", "sentiment"])


def aggregate_feature_requests(feature_mentions: pd.DataFrame) -> pd.DataFrame:
    if feature_mentions.empty:
        return pd.DataFrame(columns=["feature_or_gap", "mention_count", "related_call_ids", "avg_sentiment_score", "business_impact", "evidence_examples", "suggested_product_action"])
    rows = []
    for feature, group in feature_mentions.groupby("feature_or_gap"):
        rows.append(
            {
                "feature_or_gap": feature,
                "mention_count": len(group),
                "related_call_ids": " | ".join(sorted(set(group["call_id"].astype(str)))[:8]),
                "avg_sentiment_score": round(float(group["sentiment"].mean()), 3),
                "business_impact": "Repeated product feedback may indicate adoption friction, support load, or roadmap opportunity.",
                "evidence_examples": " | ".join(group["evidence"].head(4).astype(str).tolist()),
                "suggested_product_action": "Review examples in discovery, size customer impact, and decide whether to document, fix, or roadmap.",
            }
        )
    return pd.DataFrame(rows).sort_values(["mention_count", "feature_or_gap"], ascending=[False, True])


def extract_escalations(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, call in calls_df.iterrows():
        evidence = []
        texts = [str(call.get("meeting_title", "")), str(call.get("raw_summary", ""))]
        if not utterances_df.empty:
            texts.extend(utterances_df.loc[utterances_df["call_id"] == call["call_id"], "text"].fillna("").astype(str).tolist())
        for text in texts:
            if any(pattern in text.lower() for pattern in ESCALATION_PATTERNS):
                evidence.append(text[:220])
            if len(evidence) >= 4:
                break
        if evidence:
            rows.append(
                {
                    "call_id": call["call_id"],
                    "escalation_theme": call.get("primary_topic_label", "Escalation/handoff"),
                    "severity_hint": "high" if call.get("overall_sentiment_score", 0) < -0.15 else "medium",
                    "related_topics": call.get("secondary_topics", ""),
                    "evidence": " | ".join(evidence),
                }
            )
    return pd.DataFrame(rows, columns=["call_id", "escalation_theme", "severity_hint", "related_topics", "evidence"])


def aggregate_escalations(escalations: pd.DataFrame) -> pd.DataFrame:
    if escalations.empty:
        return pd.DataFrame(columns=["escalation_theme", "call_count", "severity_hint", "related_topics", "example_call_ids", "evidence_examples", "recommended_process_improvement"])
    rows = []
    for theme, group in escalations.groupby("escalation_theme"):
        severity_counts = Counter(group["severity_hint"])
        rows.append(
            {
                "escalation_theme": theme,
                "call_count": len(group),
                "severity_hint": severity_counts.most_common(1)[0][0],
                "related_topics": " | ".join(sorted(set(group["related_topics"].dropna().astype(str)))[:5]),
                "example_call_ids": " | ".join(group["call_id"].head(6).astype(str).tolist()),
                "evidence_examples": " | ".join(group["evidence"].head(3).astype(str).tolist()),
                "recommended_process_improvement": "Clarify escalation ownership, standardize handoff notes, and review repeated themes with Support and Engineering.",
            }
        )
    return pd.DataFrame(rows).sort_values(["call_count", "escalation_theme"], ascending=[False, True])


def _owner_hint(text: str) -> str:
    lower = str(text).lower()
    if any(word in lower for word in ["engineering", "bug", "api", "connector"]):
        return "Engineering"
    if any(word in lower for word in ["account", "renewal", "executive"]):
        return "Sales/CS"
    if any(word in lower for word in ["feature", "roadmap", "documentation"]):
        return "Product"
    return "Support"


def _short_theme(text: str) -> str:
    text = " ".join(str(text or "").split())
    for marker in ["missing", "undocumented", "feature", "request", "gap", "would like", "need"]:
        idx = text.lower().find(marker)
        if idx >= 0:
            return text[idx : idx + 90].strip(" .,:;")
    return text[:90].strip(" .,:;") or "Product feedback"
