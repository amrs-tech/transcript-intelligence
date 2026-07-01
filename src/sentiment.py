from __future__ import annotations

import pandas as pd


POSITIVE = {
    "good", "great", "excellent", "helpful", "valuable", "love", "happy", "resolved", "works", "success",
    "improved", "appreciate", "thanks", "clear", "confident", "positive", "saved"
}
NEGATIVE = {
    "bad", "broken", "bug", "issue", "error", "failed", "failure", "frustrated", "concern", "risk", "churn",
    "cancel", "blocked", "delay", "missing", "timeout", "unacceptable", "escalate", "urgent", "problem"
}


def score_text(text: str) -> float:
    words = [token.strip(".,!?;:()[]\"'").lower() for token in str(text or "").split()]
    if not words:
        return 0.0
    pos = sum(1 for word in words if word in POSITIVE)
    neg = sum(1 for word in words if word in NEGATIVE)
    signal_count = pos + neg
    if signal_count == 0:
        return 0.0

    # Dampen low-evidence windows so a few positive/negative keywords do not
    # saturate an entire transcript segment at +1.0 or -1.0.
    raw_polarity = (pos - neg) / signal_count
    evidence_weight = min(1.0, signal_count / 8)
    return max(-1.0, min(1.0, raw_polarity * (0.35 + 0.65 * evidence_weight)))


def label_for_score(score: float) -> str:
    if score <= -0.15:
        return "negative"
    if score >= 0.15:
        return "positive"
    return "neutral"


def _window_scores(group: pd.DataFrame) -> tuple[float, float, float]:
    if group.empty:
        return 0.0, 0.0, 0.0
    ordered = group.reset_index(drop=True)
    chunks = []
    size = max(1, len(ordered) // 3)
    for idx in range(3):
        start = idx * size
        stop = len(ordered) if idx == 2 else (idx + 1) * size
        chunks.append(score_text(" ".join(ordered.iloc[start:stop]["text"].fillna("").astype(str).tolist())))
    return tuple(chunks)


def enrich_sentiment(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    utterances = utterances_df.copy()
    if not utterances.empty:
        utterances["utterance_sentiment_score"] = utterances["text"].fillna("").astype(str).map(score_text).round(3)
        utterances["utterance_sentiment_label"] = utterances["utterance_sentiment_score"].map(label_for_score)
    rows = []
    for _, call in calls_df.iterrows():
        call_utts = utterances[utterances["call_id"] == call["call_id"]] if not utterances.empty else pd.DataFrame()
        text = " ".join(call_utts["text"].fillna("").astype(str).tolist()) if not call_utts.empty else call.get("analysis_text", "")
        score = score_text(text)
        start, middle, end = _window_scores(call_utts)
        evidence = []
        for _, utt in call_utts.iterrows():
            s = float(utt.get("utterance_sentiment_score", 0))
            if abs(s) >= 0.25 and len(evidence) < 3:
                evidence.append(str(utt.get("text", ""))[:160])
        rows.append(
            {
                "overall_sentiment_score": round(score, 3),
                "overall_sentiment_label": label_for_score(score),
                "sentiment_confidence": round(min(0.95, 0.45 + abs(score)), 2),
                "sentiment_evidence": " | ".join(evidence),
                "sentiment_start": round(start, 3),
                "sentiment_middle": round(middle, 3),
                "sentiment_end": round(end, 3),
                "sentiment_recovery_score": round(end - start, 3),
                "sentiment_trajectory_label": trajectory_label(end - start),
            }
        )
    calls = pd.concat([calls_df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return calls, utterances


def trajectory_label(delta: float) -> str:
    if delta >= 0.25:
        return "improved"
    if delta <= -0.25:
        return "declined"
    return "stable"


def build_sentiment_summary(calls_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for grouping_type, column in [("call_type", "call_type"), ("topic", "primary_topic_label")]:
        if column not in calls_df:
            continue
        for value, group in calls_df.groupby(column, dropna=False):
            avg = float(group["overall_sentiment_score"].mean()) if len(group) else 0.0
            rows.append(
                {
                    "grouping_type": grouping_type,
                    "grouping_value": value,
                    "call_count": len(group),
                    "avg_sentiment_score": round(avg, 3),
                    "negative_call_count": int((group["overall_sentiment_label"] == "negative").sum()),
                    "positive_call_count": int((group["overall_sentiment_label"] == "positive").sum()),
                    "neutral_call_count": int((group["overall_sentiment_label"] == "neutral").sum()),
                    "interpretation": _interpret_sentiment(grouping_type, value, avg),
                }
            )
    return pd.DataFrame(rows)


def _interpret_sentiment(grouping_type: str, value: str, avg: float) -> str:
    if avg < -0.15:
        return f"{value} has negative sentiment concentration and should be reviewed for root-cause drivers."
    if avg > 0.15:
        return f"{value} contains positive value signals worth capturing for enablement or renewal stories."
    return f"{value} is broadly neutral; inspect high-risk calls for pockets of dissatisfaction."
