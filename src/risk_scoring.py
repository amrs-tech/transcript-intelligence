from __future__ import annotations

import pandas as pd


RISK_SIGNALS = {
    "renewal/churn": ["renewal", "cancel", "churn", "competitor", "contract", "not seeing value", "trust"],
    "escalation": ["escalate", "escalation", "urgent", "blocked", "tier", "follow up"],
    "defect/outage": ["bug", "broken", "failure", "failed", "timeout", "blackout", "data loss", "not working"],
    "support experience": ["delay", "response", "unacceptable", "enterprise-tier", "frustrated", "documentation"],
    "compliance": ["hipaa", "compliance", "audit", "security", "risk"],
}


def score_call(row: pd.Series, thresholds: dict) -> dict[str, object]:
    text = f"{row.get('meeting_title', '')} {row.get('raw_summary', '')} {row.get('analysis_text', '')}".lower()
    reasons = []
    signal_score = 0.0
    for reason, keywords in RISK_SIGNALS.items():
        hits = [kw for kw in keywords if kw in text]
        if hits:
            signal_score += min(0.18, 0.07 * len(hits))
            reasons.append(f"{reason}: {', '.join(hits[:3])}")
    sentiment_penalty = max(0.0, -float(row.get("overall_sentiment_score", 0))) * 0.45
    escalation_bonus = 0.15 if row.get("escalation_flag") else 0.0
    risk_score = min(1.0, signal_score + sentiment_penalty + escalation_bonus)
    high = float(thresholds.get("high_risk_threshold", 0.70))
    medium = float(thresholds.get("medium_risk_threshold", 0.40))
    level = "high" if risk_score >= high else "medium" if risk_score >= medium else "low"
    owner = _owner_for(row, reasons)
    return {
        "risk_score": round(risk_score, 3),
        "risk_level": level,
        "risk_reasons": " | ".join(reasons) if reasons else "No strong risk signals detected",
        "recommended_owner": owner,
        "recommended_next_action": _next_action(level, owner, row),
    }


def enrich_risk(calls_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    thresholds = config.get("risk_scoring", {})
    results = calls_df.apply(lambda row: score_call(row, thresholds), axis=1, result_type="expand")
    return pd.concat([calls_df.reset_index(drop=True), results.reset_index(drop=True)], axis=1)


def _owner_for(row: pd.Series, reasons: list[str]) -> str:
    topic_owner = str(row.get("stakeholder_owner", "Support"))
    text = " ".join(reasons).lower()
    if "renewal" in text or "churn" in text:
        return "Sales/Customer Success"
    if "defect" in text or "compliance" in text:
        return "Engineering/Support"
    if "feature" in str(row.get("primary_topic_label", "")).lower():
        return "Product"
    return topic_owner.split(",")[0]


def _next_action(level: str, owner: str, row: pd.Series) -> str:
    if level == "high":
        return f"{owner} should review within 1 business day, confirm ownership, and communicate the follow-up plan."
    if level == "medium":
        return f"{owner} should batch this with similar themes and assign follow-up in the next operating review."
    return "Monitor as part of trend reporting; no immediate escalation required."
