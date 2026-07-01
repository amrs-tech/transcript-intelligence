from __future__ import annotations

import pandas as pd


REQUIRED_CALL_COLUMNS = [
    "call_id",
    "source_folder",
    "meeting_title",
    "transcript_text",
    "call_type",
    "call_type_confidence",
    "primary_topic_label",
    "topic_confidence",
    "overall_sentiment_label",
    "overall_sentiment_score",
    "risk_score",
    "risk_level",
]


def validate_outputs(calls_df: pd.DataFrame, utterances_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in REQUIRED_CALL_COLUMNS:
        present = column in calls_df.columns
        missing = int(calls_df[column].isna().sum()) if present else len(calls_df)
        rows.append(
            {
                "check": f"required_column:{column}",
                "status": "pass" if present and missing == 0 else "review",
                "detail": f"present={present}; missing_values={missing}",
            }
        )
    rows.append({"check": "utterance_linkage", "status": "pass" if set(utterances_df.get("call_id", [])) <= set(calls_df.get("call_id", [])) else "fail", "detail": "Every utterance call_id should map to a call row."})
    rows.append({"check": "confidence_bounds", "status": "pass" if _confidence_bounds(calls_df) else "fail", "detail": "Confidence and score fields should stay within expected ranges."})
    return pd.DataFrame(rows)


def build_qa_sample(calls_df: pd.DataFrame, sample_size: int = 12) -> pd.DataFrame:
    if calls_df.empty:
        return pd.DataFrame()
    sample = calls_df.sort_values(["risk_score", "topic_confidence"], ascending=[False, True]).head(sample_size).copy()
    sample["manual_call_type_label"] = ""
    sample["manual_topic_label"] = ""
    sample["manual_sentiment_label"] = ""
    sample["review_notes"] = ""
    columns = [
        "call_id",
        "meeting_title",
        "call_type",
        "call_type_confidence",
        "primary_topic_label",
        "topic_confidence",
        "overall_sentiment_label",
        "overall_sentiment_score",
        "risk_level",
        "risk_score",
        "call_type_evidence",
        "topic_evidence",
        "sentiment_evidence",
        "manual_call_type_label",
        "manual_topic_label",
        "manual_sentiment_label",
        "review_notes",
    ]
    return sample[[column for column in columns if column in sample.columns]]


def _confidence_bounds(calls_df: pd.DataFrame) -> bool:
    for column in ["call_type_confidence", "topic_confidence", "sentiment_confidence", "risk_score"]:
        if column in calls_df.columns and not calls_df[column].between(0, 1).all():
            return False
    return True
