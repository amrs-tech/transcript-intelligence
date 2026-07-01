from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "outputs" / "tables"
CHARTS_DIR = ROOT / "outputs" / "charts"
DATA = PROCESSED_DIR / "enriched_calls.csv"
GEMINI_DATA = PROCESSED_DIR / "enriched_calls_gemini.csv"
TOPICS = TABLES_DIR / "topic_summary.csv"
RISKS = TABLES_DIR / "high_risk_calls.csv"
SENTIMENT = TABLES_DIR / "sentiment_summary.csv"
FEATURES = TABLES_DIR / "top_feature_requests.csv"
ESCALATIONS = TABLES_DIR / "escalation_themes.csv"
COMPARISON = TABLES_DIR / "workflow_comparison.csv"

CHARTS = [
    ("Call Type Distribution", "call_type_distribution.png"),
    ("Topic Frequency", "topic_frequency.png"),
    ("Sentiment by Call Type", "sentiment_by_call_type.png"),
    ("Sentiment by Topic", "sentiment_by_topic.png"),
    ("Topic / Call Type Heatmap", "topic_call_type_heatmap.png"),
    ("Risk Score Distribution", "risk_score_distribution.png"),
    ("Sentiment Recovery Examples", "sentiment_recovery_examples.png"),
]


st.set_page_config(page_title="Transcript Intelligence", layout="wide")
st.title("Transcript Intelligence")

if not DATA.exists():
    st.warning("Run `python -m src.cli --config config/pipeline_config.yaml --run-mode offline` first.")
    st.stop()

calls = pd.read_csv(DATA)
gemini_calls = pd.read_csv(GEMINI_DATA) if GEMINI_DATA.exists() else pd.DataFrame()
topic_summary = pd.read_csv(TOPICS) if TOPICS.exists() else pd.DataFrame()
high_risk = pd.read_csv(RISKS) if RISKS.exists() else pd.DataFrame()
sentiment_summary = pd.read_csv(SENTIMENT) if SENTIMENT.exists() else pd.DataFrame()
feature_requests = pd.read_csv(FEATURES) if FEATURES.exists() else pd.DataFrame()
escalations = pd.read_csv(ESCALATIONS) if ESCALATIONS.exists() else pd.DataFrame()
comparison = pd.read_csv(COMPARISON) if COMPARISON.exists() else pd.DataFrame()


def _pct(series: pd.Series) -> str:
    if series.empty:
        return "n/a"
    return f"{series.mean() * 100:.1f}%"


def _avg(df: pd.DataFrame, column: str) -> str:
    if df.empty or column not in df:
        return "n/a"
    return f"{pd.to_numeric(df[column], errors='coerce').mean():.2f}"


def _confidence_view(df: pd.DataFrame, workflow: str) -> pd.DataFrame:
    columns = [
        "call_id",
        "meeting_title",
        "call_type",
        "call_type_confidence",
        "primary_topic_label",
        "topic_confidence",
        "overall_sentiment_label",
        "sentiment_confidence",
        "risk_level",
        "risk_score",
    ]
    view = df[[column for column in columns if column in df.columns]].copy()
    view.insert(0, "workflow", workflow)
    return view

metric_cols = st.columns(4)
metric_cols[0].metric("Calls", len(calls))
metric_cols[1].metric("High risk", int((calls["risk_level"] == "high").sum()))
metric_cols[2].metric("Avg sentiment", round(float(calls["overall_sentiment_score"].mean()), 3))
metric_cols[3].metric("Topics", calls["primary_topic_label"].nunique())

tab_overview, tab_charts, tab_calls, tab_topics, tab_risk, tab_insights, tab_gemini, tab_compare = st.tabs(
    ["Overview", "Visualizations", "Calls", "Topics", "Risk", "Insights", "Gemini", "Compare"]
)

with tab_overview:
    st.subheader("Pipeline Outputs")
    st.write("The dashboard reads the generated CSV tables and PNG charts from `data/processed` and `outputs`.")
    overview_cols = st.columns(3)
    overview_cols[0].metric("Feature themes", len(feature_requests))
    overview_cols[1].metric("Escalation themes", len(escalations))
    overview_cols[2].metric("Gemini rows", len(gemini_calls) if not gemini_calls.empty else 0)
    if not sentiment_summary.empty:
        st.subheader("Sentiment Summary")
        st.dataframe(sentiment_summary, use_container_width=True)

with tab_charts:
    st.subheader("Generated Visualizations")
    available = [(title, CHARTS_DIR / filename) for title, filename in CHARTS if (CHARTS_DIR / filename).exists()]
    if not available:
        st.warning("No chart images found. Run the CLI pipeline first.")
    else:
        for index in range(0, len(available), 2):
            cols = st.columns(2)
            for col, (title, path) in zip(cols, available[index : index + 2]):
                with col:
                    st.caption(title)
                    st.image(str(path), use_container_width=True)

with tab_calls:
    st.subheader("Offline Enriched Calls")
    st.subheader("Offline Confidence View")
    st.dataframe(_confidence_view(calls, "offline"), use_container_width=True)
    st.subheader("Full Offline Table")
    st.dataframe(calls, use_container_width=True)
with tab_topics:
    st.subheader("Topic Summary")
    st.dataframe(topic_summary, use_container_width=True)
with tab_risk:
    st.subheader("High Risk Calls")
    st.dataframe(high_risk, use_container_width=True)
with tab_insights:
    st.subheader("Top Feature Requests")
    st.dataframe(feature_requests, use_container_width=True)
    st.subheader("Escalation Themes")
    st.dataframe(escalations, use_container_width=True)
with tab_gemini:
    if gemini_calls.empty:
        st.info("No Gemini outputs found. Run `python -m src.cli --config config/pipeline_config.yaml --run-mode both` after adding GEMINI_API_KEY.")
    else:
        st.subheader("Gemini Metrics")
        gemini_cols = st.columns(5)
        gemini_cols[0].metric("Gemini rows", len(gemini_calls))
        gemini_cols[1].metric("Needs review", int(gemini_calls.get("needs_review", pd.Series(dtype=bool)).sum()))
        gemini_cols[2].metric("Avg call type confidence", _avg(gemini_calls, "call_type_confidence"))
        gemini_cols[3].metric("Avg topic confidence", _avg(gemini_calls, "topic_confidence"))
        gemini_cols[4].metric("Avg sentiment confidence", _avg(gemini_calls, "sentiment_confidence"))
        st.subheader("Gemini Confidence View")
        st.dataframe(_confidence_view(gemini_calls, "gemini"), use_container_width=True)
        st.subheader("Gemini Enriched Calls")
        st.dataframe(gemini_calls, use_container_width=True)
        gemini_topic_path = TABLES_DIR / "topic_summary_gemini.csv"
        gemini_sentiment_path = TABLES_DIR / "sentiment_summary_gemini.csv"
        if gemini_topic_path.exists():
            st.subheader("Gemini Topic Summary")
            st.dataframe(pd.read_csv(gemini_topic_path), use_container_width=True)
        if gemini_sentiment_path.exists():
            st.subheader("Gemini Sentiment Summary")
            st.dataframe(pd.read_csv(gemini_sentiment_path), use_container_width=True)
with tab_compare:
    if comparison.empty:
        st.info("No comparison output found. Run `python -m src.cli --config config/pipeline_config.yaml --run-mode both`.")
    else:
        st.subheader("Offline vs Gemini Comparison")
        compare_cols = st.columns(6)
        compare_cols[0].metric("Compared calls", len(comparison))
        compare_cols[1].metric("Call type match", f"{comparison['call_type_match'].mean() * 100:.1f}%")
        compare_cols[2].metric("Topic match", f"{comparison['topic_match'].mean() * 100:.1f}%")
        compare_cols[3].metric("Offline vs metadata hint", _pct(comparison.loc[comparison.get("metadata_call_type_hint", pd.Series(dtype=object)).notna(), "offline_matches_metadata_hint"]))
        compare_cols[4].metric("Gemini vs metadata hint", _pct(comparison.loc[comparison.get("metadata_call_type_hint", pd.Series(dtype=object)).notna(), "gemini_matches_metadata_hint"]))
        compare_cols[5].metric("Needs review", int(comparison.get("gemini_needs_review", pd.Series(dtype=bool)).sum()))

        st.subheader("Confidence Summary")
        summary_rows = []
        for label, df in [("offline", calls), ("gemini", gemini_calls)]:
            if df.empty:
                continue
            summary_rows.append(
                {
                    "workflow": label,
                    "rows": len(df),
                    "avg_call_type_confidence": _avg(df, "call_type_confidence"),
                    "avg_topic_confidence": _avg(df, "topic_confidence"),
                    "avg_sentiment_confidence": _avg(df, "sentiment_confidence"),
                    "avg_risk_score": _avg(df, "risk_score"),
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        if not gemini_calls.empty:
            st.subheader("Side-by-Side Confidence By Call")
            offline_conf = _confidence_view(calls, "offline").add_prefix("offline_")
            gemini_conf = _confidence_view(gemini_calls, "gemini").add_prefix("gemini_")
            joined = offline_conf.merge(gemini_conf, left_on="offline_call_id", right_on="gemini_call_id", how="inner")
            show_columns = [
                "offline_call_id",
                "offline_meeting_title",
                "offline_call_type",
                "offline_call_type_confidence",
                "gemini_call_type",
                "gemini_call_type_confidence",
                "offline_primary_topic_label",
                "offline_topic_confidence",
                "gemini_primary_topic_label",
                "gemini_topic_confidence",
                "offline_overall_sentiment_label",
                "gemini_overall_sentiment_label",
                "offline_risk_score",
                "gemini_risk_score",
            ]
            st.dataframe(joined[[column for column in show_columns if column in joined.columns]], use_container_width=True)

        st.subheader("Full Comparison Table")
        st.dataframe(comparison, use_container_width=True)
