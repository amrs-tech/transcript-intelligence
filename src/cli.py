from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .call_type_hints import strong_call_type_hint
from .call_type_classifier import enrich_call_types
from .evaluation import build_qa_sample, validate_outputs
from .gemini_workflow import run_gemini_workflow
from .ingest import ingest_dataset
from .insight_extraction import aggregate_escalations, aggregate_feature_requests, extract_all_insights
from .report_builder import (
    build_demo_script,
    build_executive_summary,
    build_limitations_and_roadmap,
    build_methodology_notes,
    build_slide_deck_outline,
)
from .risk_scoring import enrich_risk
from .sentiment import build_sentiment_summary, enrich_sentiment
from .topic_modeling import assign_topics, build_topic_summary
from .utils import ensure_dirs, load_yaml, project_path
from .visualizations import save_all_charts


ENRICHED_COLUMNS = [
    "call_id",
    "source_folder",
    "meeting_title",
    "word_count",
    "speaker_count",
    "call_type",
    "call_type_confidence",
    "primary_topic_label",
    "secondary_topics",
    "topic_confidence",
    "overall_sentiment_label",
    "overall_sentiment_score",
    "sentiment_confidence",
    "sentiment_start",
    "sentiment_middle",
    "sentiment_end",
    "sentiment_recovery_score",
    "sentiment_trajectory_label",
    "risk_level",
    "risk_score",
    "action_item_count",
    "feature_request_count",
    "escalation_flag",
    "recommended_owner",
    "recommended_next_action",
]


def run_pipeline(config_path: Path, run_mode_override: str | None = None) -> dict[str, Path]:
    load_dotenv(project_path(".env"))
    config = load_yaml(config_path)
    taxonomy = load_yaml("config/taxonomy.yaml")
    runtime = config.get("runtime", {})
    run_mode = (run_mode_override or os.getenv("RUN_MODE") or runtime.get("run_mode", "offline")).lower()
    if run_mode not in {"offline", "gemini", "both"}:
        raise ValueError("run_mode must be one of: offline, gemini, both")
    raw_dir = project_path(config.get("paths", {}).get("raw_data_dir", "dataset"))
    processed_dir = project_path(config.get("paths", {}).get("processed_dir", "data/processed"))
    outputs_dir = project_path(config.get("paths", {}).get("outputs_dir", "outputs"))
    charts_dir = outputs_dir / "charts"
    tables_dir = outputs_dir / "tables"
    reports_dir = outputs_dir / "reports"
    ensure_dirs(processed_dir, charts_dir, tables_dir, reports_dir)

    print(f"[mode] Selected run mode: {run_mode}", flush=True)
    print("[offline 1/8] Ingesting transcript folders", flush=True)
    base_calls_df, utterances_df = ingest_dataset(raw_dir)
    calls_df = base_calls_df.copy()
    print("[offline 2/8] Classifying call types", flush=True)
    calls_df = enrich_call_types(calls_df)
    print("[offline 3/8] Scoring sentiment and trajectories", flush=True)
    calls_df, utterances_df = enrich_sentiment(calls_df, utterances_df)
    print("[offline 4/8] Discovering and assigning topics", flush=True)
    calls_df, topic_summary_initial = assign_topics(calls_df, taxonomy, config)
    print("[offline 5/8] Extracting action items, feature requests, and escalations", flush=True)
    calls_df, action_items, feature_mentions, escalations = extract_all_insights(calls_df, utterances_df)
    print("[offline 6/8] Scoring risk and recommendations", flush=True)
    calls_df = enrich_risk(calls_df, config)

    print("[offline 7/8] Building summary tables and QA outputs", flush=True)
    topic_summary = build_topic_summary(calls_df)
    sentiment_summary = build_sentiment_summary(calls_df)
    top_feature_requests = aggregate_feature_requests(feature_mentions)
    escalation_themes = aggregate_escalations(escalations)
    high_risk_calls = calls_df[calls_df["risk_level"] == "high"].copy()
    if high_risk_calls.empty:
        high_risk_calls = calls_df.sort_values("risk_score", ascending=False).head(10).copy()
    high_risk_calls = high_risk_calls[
        [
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
    ].rename(columns={"sentiment_evidence": "evidence"})

    qa_review_sample = build_qa_sample(calls_df)
    evaluation_summary = validate_outputs(calls_df, utterances_df)
    data_quality_summary = build_data_quality_summary(calls_df, utterances_df, raw_dir)

    _save_dataframe(calls_df, processed_dir / "calls")
    _save_dataframe(utterances_df, processed_dir / "utterances")
    _save_dataframe(calls_df, processed_dir / "enriched_calls")
    action_items.to_csv(processed_dir / "action_items.csv", index=False)
    feature_mentions.to_csv(processed_dir / "feature_requests.csv", index=False)
    calls_df[["call_id", "risk_score", "risk_level", "risk_reasons", "recommended_owner", "recommended_next_action"]].to_csv(processed_dir / "risk_scores.csv", index=False)
    escalations.to_csv(processed_dir / "escalation_insights.csv", index=False)
    qa_review_sample.to_csv(processed_dir / "qa_review_sample.csv", index=False)

    calls_df[[column for column in ENRICHED_COLUMNS if column in calls_df.columns]].to_csv(processed_dir / "enriched_calls.csv", index=False)
    topic_summary.to_csv(tables_dir / "topic_summary.csv", index=False)
    sentiment_summary.to_csv(tables_dir / "sentiment_summary.csv", index=False)
    high_risk_calls.to_csv(tables_dir / "high_risk_calls.csv", index=False)
    top_feature_requests.to_csv(tables_dir / "top_feature_requests.csv", index=False)
    escalation_themes.to_csv(tables_dir / "escalation_themes.csv", index=False)
    data_quality_summary.to_csv(tables_dir / "data_quality_summary.csv", index=False)
    evaluation_summary.to_csv(tables_dir / "evaluation_summary.csv", index=False)
    stakeholder_recommendations(calls_df).to_csv(tables_dir / "stakeholder_recommendations.csv", index=False)

    print("[offline 8/8] Saving charts and reports", flush=True)
    save_all_charts(calls_df, charts_dir)
    report_tables = {
        "topic_summary": topic_summary,
        "sentiment_summary": sentiment_summary,
        "high_risk_calls": high_risk_calls,
        "top_feature_requests": top_feature_requests,
        "escalation_themes": escalation_themes,
    }
    build_executive_summary(calls_df, report_tables, reports_dir / "transcript_intelligence_executive_summary.md")
    build_slide_deck_outline(calls_df, report_tables, reports_dir / "slide_deck_outline.md")
    build_demo_script(reports_dir / "demo_script.md")
    build_methodology_notes(reports_dir / "methodology_notes.md")
    build_limitations_and_roadmap(reports_dir / "limitations_and_roadmap.md")

    if run_mode in {"gemini", "both"}:
        print("[gemini] Starting Gemini workflow", flush=True)
        gemini_outputs = run_gemini_workflow(base_calls_df, taxonomy, _gemini_config(config))
        _save_gemini_outputs(gemini_outputs, processed_dir, tables_dir)
        if run_mode == "both":
            print("[compare] Building offline vs Gemini comparison", flush=True)
            comparison = build_workflow_comparison(calls_df, gemini_outputs["calls"])
            comparison.to_csv(tables_dir / "workflow_comparison.csv", index=False)
            build_workflow_comparison_report(comparison, reports_dir / "workflow_comparison.md")
    else:
        print("[gemini] Skipped because run mode is offline", flush=True)

    return {
        "processed_dir": processed_dir,
        "charts_dir": charts_dir,
        "tables_dir": tables_dir,
        "reports_dir": reports_dir,
    }


def _save_dataframe(df: pd.DataFrame, base_path: Path) -> None:
    df.to_csv(base_path.with_suffix(".csv"), index=False)
    try:
        df.to_parquet(base_path.with_suffix(".parquet"), index=False)
    except Exception:
        pass


def build_data_quality_summary(calls_df: pd.DataFrame, utterances_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    warning_count = int(calls_df["parse_warnings"].fillna("").astype(str).ne("").sum()) if "parse_warnings" in calls_df else 0
    return pd.DataFrame(
        [
            {"metric": "raw_folders_found", "value": len([p for p in raw_dir.iterdir() if p.is_dir()]), "notes": ""},
            {"metric": "parsed_calls", "value": len(calls_df), "notes": ""},
            {"metric": "calls_with_summary", "value": int(calls_df["has_summary"].sum()), "notes": ""},
            {"metric": "calls_with_transcript", "value": int(calls_df["has_transcript"].sum()), "notes": ""},
            {"metric": "utterances_parsed", "value": len(utterances_df), "notes": ""},
            {"metric": "avg_word_count", "value": round(float(calls_df["word_count"].mean()), 1), "notes": ""},
            {"metric": "median_word_count", "value": round(float(calls_df["word_count"].median()), 1), "notes": ""},
            {"metric": "calls_with_parse_warnings", "value": warning_count, "notes": "Warnings are preserved in call records."},
        ]
    )


def stakeholder_recommendations(calls_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for owner, group in calls_df.groupby("recommended_owner"):
        rows.append(
            {
                "stakeholder": owner,
                "recommendation": group["recommended_next_action"].iloc[0],
                "evidence": f"{len(group)} calls routed here; top topics: {', '.join(group['primary_topic_label'].value_counts().head(3).index.astype(str))}",
            }
        )
    return pd.DataFrame(rows)


def _gemini_config(config: dict) -> dict:
    updated = {**config}
    runtime = {**config.get("runtime", {})}
    runtime["use_llm"] = True
    runtime["llm_provider"] = "gemini"
    updated["runtime"] = runtime
    return updated


def _save_gemini_outputs(outputs: dict[str, pd.DataFrame], processed_dir: Path, tables_dir: Path) -> None:
    calls = outputs["calls"]
    _save_dataframe(calls, processed_dir / "enriched_calls_gemini")
    outputs["action_items"].to_csv(processed_dir / "action_items_gemini.csv", index=False)
    outputs["feature_requests"].to_csv(processed_dir / "feature_requests_gemini.csv", index=False)
    outputs["escalations"].to_csv(processed_dir / "escalation_insights_gemini.csv", index=False)
    calls[["call_id", "risk_score", "risk_level", "risk_reasons", "recommended_owner", "recommended_next_action"]].to_csv(processed_dir / "risk_scores_gemini.csv", index=False)
    outputs["topic_summary"].to_csv(tables_dir / "topic_summary_gemini.csv", index=False)
    outputs["sentiment_summary"].to_csv(tables_dir / "sentiment_summary_gemini.csv", index=False)
    outputs["high_risk_calls"].to_csv(tables_dir / "high_risk_calls_gemini.csv", index=False)
    outputs["top_feature_requests"].to_csv(tables_dir / "top_feature_requests_gemini.csv", index=False)
    outputs["escalation_themes"].to_csv(tables_dir / "escalation_themes_gemini.csv", index=False)


def build_workflow_comparison(offline_df: pd.DataFrame, gemini_df: pd.DataFrame) -> pd.DataFrame:
    offline = offline_df.add_prefix("offline_")
    gemini = gemini_df.add_prefix("gemini_")
    merged = offline.merge(gemini, left_on="offline_call_id", right_on="gemini_call_id", how="inner")
    hints = merged["offline_meeting_title"].map(strong_call_type_hint)
    hint_labels = hints.map(lambda item: item[0])
    hint_reasons = hints.map(lambda item: item[1])
    rows = pd.DataFrame(
        {
            "call_id": merged["offline_call_id"],
            "meeting_title": merged["offline_meeting_title"],
            "metadata_call_type_hint": hint_labels,
            "metadata_call_type_hint_reason": hint_reasons,
            "call_type_offline": merged["offline_call_type"],
            "call_type_gemini": merged["gemini_call_type"],
            "call_type_match": merged["offline_call_type"] == merged["gemini_call_type"],
            "offline_matches_metadata_hint": merged["offline_call_type"] == hint_labels,
            "gemini_matches_metadata_hint": merged["gemini_call_type"] == hint_labels,
            "topic_offline": merged["offline_primary_topic_label"],
            "topic_gemini": merged["gemini_primary_topic_label"],
            "topic_match": merged["offline_primary_topic_label"] == merged["gemini_primary_topic_label"],
            "sentiment_offline": merged["offline_overall_sentiment_label"],
            "sentiment_gemini": merged["gemini_overall_sentiment_label"],
            "sentiment_score_delta": (merged["gemini_overall_sentiment_score"] - merged["offline_overall_sentiment_score"]).round(3),
            "risk_level_offline": merged["offline_risk_level"],
            "risk_level_gemini": merged["gemini_risk_level"],
            "risk_score_delta": (merged["gemini_risk_score"] - merged["offline_risk_score"]).round(3),
            "gemini_needs_review": merged.get("gemini_needs_review", False),
            "offline_evidence": merged.get("offline_topic_evidence", ""),
            "gemini_evidence": merged.get("gemini_topic_evidence", ""),
            "gemini_reasoning_summary": merged.get("gemini_reasoning_summary", ""),
        }
    )
    return rows


def build_workflow_comparison_report(comparison: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = max(1, len(comparison))
    call_type_match = round(float(comparison["call_type_match"].mean()) * 100, 1) if len(comparison) else 0.0
    topic_match = round(float(comparison["topic_match"].mean()) * 100, 1) if len(comparison) else 0.0
    hinted = comparison[comparison["metadata_call_type_hint"].notna()] if "metadata_call_type_hint" in comparison else pd.DataFrame()
    offline_hint_match = round(float(hinted["offline_matches_metadata_hint"].mean()) * 100, 1) if len(hinted) else 0.0
    gemini_hint_match = round(float(hinted["gemini_matches_metadata_hint"].mean()) * 100, 1) if len(hinted) else 0.0
    avg_sentiment_delta = round(float(comparison["sentiment_score_delta"].abs().mean()), 3) if len(comparison) else 0.0
    avg_risk_delta = round(float(comparison["risk_score_delta"].abs().mean()), 3) if len(comparison) else 0.0
    review_count = int(comparison["gemini_needs_review"].sum()) if "gemini_needs_review" in comparison else 0
    biggest_deltas = comparison.reindex(comparison["risk_score_delta"].abs().sort_values(ascending=False).index).head(10)
    content = [
        "# Offline vs Gemini Workflow Comparison",
        "",
        f"- Calls compared: {total}",
        f"- Call type agreement: {call_type_match}%",
        f"- Calls with high-precision metadata call-type hint: {len(hinted)}",
        f"- Offline match vs metadata hint: {offline_hint_match}%",
        f"- Gemini match vs metadata hint: {gemini_hint_match}%",
        f"- Topic label agreement: {topic_match}%",
        f"- Average absolute sentiment score delta: {avg_sentiment_delta}",
        f"- Average absolute risk score delta: {avg_risk_delta}",
        f"- Gemini needs-review count: {review_count}",
        "",
        "## Largest Risk Score Differences",
        "",
        _simple_markdown_table(biggest_deltas[["call_id", "meeting_title", "topic_offline", "topic_gemini", "risk_level_offline", "risk_level_gemini", "risk_score_delta"]]),
    ]
    output_path.write_text("\n".join(content), encoding="utf-8")


def _simple_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No comparison rows._"
    headers = list(df.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(value).replace("|", "/")[:120] for value in row.tolist()) + " |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Transcript Intelligence pipeline.")
    parser.add_argument("--config", type=Path, default=Path("config/pipeline_config.yaml"))
    parser.add_argument("--run-mode", choices=["offline", "gemini", "both"], default=None)
    args = parser.parse_args()
    artifacts = run_pipeline(args.config, args.run_mode)
    print("Transcript Intelligence pipeline complete.")
    for name, path in artifacts.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
