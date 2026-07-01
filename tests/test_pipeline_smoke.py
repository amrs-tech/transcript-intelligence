from pathlib import Path

import pandas as pd

from src.cli import run_pipeline


def test_pipeline_smoke_generates_core_outputs():
    artifacts = run_pipeline(Path("config/pipeline_config.yaml"))
    enriched = artifacts["processed_dir"] / "enriched_calls.csv"
    topics = artifacts["tables_dir"] / "topic_summary.csv"
    sentiment = artifacts["tables_dir"] / "sentiment_summary.csv"

    assert enriched.exists()
    assert topics.exists()
    assert sentiment.exists()

    calls = pd.read_csv(enriched)
    assert {"call_id", "call_type", "primary_topic_label", "overall_sentiment_score", "risk_score"} <= set(calls.columns)
    assert len(calls) > 0
