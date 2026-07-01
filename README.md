# Transcript Intelligence

Transcript Intelligence is an offline-first B2B SaaS prototype that converts raw meeting transcript JSON folders into decision-ready insights for Support, Sales/Customer Success, Product, Engineering, and leadership.

It implements the required assignment flow:

- Ingest raw transcript folders defensively.
- Normalize call-level and utterance-level tables.
- Classify call type: `support`, `external_account`, `internal`, or `unknown_or_mixed`.
- Categorize transcripts into business topics/themes with evidence and confidence.
- Analyze sentiment across call types and topics.
- Generate additional insight modules: risk scoring, product feedback mining, action item extraction, escalation detection, and sentiment recovery.
- Save charts, tables, executive report, slide outline, demo script, methodology notes, QA sample, and limitations/roadmap.
- Run either the deterministic offline workflow, a Gemini workflow, or both with comparison outputs.

## Quick Start

```powershell
pip install -r requirements.txt
python -m src.cli --config config/pipeline_config.yaml --run-mode offline
```

The default config reads the existing local dataset:

```text
dataset/
```

## Core Outputs

Processed data:

```text
data/processed/calls.csv
data/processed/calls.parquet
data/processed/utterances.csv
data/processed/utterances.parquet
data/processed/enriched_calls.csv
data/processed/action_items.csv
data/processed/feature_requests.csv
data/processed/risk_scores.csv
data/processed/escalation_insights.csv
data/processed/qa_review_sample.csv
```

Tables:

```text
outputs/tables/topic_summary.csv
outputs/tables/sentiment_summary.csv
outputs/tables/high_risk_calls.csv
outputs/tables/top_feature_requests.csv
outputs/tables/escalation_themes.csv
outputs/tables/data_quality_summary.csv
outputs/tables/evaluation_summary.csv
outputs/tables/stakeholder_recommendations.csv
```

Charts:

```text
outputs/charts/call_type_distribution.png
outputs/charts/topic_frequency.png
outputs/charts/sentiment_by_call_type.png
outputs/charts/sentiment_by_topic.png
outputs/charts/topic_call_type_heatmap.png
outputs/charts/risk_score_distribution.png
outputs/charts/sentiment_recovery_examples.png
```

Reports:

```text
outputs/reports/transcript_intelligence_executive_summary.md
outputs/reports/slide_deck_outline.md
outputs/reports/demo_script.md
outputs/reports/methodology_notes.md
outputs/reports/limitations_and_roadmap.md
```

## Method Summary

The implementation now supports two analysis branches.

### Branch 1: Offline Deterministic Workflow

1. Rules and metadata classify call type with confidence and evidence.
2. Local scikit-learn TF-IDF vectors plus KMeans discovery surface recurring language patterns.
3. A stable business taxonomy assigns reviewable primary and secondary themes.
4. Offline lexicon sentiment scores calls, utterances, and start/middle/end trajectories.
5. Risk scoring combines negative sentiment with churn, escalation, defect, support-experience, and compliance signals.
6. Product feedback, action items, and escalations are extracted into separate operational tables.

### Branch 2: Gemini Workflow

The Gemini branch uses `gemini-3.1-flash-lite-preview` through the `google-genai` SDK when enabled. It analyzes each call with a strict JSON prompt, schema validation, evidence requirements, confidence scores, retries, and local response caching.

It does not use OpenAI embeddings or an OpenAI API key.

To run Gemini comparison locally, create `.env`:

```text
RUN_MODE=both
USE_LLM=true
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.1-flash-lite-preview
GEMINI_API_KEY=your_key_here
```

Then run:

```powershell
python -m src.cli --config config/pipeline_config.yaml --run-mode both
```

Gemini outputs are saved with `_gemini` suffixes, and comparison files are written to:

```text
outputs/tables/workflow_comparison.csv
outputs/reports/workflow_comparison.md
```

## Optional Dashboard

After running the pipeline:

```powershell
streamlit run app/streamlit_app.py
```

The existing lightweight static viewer is still available for the original collated transcript CSV:

```powershell
python app.py
```

Open `http://127.0.0.1:8000`.

## Tests

```powershell
python -m pytest
```

## Configuration

Primary config lives in:

```text
config/pipeline_config.yaml
config/taxonomy.yaml
config/stakeholder_rules.yaml
```

Update `paths.raw_data_dir` to point at a different transcript dataset.
