from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_executive_summary(calls_df: pd.DataFrame, tables: dict[str, pd.DataFrame], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    call_types = calls_df["call_type"].value_counts().to_dict() if "call_type" in calls_df else {}
    topic_summary = tables.get("topic_summary", pd.DataFrame())
    sentiment_summary = tables.get("sentiment_summary", pd.DataFrame())
    high_risk = tables.get("high_risk_calls", pd.DataFrame())
    feature_requests = tables.get("top_feature_requests", pd.DataFrame())
    escalations = tables.get("escalation_themes", pd.DataFrame())

    findings = _key_findings(calls_df, topic_summary, high_risk)
    content = f"""# Transcript Intelligence Executive Summary

## What I Built

I built a repeatable offline-first pipeline that processes raw transcript JSON bundles into structured call intelligence. It normalizes calls and utterances, classifies call types, identifies business themes, analyzes sentiment, extracts stakeholder-specific insights, and generates charts/tables for leadership review.

## Dataset Processed

- Raw meeting folders: {len(calls_df)}
- Successfully parsed calls: {int(calls_df['has_transcript'].sum()) if 'has_transcript' in calls_df else len(calls_df)}
- Utterances parsed: {int(calls_df['utterance_count'].sum()) if 'utterance_count' in calls_df else 0}
- Average word count: {round(float(calls_df['word_count'].mean()), 1) if len(calls_df) else 0}
- Call types detected: {call_types}

## Key Findings

{findings}

## Topic/Theme Summary

{_markdown_table(topic_summary.head(10))}

## Sentiment Trends

{_sentiment_interpretation(sentiment_summary)}

## Additional Insights

### Account Risk
{len(high_risk)} calls were flagged as high risk. The highest-risk calls combine negative sentiment with escalation, renewal, defect, support-experience, or compliance signals.

### Product Feedback
{len(feature_requests)} product feedback themes were aggregated. Product should use the evidence examples to separate documentation gaps, true product defects, and roadmap requests.

### Action Items and Escalations
The pipeline extracted action items and grouped {len(escalations)} escalation themes so support and engineering leaders can see repeated handoff patterns.

## Recommendations

{_recommendations(calls_df)}

## Evaluation and Quality Controls

The project writes schema validation checks, a QA review sample, evidence snippets, confidence scores, and low-confidence fields that can be manually reviewed. This is a practical prototype QA layer rather than a full production benchmark.

## Limitations

- The dataset is limited, so trend interpretation should be treated as directional.
- The default implementation is offline and rule/TF-IDF based; LLM enhancement is stubbed behind validated JSON interfaces.
- Lexicon sentiment can miss nuance in technical conversations.
- Risk scoring is decision support, not automated account action.

## Future Roadmap

- Add human feedback loops for call type, topic, sentiment, and risk labels.
- Add tenant-aware storage, PII controls, observability, prompt/model versioning, and drift monitoring.
- Optionally replace local TF-IDF discovery with validated open-source embeddings/vector search when infrastructure allows.
- Integrate alerts into CRM/support tooling for high-risk calls and unresolved escalations.
"""
    output_path.write_text(content, encoding="utf-8")


def build_slide_deck_outline(calls_df: pd.DataFrame, tables: dict[str, pd.DataFrame], output_path: Path) -> None:
    content = f"""# Transcript Intelligence Slide Deck Outline

## 1. Product Framing
- Transcript Intelligence converts raw meeting bundles into decision-ready signals for Support, Sales/CS, Product, Engineering, and leadership.
- Dataset processed: {len(calls_df)} calls with {int(calls_df['utterance_count'].sum()) if 'utterance_count' in calls_df else 0} utterances.

## 2. Pipeline Architecture
- Ingestion: defensive JSON parsing into call-level and utterance-level tables.
- Enrichment: call type, topic/theme, sentiment, action items, feature requests, escalations, risk score.
- Outputs: processed data, charts, evidence tables, executive report, demo script.

## 3. Data Quality
- Parsed transcript coverage: {round(float(calls_df['has_transcript'].mean()) * 100, 1) if len(calls_df) else 0}%.
- Parse warnings are preserved rather than hidden.

## 4. Topic/Theme Findings
{_markdown_table(tables.get('topic_summary', pd.DataFrame()).head(6))}

## 5. Sentiment by Call Type and Topic
{_markdown_table(tables.get('sentiment_summary', pd.DataFrame()).head(8))}

## 6. Senior-Level Insight Modules
- Risk scoring for customer/account follow-up.
- Product feedback mining for roadmap and documentation decisions.
- Action item extraction for operational handoff.
- Escalation detection and sentiment recovery for process improvement.

## 7. Recommendations
{_recommendations(calls_df)}

## 8. Evaluation and Limitations
- Schema validation and QA sample are generated.
- Evidence and confidence scores make outputs auditable.
- Limitations: small dataset, offline lexicon sentiment, rule-based risk scoring.

## 9. Future Architecture
Transcript sources -> ingestion and PII redaction -> enrichment pipeline -> analytics database/vector store -> dashboard/alerts -> human feedback and evaluation.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def build_demo_script(output_path: Path) -> None:
    content = """# Demo Script

## Opening
For this assignment, I approached Transcript Intelligence as a product prototype rather than just an NLP exercise. The pipeline starts from raw transcript JSON bundles, normalizes them into call-level and utterance-level datasets, classifies call types, identifies business themes, runs sentiment analysis, and extracts decision-ready insights such as account risk, product feedback, action items, and escalation patterns.

## Walkthrough
1. Show the repo structure, config files, and dataset folder.
2. Run `python -m src.cli --config config/pipeline_config.yaml`.
3. Open `data/processed/enriched_calls.csv` and explain the call-level intelligence fields.
4. Show `outputs/tables/topic_summary.csv` and discuss topic evidence/confidence.
5. Show `outputs/tables/sentiment_summary.csv` and compare sentiment across call types and themes.
6. Show high-risk calls, feature requests, action items, and escalation themes.
7. Open the charts folder and use the executive summary as the leadership narrative.

## Closing
The core value is not just labeling transcripts. It is helping teams decide where to act: which customer conversations need follow-up, which product issues are recurring, which support topics drive negative sentiment, and which engineering escalations suggest systemic problems.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def build_methodology_notes(output_path: Path) -> None:
    content = """# Methodology Notes

The pipeline supports two workflows.

## Offline workflow

Rules provide transparency for call type and taxonomy assignment, TF-IDF clustering discovers recurring language patterns, and evidence snippets/confidence scores make every classification auditable. Topic categorization combines a stable business taxonomy with discovered cluster keywords. Sentiment uses an offline lexicon baseline at call and utterance level, then aggregates by call type and topic. Risk scoring combines sentiment, escalation, churn, defect, support-experience, and compliance signals.

## Gemini workflow

When enabled with `USE_LLM=true`, `LLM_PROVIDER=gemini`, and `GEMINI_API_KEY`, the Gemini branch analyzes each call with `gemini-3.1-flash-lite-preview`. The prompt requires strict JSON, allowed labels, evidence snippets, confidence scores, risk guardrails, and a needs-review flag. Pydantic validation, retry repair, and local caching protect the pipeline from malformed responses.

## Comparison

When run with `--run-mode both`, the project saves offline outputs, Gemini outputs, and comparison artifacts showing call-type agreement, topic agreement, sentiment deltas, risk deltas, evidence, and Gemini review flags.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def build_limitations_and_roadmap(output_path: Path) -> None:
    content = """# Limitations and Roadmap

## Limitations
- Small or synthetic datasets can overstate trend confidence.
- Rule-based taxonomy assignment is auditable but may miss subtle themes.
- Lexicon sentiment does not fully understand technical nuance or sarcasm.
- Risk scoring should trigger review, not automated customer action.

## Roadmap
- Add manual label collection and quality dashboards.
- Add open-source embeddings, vector search, and richer optional LLM extraction under strict schema validation.
- Add PII redaction reviews and tenant-aware audit logging.
- Connect high-risk outputs to CRM/support workflows.
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def _markdown_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No rows generated._"
    compact = df.copy().head(12)
    compact = compact[[column for column in compact.columns[:8]]]
    headers = [str(column) for column in compact.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in compact.iterrows():
        cells = []
        for value in row.tolist():
            text = str(value).replace("\n", " ").replace("|", "/")
            cells.append(text[:140])
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _key_findings(calls_df: pd.DataFrame, topic_summary: pd.DataFrame, high_risk: pd.DataFrame) -> str:
    lines = []
    if not topic_summary.empty:
        top = topic_summary.iloc[0]
        lines.append(f"1. {top['topic_label']} appeared in {top['call_count']} calls ({top['percent_of_calls']}%). This should be owned by {top['stakeholder_owner']}.")
    if "call_type" in calls_df and "overall_sentiment_score" in calls_df:
        sentiment = calls_df.groupby("call_type")["overall_sentiment_score"].mean().sort_values()
        if not sentiment.empty:
            lines.append(f"2. {sentiment.index[0]} calls had the lowest average sentiment ({round(float(sentiment.iloc[0]), 3)}), indicating a practical area for root-cause review.")
    lines.append(f"3. {len(high_risk)} calls were high risk and should be routed with explicit owners and next actions.")
    return "\n".join(lines)


def _sentiment_interpretation(sentiment_summary: pd.DataFrame) -> str:
    if sentiment_summary.empty:
        return "No sentiment summary was generated."
    low = sentiment_summary.sort_values("avg_sentiment_score").head(3)
    return "Lowest sentiment groups:\n\n" + _markdown_table(low)


def _recommendations(calls_df: pd.DataFrame) -> str:
    support = int((calls_df.get("recommended_owner", pd.Series(dtype=str)).astype(str).str.contains("Support", case=False)).sum())
    product = int((calls_df.get("recommended_owner", pd.Series(dtype=str)).astype(str).str.contains("Product", case=False)).sum())
    engineering = int((calls_df.get("recommended_owner", pd.Series(dtype=str)).astype(str).str.contains("Engineering", case=False)).sum())
    sales = int((calls_df.get("recommended_owner", pd.Series(dtype=str)).astype(str).str.contains("Sales|Customer", case=False, regex=True)).sum())
    return f"""| Stakeholder | Recommendation | Evidence |
|---|---|---|
| Support | Review recurring support drivers and tighten follow-up ownership. | {support} calls routed partly or fully to Support. |
| Sales/CS | Prioritize high-risk account follow-up where churn/renewal signals appear. | {sales} calls routed to Sales/CS. |
| Product | Convert product gaps and documentation issues into discovery candidates. | {product} calls routed to Product. |
| Engineering | Triage repeated defects, integration failures, and escalations. | {engineering} calls routed to Engineering. |"""
