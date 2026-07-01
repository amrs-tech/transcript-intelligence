from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_bar(series: pd.Series, title: str, ylabel: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    series.plot(kind="bar", ax=ax, color="#2f6f73")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_call_type_distribution(calls_df: pd.DataFrame, output_path: Path) -> None:
    _save_bar(calls_df["call_type"].value_counts(), "Call Type Distribution", "Calls", output_path)


def plot_topic_frequency(calls_df: pd.DataFrame, output_path: Path) -> None:
    _save_bar(calls_df["primary_topic_label"].value_counts(), "Topic Frequency", "Calls", output_path)


def plot_sentiment_by_call_type(calls_df: pd.DataFrame, output_path: Path) -> None:
    series = calls_df.groupby("call_type")["overall_sentiment_score"].mean().sort_values()
    _save_bar(series, "Average Sentiment by Call Type", "Avg sentiment score", output_path)


def plot_sentiment_by_topic(calls_df: pd.DataFrame, output_path: Path) -> None:
    series = calls_df.groupby("primary_topic_label")["overall_sentiment_score"].mean().sort_values()
    _save_bar(series, "Average Sentiment by Topic", "Avg sentiment score", output_path)


def plot_topic_call_type_heatmap(calls_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.crosstab(calls_df["primary_topic_label"], calls_df["call_type"])
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(table.values, cmap="YlGnBu")
    ax.set_xticks(range(len(table.columns)), labels=table.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(table.index)), labels=table.index)
    for row in range(table.shape[0]):
        for col in range(table.shape[1]):
            ax.text(col, row, int(table.iloc[row, col]), ha="center", va="center", color="#111")
    ax.set_title("Topic by Call Type Heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_risk_score_distribution(calls_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(calls_df["risk_score"], bins=10, color="#b55239", edgecolor="white")
    ax.set_title("Risk Score Distribution")
    ax.set_xlabel("Risk score")
    ax.set_ylabel("Calls")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_sentiment_recovery_examples(calls_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    example = calls_df[calls_df["sentiment_recovery_score"] > 0].sort_values("sentiment_recovery_score", ascending=False).head(8)
    if example.empty:
        example = calls_df.sort_values("sentiment_recovery_score", ascending=False).head(8)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = example["call_id"].astype(str)
    ax.plot(labels, example["sentiment_start"], marker="o", label="start")
    ax.plot(labels, example["sentiment_middle"], marker="o", label="middle")
    ax.plot(labels, example["sentiment_end"], marker="o", label="end")
    ax.set_title("Largest Positive Sentiment Shift Examples")
    ax.tick_params(axis="x", labelrotation=35)
    ax.set_ylabel("Sentiment score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_all_charts(calls_df: pd.DataFrame, charts_dir: Path) -> None:
    plot_call_type_distribution(calls_df, charts_dir / "call_type_distribution.png")
    plot_topic_frequency(calls_df, charts_dir / "topic_frequency.png")
    plot_sentiment_by_call_type(calls_df, charts_dir / "sentiment_by_call_type.png")
    plot_sentiment_by_topic(calls_df, charts_dir / "sentiment_by_topic.png")
    plot_topic_call_type_heatmap(calls_df, charts_dir / "topic_call_type_heatmap.png")
    plot_risk_score_distribution(calls_df, charts_dir / "risk_score_distribution.png")
    plot_sentiment_recovery_examples(calls_df, charts_dir / "sentiment_recovery_examples.png")
