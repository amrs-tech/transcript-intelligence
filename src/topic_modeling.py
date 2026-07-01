from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .utils import normalize_ws


def prepare_topic_text(calls_df: pd.DataFrame) -> pd.Series:
    return calls_df["analysis_text"].fillna("").astype(str).map(normalize_ws)


def generate_text_vectors(texts: list[str], config: dict[str, Any]) -> np.ndarray:
    """Create free, local TF-IDF vectors. No OpenAI/API key is used."""
    vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=1, stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return matrix.toarray()


def choose_cluster_count(vectors: np.ndarray, min_k: int, max_k: int) -> int:
    n = len(vectors)
    if n < 4:
        return max(1, min(n, 2))
    max_k = min(max_k, n - 1)
    min_k = min(min_k, max_k)
    best_k = min_k
    best_score = -1.0
    for k in range(min_k, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(vectors)
        if len(set(labels)) <= 1:
            continue
        score = silhouette_score(vectors, labels)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def cluster_text_vectors(vectors: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return np.zeros(len(vectors), dtype=int)
    return KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(vectors)


def _theme_score(text: str, theme: dict[str, Any]) -> tuple[int, list[str]]:
    hits = [kw for kw in theme.get("keywords", []) if kw.lower() in text]
    return len(hits), hits[:4]


def assign_topics(calls_df: pd.DataFrame, taxonomy: dict[str, Any], config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if calls_df.empty:
        return calls_df, pd.DataFrame()
    calls = calls_df.copy()
    texts = prepare_topic_text(calls).tolist()
    vectors = generate_text_vectors(texts, config)
    clustering_cfg = config.get("clustering", {})
    k = choose_cluster_count(
        vectors,
        int(clustering_cfg.get("min_clusters", 4)),
        int(clustering_cfg.get("max_clusters", 9)),
    )
    calls["topic_cluster_id"] = cluster_text_vectors(vectors, k)
    vectorizer = TfidfVectorizer(max_features=800, ngram_range=(1, 2), stop_words="english")
    tfidf = vectorizer.fit_transform(texts)
    terms = np.array(vectorizer.get_feature_names_out())
    cluster_keywords: dict[int, str] = {}
    for cluster_id in sorted(calls["topic_cluster_id"].unique()):
        idx = calls.index[calls["topic_cluster_id"] == cluster_id].tolist()
        centroid = np.asarray(tfidf[idx].mean(axis=0)).ravel()
        top_terms = terms[centroid.argsort()[-8:][::-1]]
        cluster_keywords[int(cluster_id)] = ", ".join(top_terms)

    themes = taxonomy.get("themes", [])
    rows = []
    for idx, row in calls.iterrows():
        text = texts[idx].lower()
        scored = []
        for theme in themes:
            score, hits = _theme_score(text, theme)
            scored.append((score, theme, hits))
        scored.sort(key=lambda item: item[0], reverse=True)
        top_score, top_theme, hits = scored[0] if scored else (0, {}, [])
        secondary = [item[1].get("label", "") for item in scored[1:4] if item[0] > 0]
        confidence = 0.35 if top_score == 0 else min(0.95, 0.45 + top_score * 0.1)
        primary_id = top_theme.get("id", "needs_review") if top_score else "needs_review"
        primary_label = top_theme.get("label", "Needs review") if top_score else "Needs review"
        owner = ", ".join(top_theme.get("stakeholder_owner", ["Analyst"])) if top_score else "Analyst"
        rows.append(
            {
                "primary_topic": primary_id,
                "primary_topic_label": primary_label,
                "secondary_topics": " | ".join(secondary),
                "topic_confidence": round(confidence, 2),
                "topic_evidence": " | ".join(hits) if hits else cluster_keywords.get(int(row["topic_cluster_id"]), ""),
                "topic_method": "taxonomy_keyword_with_tfidf_discovery",
                "stakeholder_owner": owner,
                "recommended_topic_action": top_theme.get("recommended_action", "Review manually.") if top_score else "Review manually.",
                "cluster_keywords": cluster_keywords.get(int(row["topic_cluster_id"]), ""),
            }
        )
    enriched = pd.concat([calls.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    summary = build_topic_summary(enriched)
    return enriched, summary


def build_topic_summary(calls_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = max(1, len(calls_df))
    for label, group in calls_df.groupby("primary_topic_label", dropna=False):
        evidence = [item for item in group.get("topic_evidence", pd.Series(dtype=str)).dropna().astype(str).tolist() if item]
        rows.append(
            {
                "topic_label": label,
                "call_count": len(group),
                "percent_of_calls": round(len(group) / total * 100, 1),
                "avg_sentiment_score": round(float(group.get("overall_sentiment_score", pd.Series([0])).mean()), 3),
                "risk_call_count": int((group.get("risk_level", pd.Series(dtype=str)) == "high").sum()),
                "representative_call_ids": " | ".join(group["call_id"].head(5).astype(str).tolist()),
                "evidence_examples": " | ".join(evidence[:5]),
                "stakeholder_owner": " | ".join(sorted(set(" | ".join(group.get("stakeholder_owner", pd.Series(["Analyst"]))).replace(",", " |").split(" | ")))),
                "recommended_action": group.get("recommended_topic_action", pd.Series(["Review manually."])).iloc[0],
            }
        )
    return pd.DataFrame(rows).sort_values(["call_count", "topic_label"], ascending=[False, True])
