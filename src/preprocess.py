from __future__ import annotations

import re

import pandas as pd


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\-\s().]{7,}\d)\b")


def clean_text(text: str) -> str:
    return " ".join(str(text or "").split())


def redact_pii(text: str) -> str:
    text = EMAIL_RE.sub("[email]", str(text or ""))
    text = PHONE_RE.sub("[phone]", text)
    return text


def truncate_for_llm(text: str, max_chars: int) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    third = max_chars // 3
    return text[:third] + "\n[...middle omitted...]\n" + text[len(text) // 2 : len(text) // 2 + third] + "\n[...end...]\n" + text[-third:]


def split_transcript_into_windows(utterances_df: pd.DataFrame, n_windows: int = 3) -> dict[str, str]:
    if utterances_df.empty:
        return {"start": "", "middle": "", "end": ""}
    labels = ["start", "middle", "end"][:n_windows]
    chunks = {}
    ordered = utterances_df.reset_index(drop=True)
    size = max(1, len(ordered) // n_windows)
    for idx, label in enumerate(labels):
        start = idx * size
        stop = len(ordered) if idx == n_windows - 1 else (idx + 1) * size
        chunks[label] = " ".join(ordered.iloc[start:stop]["text"].fillna("").astype(str).tolist())
    return chunks
