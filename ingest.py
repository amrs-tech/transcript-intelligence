from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_DATASET_DIR = Path("dataset")
DEFAULT_OUTPUT_CSV = Path("output") / "collated_transcript.csv"


CSV_COLUMNS = [
    "source_folder",
    "meeting_id",
    "title",
    "organizer_email",
    "host",
    "start_time",
    "end_time",
    "duration_minutes",
    "participant_count",
    "all_emails",
    "invitees",
    "utterance_index",
    "speaker_id",
    "speaker_name",
    "speaker_meta_name",
    "sentence",
    "sentiment_type",
    "utterance_start_sec",
    "utterance_end_sec",
    "utterance_duration_sec",
    "average_confidence",
    "word_count",
    "char_count",
    "speaker_segment_start_sec",
    "speaker_segment_end_sec",
    "join_time_sec",
    "leave_time_sec",
    "attendance_duration_sec",
    "summary",
    "action_items",
    "topics",
    "overall_sentiment",
    "sentiment_score",
    "key_moments",
    "ingestion_warnings",
]


@dataclass
class IngestionResult:
    output_csv: Path
    meeting_count: int = 0
    row_count: int = 0
    warnings: list[str] = field(default_factory=list)


def _load_json(path: Path, warnings: list[str], default: Any) -> Any:
    if not path.exists():
        warnings.append(f"Missing {path.name}")
        return default

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        warnings.append(f"Could not parse {path.name}: {exc.msg} at line {exc.lineno}")
    except OSError as exc:
        warnings.append(f"Could not read {path.name}: {exc}")
    return default


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _join_list(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    return " | ".join(str(item) for item in value if item is not None)


def _format_key_moments(value: Any) -> str:
    moments = []
    for item in _as_list(value):
        if not isinstance(item, dict):
            continue
        time = item.get("time", "")
        speaker = item.get("speaker", "")
        moment_type = item.get("type", "")
        text = item.get("text", "")
        parts = [part for part in [str(time), speaker, moment_type, text] if part not in ("", None)]
        moments.append(" :: ".join(parts))
    return " | ".join(moments)


def _to_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _seconds_delta(start: Any, end: Any) -> str:
    start_float = _to_float(start)
    end_float = _to_float(end)
    if start_float is None or end_float is None:
        return ""
    return f"{max(0.0, end_float - start_float):.2f}"


def _event_map(events: Any) -> dict[str, dict[str, Any]]:
    by_participant: dict[str, dict[str, Any]] = {}
    for event in _as_list(events):
        if not isinstance(event, dict):
            continue
        name = str(event.get("participantName", "")).strip()
        if not name:
            continue
        participant = by_participant.setdefault(
            name,
            {"join_time_sec": "", "leave_time_sec": "", "attendance_duration_sec": "", "event_count": 0},
        )
        participant["event_count"] += 1
        event_type = str(event.get("type", "")).lower()
        time_value = _to_float(event.get("time"))
        if time_value is None:
            continue
        if event_type == "join":
            existing = _to_float(participant["join_time_sec"])
            if existing is None or time_value < existing:
                participant["join_time_sec"] = f"{time_value:.2f}"
        elif event_type == "leave":
            existing = _to_float(participant["leave_time_sec"])
            if existing is None or time_value > existing:
                participant["leave_time_sec"] = f"{time_value:.2f}"

    for participant in by_participant.values():
        participant["attendance_duration_sec"] = _seconds_delta(
            participant["join_time_sec"], participant["leave_time_sec"]
        )
    return by_participant


def _transcript_rows(transcript: Any) -> list[dict[str, Any]]:
    if isinstance(transcript, dict):
        return [row for row in _as_list(transcript.get("data")) if isinstance(row, dict)]
    if isinstance(transcript, list):
        return [row for row in transcript if isinstance(row, dict)]
    return []


def _speaker_segments(speakers: Any) -> list[dict[str, Any]]:
    return [row for row in _as_list(speakers) if isinstance(row, dict)]


def _best_segment(
    segments: list[dict[str, Any]],
    row_index: int,
    speaker_name: str,
    start_time: Any,
) -> dict[str, Any]:
    if 0 <= row_index < len(segments):
        return segments[row_index]

    start_float = _to_float(start_time)
    if start_float is None:
        return {}

    for segment in segments:
        if segment.get("speakerName") != speaker_name:
            continue
        segment_start = _to_float(segment.get("timestamp"))
        if segment_start is not None and abs(segment_start - start_float) < 0.01:
            return segment
    return {}


def _build_rows_for_folder(folder: Path, warnings: list[str]) -> list[dict[str, Any]]:
    folder_warnings: list[str] = []
    meeting = _load_json(folder / "meeting-info.json", folder_warnings, {})
    summary = _load_json(folder / "summary.json", folder_warnings, {})
    speaker_meta = _load_json(folder / "speaker-meta.json", folder_warnings, {})
    speakers = _speaker_segments(_load_json(folder / "speakers.json", folder_warnings, []))
    events = _load_json(folder / "events.json", folder_warnings, [])
    transcript = _transcript_rows(_load_json(folder / "transcript.json", folder_warnings, {"data": []}))

    if not isinstance(meeting, dict):
        folder_warnings.append("meeting-info.json must contain an object")
        meeting = {}
    if not isinstance(summary, dict):
        folder_warnings.append("summary.json must contain an object")
        summary = {}
    if not isinstance(speaker_meta, dict):
        folder_warnings.append("speaker-meta.json must contain an object")
        speaker_meta = {}

    if not transcript:
        folder_warnings.append("No transcript rows found")

    event_by_name = _event_map(events)
    meeting_id = str(meeting.get("meetingId") or summary.get("meetingId") or folder.name)
    meeting_warnings = " | ".join(folder_warnings)
    if folder_warnings:
        warnings.append(f"{folder.name}: {meeting_warnings}")

    rows = []
    for position, transcript_row in enumerate(transcript):
        speaker_id = transcript_row.get("speaker_id", "")
        speaker_name = str(transcript_row.get("speaker_name", "") or "")
        segment = _best_segment(speakers, position, speaker_name, transcript_row.get("time"))
        event = event_by_name.get(speaker_name, {})
        sentence = str(transcript_row.get("sentence", "") or "")

        row = {
            "source_folder": folder.name,
            "meeting_id": meeting_id,
            "title": meeting.get("title", ""),
            "organizer_email": meeting.get("organizerEmail", ""),
            "host": meeting.get("host", ""),
            "start_time": meeting.get("startTime", ""),
            "end_time": meeting.get("endTime", ""),
            "duration_minutes": meeting.get("duration", ""),
            "participant_count": len(meeting.get("allEmails", [])) if isinstance(meeting.get("allEmails"), list) else "",
            "all_emails": _join_list(meeting.get("allEmails")),
            "invitees": _join_list(meeting.get("invitees")),
            "utterance_index": transcript_row.get("index", position),
            "speaker_id": speaker_id,
            "speaker_name": speaker_name,
            "speaker_meta_name": speaker_meta.get(str(speaker_id), ""),
            "sentence": sentence,
            "sentiment_type": transcript_row.get("sentimentType", ""),
            "utterance_start_sec": transcript_row.get("time", ""),
            "utterance_end_sec": transcript_row.get("endTime", ""),
            "utterance_duration_sec": _seconds_delta(transcript_row.get("time"), transcript_row.get("endTime")),
            "average_confidence": transcript_row.get("averageConfidence", ""),
            "word_count": len(sentence.split()),
            "char_count": len(sentence),
            "speaker_segment_start_sec": segment.get("timestamp", ""),
            "speaker_segment_end_sec": segment.get("endTimeTs", ""),
            "join_time_sec": event.get("join_time_sec", ""),
            "leave_time_sec": event.get("leave_time_sec", ""),
            "attendance_duration_sec": event.get("attendance_duration_sec", ""),
            "summary": summary.get("summary", ""),
            "action_items": _join_list(summary.get("actionItems")),
            "topics": _join_list(summary.get("topics")),
            "overall_sentiment": summary.get("overallSentiment", ""),
            "sentiment_score": summary.get("sentimentScore", ""),
            "key_moments": _format_key_moments(summary.get("keyMoments")),
            "ingestion_warnings": meeting_warnings,
        }
        rows.append(row)
    return rows


def ingest_dataset(dataset_dir: Path = DEFAULT_DATASET_DIR, output_csv: Path = DEFAULT_OUTPUT_CSV) -> IngestionResult:
    dataset_dir = dataset_dir.resolve()
    output_csv = output_csv.resolve()
    warnings: list[str] = []

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")

    folders = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    rows: list[dict[str, Any]] = []
    for folder in folders:
        rows.extend(_build_rows_for_folder(folder, warnings))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return IngestionResult(
        output_csv=output_csv,
        meeting_count=len(folders),
        row_count=len(rows),
        warnings=warnings,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Collate transcript JSON folders into one CSV.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR, help="Dataset directory to scan.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="CSV file to write.")
    args = parser.parse_args()

    result = ingest_dataset(args.dataset, args.output)
    print(f"Wrote {result.row_count} rows from {result.meeting_count} folders to {result.output_csv}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
