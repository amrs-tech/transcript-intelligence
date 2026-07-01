from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .schemas import CallRecord, Utterance
from .utils import first_present, normalize_ws


TRANSCRIPT_LIST_KEYS = ["data", "segments", "utterances", "transcript", "items", "results", "monologues", "words"]
TEXT_KEYS = ["text", "content", "sentence", "utterance", "value"]
SPEAKER_ID_KEYS = ["speaker_id", "speakerId", "speaker", "participant", "participantId", "user_id", "userId"]
SPEAKER_NAME_KEYS = ["speaker_name", "speakerName", "speaker", "name", "participantName"]
START_KEYS = ["start", "start_time", "startTime", "time", "ts", "timestamp", "offset"]
END_KEYS = ["end", "end_time", "endTime", "endTimeTs"]


def find_meeting_folders(raw_data_dir: Path) -> list[Path]:
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_data_dir}")
    return sorted(path for path in raw_data_dir.iterdir() if path.is_dir())


def load_json_safely(path: Path) -> tuple[Any, list[str]]:
    if not path.exists():
        return None, [f"Missing {path.name}"]
    try:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return None, [f"Empty {path.name}"]
        return json.loads(text), []
    except json.JSONDecodeError as exc:
        return None, [f"Invalid JSON in {path.name}: {exc.msg} at line {exc.lineno}"]
    except OSError as exc:
        return None, [f"Could not read {path.name}: {exc}"]


def parse_meeting_info(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    duration = first_present(data, ["duration_seconds", "durationSeconds", "duration"], None)
    duration_seconds = None
    if duration not in (None, ""):
        try:
            duration_seconds = float(duration) * (60 if float(duration) < 500 else 1)
        except (TypeError, ValueError):
            duration_seconds = None
    emails = data.get("allEmails") if isinstance(data.get("allEmails"), list) else data.get("invitees", [])
    return {
        "call_id": str(first_present(data, ["meetingId", "meeting_id", "id"], "")),
        "meeting_title": first_present(data, ["title", "meetingTitle", "name"], ""),
        "meeting_start_time": first_present(data, ["startTime", "start_time", "started_at"], ""),
        "meeting_end_time": first_present(data, ["endTime", "end_time", "ended_at"], ""),
        "duration_seconds": duration_seconds,
        "participant_count": len(emails) if isinstance(emails, list) else 0,
        "emails": emails if isinstance(emails, list) else [],
        "organizer_email": first_present(data, ["organizerEmail", "organizer", "host"], ""),
    }


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return normalize_ws(value)
    if isinstance(value, list):
        return " | ".join(_flatten_text(item) for item in value if _flatten_text(item))
    if isinstance(value, dict):
        for key in ["summary", "text", "content"]:
            if key in value:
                return _flatten_text(value[key])
        return " | ".join(f"{key}: {_flatten_text(val)}" for key, val in value.items() if val not in (None, "", []))
    return normalize_ws(value)


def parse_summary(summary_json: Any) -> str:
    return _flatten_text(summary_json)


def parse_events(events_json: Any) -> dict[str, Any]:
    events = events_json if isinstance(events_json, list) else events_json.get("events", []) if isinstance(events_json, dict) else []
    return {"event_count": len(events), "events": events}


def parse_speakers(speakers_json: Any, speaker_meta_json: Any) -> dict[str, dict[str, Any]]:
    speaker_map: dict[str, dict[str, Any]] = {}
    speakers = speakers_json if isinstance(speakers_json, list) else speakers_json.get("speakers", []) if isinstance(speakers_json, dict) else []
    for idx, row in enumerate(speakers):
        if not isinstance(row, dict):
            continue
        speaker_id = str(first_present(row, SPEAKER_ID_KEYS, idx))
        speaker_map.setdefault(speaker_id, {})
        speaker_map[speaker_id].update(
            {
                "speaker_id": speaker_id,
                "speaker_name": first_present(row, SPEAKER_NAME_KEYS, row.get("speakerName", "")),
                "speaker_role": first_present(row, ["role", "speaker_role", "type"], ""),
            }
        )
    if isinstance(speaker_meta_json, dict):
        for key, value in speaker_meta_json.items():
            speaker_id = str(key)
            speaker_map.setdefault(speaker_id, {"speaker_id": speaker_id})
            if isinstance(value, dict):
                speaker_map[speaker_id].update(
                    {
                        "speaker_name": first_present(value, ["name", "displayName"], speaker_map[speaker_id].get("speaker_name", "")),
                        "speaker_role": first_present(value, ["role", "title", "type"], speaker_map[speaker_id].get("speaker_role", "")),
                    }
                )
            elif value:
                speaker_map[speaker_id]["speaker_name"] = str(value)
    return speaker_map


def _find_list_container(data: Any) -> list[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []
    for key in TRANSCRIPT_LIST_KEYS:
        value = data.get(key)
        if isinstance(value, list):
            if key == "monologues":
                flattened: list[Any] = []
                for item in value:
                    if isinstance(item, dict) and isinstance(item.get("elements"), list):
                        flattened.extend(item["elements"])
                    else:
                        flattened.append(item)
                return flattened
            return value
    for value in data.values():
        found = _find_list_container(value)
        if found:
            return found
    return []


def parse_transcript(transcript_json: Any, speaker_map: dict[str, dict[str, Any]], call_id: str) -> list[Utterance]:
    utterances: list[Utterance] = []
    for idx, row in enumerate(_find_list_container(transcript_json)):
        if not isinstance(row, dict):
            continue
        text = first_present(row, TEXT_KEYS, "")
        if isinstance(text, list):
            text = " ".join(_flatten_text(item) for item in text)
        text = normalize_ws(text)
        if not text:
            continue
        speaker_id_raw = first_present(row, SPEAKER_ID_KEYS, "")
        speaker_id = str(speaker_id_raw) if speaker_id_raw not in (None, "") else None
        speaker_name = first_present(row, SPEAKER_NAME_KEYS, "")
        speaker_info = speaker_map.get(str(speaker_id), {}) if speaker_id is not None else {}
        if not speaker_name:
            speaker_name = speaker_info.get("speaker_name", "")
        speaker_role = speaker_info.get("speaker_role", "")
        role_text = f"{speaker_name} {speaker_role}".lower()
        is_customer = bool(speaker_name and not any(domain in role_text for domain in ["aegis", "internal"]))
        utterances.append(
            Utterance(
                call_id=call_id,
                utterance_id=f"{call_id}-{idx:04d}",
                speaker_id=speaker_id,
                speaker_name=speaker_name or None,
                speaker_role=speaker_role or None,
                speaker_is_customer_like=is_customer,
                start_time=first_present(row, START_KEYS, None),
                end_time=first_present(row, END_KEYS, None),
                timestamp_text=str(first_present(row, START_KEYS, "")),
                text=text,
                word_count=len(text.split()),
            )
        )
    return utterances


def build_call_record(folder: Path) -> tuple[CallRecord, list[Utterance]]:
    warnings: list[str] = []
    files = {path.name: path for path in folder.iterdir() if path.is_file()}
    loaded: dict[str, Any] = {}
    for name in ["meeting-info.json", "speaker-meta.json", "speakers.json", "summary.json", "events.json", "transcript.json"]:
        loaded[name], file_warnings = load_json_safely(folder / name)
        warnings.extend(file_warnings)

    meeting = parse_meeting_info(loaded.get("meeting-info.json"))
    summary = parse_summary(loaded.get("summary.json"))
    speaker_map = parse_speakers(loaded.get("speakers.json"), loaded.get("speaker-meta.json"))
    events = parse_events(loaded.get("events.json"))
    call_id = meeting.get("call_id") or folder.name
    utterances = parse_transcript(loaded.get("transcript.json"), speaker_map, call_id)
    if not utterances:
        warnings.append("No transcript utterances found")

    speaker_names = sorted({utt.speaker_name for utt in utterances if utt.speaker_name})
    speaker_roles = sorted({utt.speaker_role for utt in utterances if utt.speaker_role})
    transcript_text = "\n".join(f"{utt.speaker_name or 'Unknown'}: {utt.text}" for utt in utterances)
    title = meeting.get("meeting_title") or folder.name
    analysis_text = f"Title: {title}\nSummary: {summary}\nTranscript:\n{transcript_text}"
    meeting_date = str(meeting.get("meeting_start_time", ""))[:10] or None
    call = CallRecord(
        call_id=call_id,
        source_folder=folder.name,
        meeting_title=title,
        meeting_date=meeting_date,
        meeting_start_time=meeting.get("meeting_start_time") or None,
        meeting_end_time=meeting.get("meeting_end_time") or None,
        duration_seconds=meeting.get("duration_seconds"),
        participant_count=meeting.get("participant_count", 0),
        speaker_count=len(speaker_names),
        speakers=" | ".join(speaker_names),
        speaker_roles=" | ".join(speaker_roles),
        raw_summary=summary,
        transcript_text=transcript_text,
        analysis_text=analysis_text,
        word_count=sum(utt.word_count for utt in utterances),
        utterance_count=len(utterances),
        has_transcript=bool(utterances),
        has_summary=bool(summary),
        has_speaker_metadata=bool(speaker_map),
        has_events=bool(events["event_count"]),
        raw_file_list=" | ".join(sorted(files)),
        parse_warnings=warnings,
    )
    return call, utterances


def ingest_dataset(raw_data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    calls: list[dict[str, Any]] = []
    utterances: list[dict[str, Any]] = []
    for folder in find_meeting_folders(raw_data_dir):
        call, folder_utterances = build_call_record(folder)
        row = call.model_dump()
        row["parse_warnings"] = " | ".join(call.parse_warnings)
        calls.append(row)
        utterances.extend(utt.model_dump() for utt in folder_utterances)
    calls_df = pd.DataFrame(calls)
    utterances_df = pd.DataFrame(utterances)
    return calls_df, utterances_df
