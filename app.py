from __future__ import annotations

import argparse
import csv
import json
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from ingest import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_CSV, ingest_dataset


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not csv_path.exists():
        return [], []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


class TranscriptViewerHandler(BaseHTTPRequestHandler):
    dataset_dir = DEFAULT_DATASET_DIR
    output_csv = DEFAULT_OUTPUT_CSV

    def log_message(self, format: str, *args: object) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {self.address_string()} {format % args}")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._serve_file(WEB_DIR / "viewer.html", "text/html; charset=utf-8")
            return
        if self.path == "/row-construction":
            self._serve_file(WEB_DIR / "row-construction.html", "text/html; charset=utf-8")
            return
        if self.path == "/api/data":
            self._send_data()
            return
        if self.path == "/download/collated_transcript.csv":
            self._serve_file(ROOT / self.output_csv, "text/csv; charset=utf-8")
            return
        self._serve_static()

    def do_POST(self) -> None:
        if self.path == "/api/regenerate":
            self._regenerate()
            return
        self.send_error(404, "Not found")

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_data(self) -> None:
        csv_path = ROOT / self.output_csv
        if not csv_path.exists():
            ingest_dataset(ROOT / self.dataset_dir, csv_path)

        columns, rows = _read_csv_rows(csv_path)
        generated_at = ""
        if csv_path.exists():
            generated_at = datetime.fromtimestamp(csv_path.stat().st_mtime, tz=timezone.utc).isoformat()

        self._send_json(
            {
                "columns": columns,
                "rows": rows,
                "rowCount": len(rows),
                "csvPath": str(csv_path),
                "generatedAt": generated_at,
            }
        )

    def _regenerate(self) -> None:
        try:
            result = ingest_dataset(ROOT / self.dataset_dir, ROOT / self.output_csv)
            self._send_json(
                {
                    "ok": True,
                    "rowCount": result.row_count,
                    "meetingCount": result.meeting_count,
                    "warnings": result.warnings,
                    "csvPath": str(result.output_csv),
                }
            )
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def _serve_static(self) -> None:
        requested = unquote(self.path.split("?", 1)[0]).lstrip("/")
        path = (WEB_DIR / requested).resolve()
        try:
            path.relative_to(WEB_DIR)
        except ValueError:
            self.send_error(403, "Forbidden")
            return
        self._serve_file(path, mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local transcript intelligence viewer.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR, help="Dataset directory.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="CSV path to serve.")
    args = parser.parse_args()

    TranscriptViewerHandler.dataset_dir = args.dataset
    TranscriptViewerHandler.output_csv = args.csv

    result = ingest_dataset(ROOT / args.dataset, ROOT / args.csv)
    print(f"Generated {result.row_count} rows from {result.meeting_count} folders at {ROOT / args.csv}")
    for warning in result.warnings:
        print(f"Warning: {warning}")

    server = ThreadingHTTPServer((args.host, args.port), TranscriptViewerHandler)
    print(f"Viewing app at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping server")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
