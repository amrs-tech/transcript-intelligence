from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .utils import ROOT


class JsonCache:
    def __init__(self, namespace: str = "llm") -> None:
        self.cache_dir = ROOT / ".cache" / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def key_for(self, payload: Any) -> str:
        body = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: Any) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
