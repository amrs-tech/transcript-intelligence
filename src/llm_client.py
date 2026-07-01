from __future__ import annotations

import json
import os
import re
from typing import Any, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from .cache import JsonCache
from .utils import ROOT

ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMClient:
    """Structured JSON client for the optional Gemini workflow."""

    def __init__(self, config: dict[str, Any]) -> None:
        load_dotenv(ROOT / ".env")
        runtime = config.get("runtime", {})
        self.provider = str(runtime.get("llm_provider") or os.getenv("LLM_PROVIDER", "none")).lower()
        self.model = os.getenv("LLM_MODEL", str(runtime.get("llm_model", "gemini-3.1-flash-lite-preview")))
        self.temperature = float(os.getenv("LLM_TEMPERATURE", runtime.get("llm_temperature", 0.1)))
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", runtime.get("llm_max_retries", 2)))
        self.use_llm = bool(runtime.get("use_llm", False)) or _env_bool("USE_LLM", False)
        self.cache_enabled = bool(runtime.get("cache_llm_responses", True))
        self.cache = JsonCache("llm")
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    def is_enabled(self) -> bool:
        return self.use_llm and self.provider == "gemini" and bool(self.api_key)

    def require_enabled(self) -> None:
        if self.provider != "gemini":
            raise RuntimeError("Gemini workflow requires LLM_PROVIDER=gemini or runtime.llm_provider: gemini.")
        if not self.use_llm:
            raise RuntimeError("Gemini workflow requires USE_LLM=true or runtime.use_llm: true.")
        if not self.api_key:
            raise RuntimeError("Gemini workflow requires GEMINI_API_KEY or GOOGLE_API_KEY in .env.")

    def complete_json(self, prompt_name: str, payload: dict[str, Any], schema: type[ModelT]) -> ModelT | None:
        if not self.is_enabled():
            return None
        prompt_path = ROOT / "prompts" / prompt_name
        prompt = prompt_path.read_text(encoding="utf-8")
        cache_payload = {
            "provider": self.provider,
            "model": self.model,
            "prompt_name": prompt_name,
            "prompt": prompt,
            "payload": payload,
            "schema": schema.__name__,
        }
        cache_key = self.cache.key_for(cache_payload)
        if self.cache_enabled:
            cached = self.cache.get(cache_key)
            if cached is not None:
                try:
                    return schema.model_validate(cached)
                except ValidationError:
                    pass

        last_text = ""
        for attempt in range(self.max_retries + 1):
            try:
                response_text = self._gemini_generate(prompt, payload, repair_text=last_text if attempt else "")
                last_text = response_text
                parsed = _parse_json_object(response_text)
                result = schema.model_validate(parsed)
                if self.cache_enabled:
                    self.cache.set(cache_key, result.model_dump())
                return result
            except Exception:
                continue
        return None

    def _gemini_generate(self, system_prompt: str, payload: dict[str, Any], repair_text: str = "") -> str:
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("Install google-genai to use Gemini: pip install google-genai") from exc

        client = genai.Client(api_key=self.api_key)
        user_payload = json.dumps(payload, ensure_ascii=False)
        if repair_text:
            user_payload = (
                "The previous response was not valid JSON for the requested schema. "
                "Return corrected strict JSON only.\n\nPrevious response:\n"
                f"{repair_text}\n\nInput payload:\n{user_payload}"
            )
        response = client.models.generate_content(
            model=self.model,
            contents=user_payload,
            config={
                "system_instruction": system_prompt,
                "temperature": self.temperature,
                "response_mime_type": "application/json",
            },
        )
        return getattr(response, "text", "") or str(response)


def _parse_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
