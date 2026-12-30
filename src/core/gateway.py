"""Single provider boundary for policy-checked LLM calls and resilient JSON parsing."""

import json
import re
from datetime import datetime, timezone

from openai import BadRequestError

from src.core.settings import LLM_USAGE_LOG_FILE

_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_PATTERN = re.compile(r",\s*([}\]])")


def _remove_trailing_commas(text: str) -> str:
    return _TRAILING_COMMA_PATTERN.sub(r"\1", text)


def parse_json_object(raw: str) -> dict:
    """Parse a JSON object from model output, tolerating fences or surrounding text."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty JSON response")

    try:
        parsed = json.loads(text, strict=False)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        return parsed[0]

    candidates = [match.group(1) for match in _JSON_FENCE_PATTERN.finditer(text)]
    candidates.append(text)

    decoder = json.JSONDecoder(strict=False)
    first_empty: dict | None = None
    for candidate in candidates:
        for variant in (candidate, _remove_trailing_commas(candidate)):
            pos = 0
            while True:
                idx = variant.find("{", pos)
                if idx == -1:
                    break
                try:
                    value, end_idx = decoder.raw_decode(variant, idx)
                except json.JSONDecodeError:
                    pos = idx + 1
                    continue
                if isinstance(value, dict):
                    if value:
                        return value
                    if first_empty is None:
                        first_empty = value
                pos = end_idx

    if first_empty is not None:
        return first_empty
    raise ValueError("Model did not return a valid JSON object")


def _record_usage(response, model: str, purpose: str) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = (
        getattr(details, "reasoning_tokens", None) if details is not None else None
    )
    choices = getattr(response, "choices", None) or []
    finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "purpose": purpose,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "finish_reason": finish_reason,
    }
    try:
        LLM_USAGE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LLM_USAGE_LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


class AIGateway:
    def __init__(
        self,
        client,
        model: str,
        default_reasoning_effort: str | None = None,
        purpose: str = "chat",
    ):
        self.client = client
        self.model = model
        self.default_reasoning_effort = default_reasoning_effort
        self.purpose = purpose
        self._supports_reasoning_effort = True

    def complete(
        self,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
    ):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        effort = (
            reasoning_effort
            if reasoning_effort is not None
            else self.default_reasoning_effort
        )
        if effort and self._supports_reasoning_effort:
            kwargs["reasoning_effort"] = effort
        try:
            response = self.client.chat.completions.create(**kwargs)
        except BadRequestError:
            if "reasoning_effort" not in kwargs:
                raise
            self._supports_reasoning_effort = False
            kwargs.pop("reasoning_effort", None)
            response = self.client.chat.completions.create(**kwargs)
        _record_usage(response, self.model, self.purpose)
        return response
