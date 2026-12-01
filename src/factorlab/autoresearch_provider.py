"""Stateless, text-only model calls for structured research and portfolio decisions."""

import json
import math

from .provider import Provider, create_provider


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def _finite_number(literal: str) -> float:
    number = float(literal)
    if not math.isfinite(number):
        raise ValueError("model returned a non-finite JSON number")
    return number


class JsonProvider:
    """Use a fresh model request for each role. The caller checks its specific schema."""

    def __init__(self, backend: Provider):
        self._backend = backend

    @property
    def metadata(self) -> dict:
        return dict(self._backend.metadata)

    @property
    def last_usage(self) -> dict:
        return dict(self._backend.last_usage)

    def ask(self, prompt: str) -> dict:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("the role prompt must be non-empty text")
        content = self._backend._request(
            "Use only the evidence in this request. Do not use files, external sources, or tools. "
            "Return a single JSON object matching the requested schema. "
            "Use unique keys, finite numbers, and no markdown or surrounding text.\n\n" + prompt
        )
        if not isinstance(content, str):
            raise ValueError("model returned no JSON text")
        result = json.loads(content, object_pairs_hook=_unique_fields,
                            parse_float=_finite_number, parse_constant=_finite_number)
        if not isinstance(result, dict):
            raise ValueError("expected one JSON object")
        return result


def create_json_provider(name: str = "codex", model: str | None = None) -> JsonProvider:
    """Build a real Codex or OpenAI-compatible model backend."""
    if name not in {"codex", "openai"}:
        raise ValueError("autoresearch requires a codex or openai provider")
    return JsonProvider(create_provider(name, model))
