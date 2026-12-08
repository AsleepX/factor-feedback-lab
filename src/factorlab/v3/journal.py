"""Append-only model calls with bounded repair, crash recovery and offline verification."""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import re
import time

from factorlab.autoresearch_provider import _finite_number, _unique_fields
from factorlab.experiment import dump, read
from factorlab.provider import ProviderError
from .provider import DemoJsonProvider, TransientError


def _prompt(role, schema, payload):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return (f"ROLE={role}\nUse only the supplied evidence. Do not access files, tools, or external "
            "sources. Return one JSON object with unique keys and finite values. "
            "Give concise conclusions and evidence in the requested fields.\n"
            f"Response requirements:\n{schema}\nEvidence:\n{data}")


def _check_response(raw, validator):
    try:
        if not isinstance(raw, str):
            raise ValueError("expected JSON text")
        obj = json.loads(raw, object_pairs_hook=_unique_fields, parse_float=_finite_number,
                         parse_constant=_finite_number)
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
    except ValueError as exc:
        return None, str(exc), None
    try:
        if validator(copy.deepcopy(obj)) is False:
            raise ValueError("response failed schema validation")
    except (ValueError, KeyError, TypeError) as exc:
        return obj, None, str(exc)
    return obj, None, None


class RejectedResponses(ValueError):
    """The bounded parse/schema repair budget for one model request was exhausted."""


class Journal:
    """Each call is committed before asking for its correction. Evidence mode has no model."""

    def __init__(self, output, provider=None, evidence=None):
        self.output = Path(output).resolve()
        self.evidence = Path(evidence).resolve() if evidence is not None else None
        if self.evidence and (self.evidence.is_relative_to(self.output)
                              or self.output.is_relative_to(self.evidence)):
            raise ValueError("evidence and output must be separate")
        if self.evidence and provider is not None:
            raise ValueError("offline replay cannot accept a provider")
        if not self.evidence and provider is None:
            raise ValueError("a provider is required for new calls")
        self.provider = provider
        self.directory = self.output / "journal"
        self.source = self.evidence / "journal" if self.evidence else self.directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.consumed = set()

    def ask(self, key, role, payload, schema, validator, *, policy_version="v0", demo=None):
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,150}", key):
            raise ValueError("a journal key must be a portable filename component")
        if not isinstance(payload, dict) or not isinstance(schema, str) or not schema.strip():
            raise ValueError("expected a data object and response requirements")
        # Lock the output journal inode without putting a machine-specific lock in evidence.
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return self._ask(key, role, payload, schema, validator, policy_version, demo)
        finally:
            os.close(fd)

    def _ask(self, key, role, payload, schema, validator, policy_version, demo):
        base = prompt = _prompt(role, schema, payload)
        attempt, bad_responses, fresh_network_errors = 0, 0, 0
        while bad_responses < 3:
            attempt += 1
            name = f"{key}--{attempt:02d}.json"
            path = self.source / name
            expected = {"key": key, "role": role, "policy_version": policy_version,
                        "attempt": attempt, "prompt": prompt}
            if self.provider is not None:
                expected["provider"] = self.provider.metadata
            cached = path.is_file()
            if cached:
                record = read(path)
                if any(record.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"journal input or provider changed for {name}")
            elif self.evidence:
                raise ValueError(f"missing archived call {name}")
            else:
                start = time.monotonic()
                raw, usage, transport, transient = None, {}, None, False
                try:
                    if isinstance(self.provider, DemoJsonProvider):
                        if demo is None:
                            raise ValueError(f"missing demo handler for {role}")
                        raw = json.dumps(demo(copy.deepcopy(payload)), ensure_ascii=False, allow_nan=False)
                    else:
                        raw, usage = self.provider.request(prompt)
                except ProviderError as exc:
                    transport, transient = str(exc), isinstance(exc, TransientError)
                record = {**expected, "raw_response": raw, "usage": usage,
                          "latency_ms": round((time.monotonic() - start) * 1000, 3),
                          "transport_error": transport, "transient": transient}
            if record["transport_error"] is None:
                parsed = _check_response(record["raw_response"], validator)
            else:
                parsed = None, None, None
            verdict = dict(zip(("response", "parse_error", "validation_error"), parsed))
            if cached and any(k not in record or record[k] != v for k, v in verdict.items()):
                raise ValueError(f"archived response or validation changed for {name}")
            record.update(verdict)
            if self.evidence or not cached:
                dump(self.directory / name, record)
            self.consumed.add(name)
            if record["transport_error"] is not None:
                if not record["transient"]:
                    raise ProviderError(record["transport_error"])
                if not cached:
                    fresh_network_errors += 1
                    if fresh_network_errors >= 3:
                        raise TransientError(record["transport_error"])
                    time.sleep(2 ** (fresh_network_errors - 1))
                continue
            error = verdict["parse_error"] or verdict["validation_error"]
            if error is None:
                return verdict["response"]
            bad_responses += 1
            prompt = (base + "\nPrevious raw response:\n" + str(record["raw_response"])
                      + "\nValidation feedback:\n" + error + "\nReturn the corrected JSON object.")
        raise RejectedResponses(f"three rejected responses for {key}; see journal")

    def finish(self):
        files = {path.name for path in self.source.glob("*.json")}
        if files != self.consumed:
            raise ValueError(f"unused or missing journal entries: {sorted(files ^ self.consumed)}")
        totals = {"attempts": len(files), "input_tokens": 0, "output_tokens": 0,
                  "validation_errors": 0, "parse_errors": 0, "transport_errors": 0}
        for name in files:
            record = read(self.directory / name)
            usage = record["usage"]
            totals["input_tokens"] += usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
            totals["output_tokens"] += usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
            for field in ("validation_error", "parse_error", "transport_error"):
                totals[field + "s"] += int(record[field] is not None)
        return totals
