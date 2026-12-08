"""Text-only v3 providers. Market data, validation and tool execution stay local."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

from factorlab.provider import OpenAICompatibleProvider, ProviderError


class TransientError(ProviderError):
    """A network interruption, timeout, HTTP 429 or server failure."""


class DemoJsonProvider:
    metadata = {"provider": "demo", "model": "deterministic-offline", "is_llm": False,
                "reasoning_effort": None}


class OpenAICompatibleJsonProvider(OpenAICompatibleProvider):
    def __init__(self, model, base_url, api_key, effort, json_mode=True, temperature=None):
        super().__init__(model, base_url, api_key)
        if temperature is not None and (not math.isfinite(temperature) or not 0 <= temperature <= 2):
            raise ValueError("temperature must be in [0, 2]")
        self.metadata.update(reasoning_effort=effort, json_mode=json_mode, temperature=temperature)

    def request(self, prompt):
        body = {"model": self.metadata["model"], "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": self.metadata["reasoning_effort"]}
        if self.metadata["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        if self.metadata["temperature"] is not None:
            body["temperature"] = self.metadata["temperature"]
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        if self.api_key:
            req.add_unredirected_header("Authorization", "Bearer " + self.api_key)
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as exc:
            kind = TransientError if exc.code == 429 or 500 <= exc.code <= 599 else ProviderError
            raise kind(f"model endpoint returned HTTP {exc.code}") from exc
        except OSError as exc:
            raise TransientError("model endpoint network interruption") from exc
        except ValueError as exc:
            raise ProviderError("model endpoint returned invalid protocol JSON") from exc
        try:
            return reply["choices"][0]["message"]["content"], reply.get("usage") or {}
        except (TypeError, KeyError, IndexError) as exc:
            raise ProviderError("model endpoint returned no assistant message") from exc


class CodexJsonProvider:
    def __init__(self, model, effort):
        if not shutil.which("codex"):
            raise ProviderError("Codex CLI is unavailable")
        self.metadata = {"provider": "codex", "model": model, "is_llm": True, "reasoning_effort": effort}

    def request(self, prompt):
        cmd = ["codex", "--no-daemon", "-a", "never", "exec", "--ephemeral", "--skip-git-repo-check",
               "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only", "--json",
               "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
               "-c", 'model_reasoning_effort="' + self.metadata["reasoning_effort"] + '"',
               "--model", self.metadata["model"], "--enable", "skip_host_skill_discovery"]
        for feature in ("apps", "plugins", "browser_use", "in_app_browser", "computer_use",
                        "shell_tool", "unified_exec", "multi_agent", "multi_agent_v2", "hooks",
                        "sleep_tool", "view_image", "image_generation", "goals", "memories",
                        "chronicle", "code_mode", "code_mode_host"):
            cmd.extend(["--disable", feature])
        with tempfile.TemporaryDirectory(prefix="factorlab-v3-model-") as empty_dir:
            try:
                proc = subprocess.run(cmd + ["-"], input=prompt, cwd=empty_dir, text=True,
                                      capture_output=True, check=False, timeout=180)
            except subprocess.TimeoutExpired as exc:
                raise TransientError("Codex request timed out") from exc
            except OSError as exc:
                raise ProviderError("Codex executable unavailable") from exc
        if proc.returncode:
            # Never put raw stderr (which can contain local paths or credentials) in evidence.
            error = (proc.stderr + proc.stdout).lower()
            if any(s in error for s in ("timed out", "connection reset", "stream disconnected",
                                        "network error", "status 429", "too many requests",
                                        "502 bad gateway", "503 service unavailable", "504 gateway timeout")):
                raise TransientError("Codex network or service interruption")
            raise ProviderError(f"Codex exited with {proc.returncode}; check model access and codex login status")
        answer, usage, completed = None, {}, False
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError as exc:
                raise ProviderError("invalid Codex JSONL response") from exc
            if event.get("type") in {"item.started", "item.completed"}:
                item = event["item"]
                if item["type"] not in {"agent_message", "reasoning", "error"}:
                    raise ProviderError("Codex attempted a non-text action")
                if item["type"] == "agent_message" and event["type"] == "item.completed":
                    answer = item.get("text")
            if event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
                completed = True
        if answer is None or not completed:
            raise ProviderError("Codex returned no assistant message")
        return answer, usage


def create_provider(name, model=None, reasoning_effort="low", *, json_mode=True, temperature=None):
    if reasoning_effort not in {"low", "medium", "high"}:
        raise ValueError("reasoning_effort must be low, medium or high")
    if name == "demo":
        return DemoJsonProvider()
    model = model or os.getenv("FACTORLAB_MODEL")
    if name == "codex":
        return CodexJsonProvider(model or "gpt-6.2-astra", reasoning_effort)
    if name == "openai":
        if not model:
            raise ValueError("an OpenAI-compatible model name is required")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key = os.getenv("OPENAI_API_KEY")
        if base_url.rstrip("/") == "https://api.openai.com/v1" and not key:
            raise ProviderError("set OPENAI_API_KEY for the OpenAI endpoint")
        return OpenAICompatibleJsonProvider(model, base_url, key, reasoning_effort, json_mode, temperature)
    raise ValueError(f"unknown provider: {name}")
