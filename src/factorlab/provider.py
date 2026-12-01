"""Text-only formula proposal backends. All economic decisions are evaluated locally."""

import json
import os
import random
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from .formula import PROMPT_SCHEMA, random_formula


class ProviderError(RuntimeError):
    """A provider could not complete a request."""


def _prompt(prompt: str, count: int) -> str:
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    return (
        "Propose candidate financial factors using only the supplied context. "
        "Do not access files, the internet, or tools.\n"
        f"{PROMPT_SCHEMA}\n\n{prompt}\n\n"
        f'Return exactly {count} formula objects inside {{"formulas": [...]}}. '
        "Write just the JSON, with no commentary."
    )


def _parse_formulas(content: str, count: int) -> list[dict]:
    if not isinstance(content, str):
        raise ValueError("model returned no text")
    content = content.strip()
    if content.startswith(("```json\n", "```\n")) and content.endswith("```"):
        content = content.split("\n", 1)[1][:-3].strip()
    result = json.loads(content)
    if isinstance(result, dict):
        result = result.get("formulas")
    if not isinstance(result, list) or len(result) != count:
        raise ValueError(f"expected exactly {count} formula objects")
    if not all(isinstance(formula, dict) for formula in result):
        raise ValueError("each candidate must be a formula object")
    return result


class Provider:
    def __init__(self, name: str, model: str, *, is_llm: bool):
        self.metadata = {"provider": name, "model": model, "is_llm": is_llm}
        self.last_usage = {}

    def _request(self, content: str) -> str:
        raise NotImplementedError

    def propose_batch(self, prompt: str, count: int) -> list[dict]:
        return _parse_formulas(self._request(_prompt(prompt, count)), count)

    def review(self, prompt: str) -> str:
        content = (
            "You are the quantitative experiment reviewer. Use only the evidence "
            "supplied below. Identify one specific observation, its financial "
            "interpretation, and a testable change for the next round. Where evidence "
            "is absent, state that limitation. Do not use files, internet, or tools. "
            "Write at most three short sentences of plain text.\n\n" + prompt
        )
        review = self._request(content)
        if not isinstance(review, str) or not review.strip():
            raise ValueError("the reviewer returned no text")
        return review.strip()[:1500]

    def propose(self, prompt: str) -> dict:
        return self.propose_batch(prompt, 1)[0]


class DemoProvider(Provider):
    """Deterministic generator for exercising the workflow without a model."""

    def propose_batch(self, prompt: str, count: int) -> list[dict]:
        rng = random.Random(_prompt(prompt, count))
        return [random_formula(rng) for _ in range(count)]

    def review(self, prompt: str) -> str:
        return "[offline demo reviewer] Vary the smoothing window in the next round."


class OpenAICompatibleProvider(Provider):
    def __init__(self, model: str, base_url: str, api_key: str | None):
        super().__init__("openai", model, is_llm=True)
        parsed = urllib.parse.urlsplit(base_url)
        local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        valid_transport = parsed.scheme == "https" or (parsed.scheme == "http" and local)
        has_url_credentials = parsed.username is not None or parsed.password is not None
        if not parsed.hostname or not valid_transport or has_url_credentials or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL must be an HTTPS URL, or a loopback HTTP URL")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key

    def _request(self, content: str) -> str:
        payload = {
            "model": self.metadata["model"],
            "messages": [{"role": "user", "content": content}],
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        if self.api_key:
            request.add_unredirected_header("Authorization", "Bearer " + self.api_key)
        self.last_usage = {}
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"model endpoint returned HTTP {exc.code}") from exc
        except (OSError, ValueError) as exc:
            raise ProviderError("model endpoint failed to return a JSON response") from exc
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("model endpoint returned no assistant message") from exc
        self.last_usage = result.get("usage") or {}
        return content


class CodexProvider(Provider):
    def _request(self, content: str) -> str:
        self.last_usage = {}
        cmd = [
            "codex", "--no-daemon", "-a", "never", "exec",
            "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
            "--ignore-rules", "--sandbox", "read-only", "--json",
            "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
            "-c", 'model_reasoning_effort="low"', "--model", self.metadata["model"],
        ]
        for feature in ("apps", "plugins", "browser_use", "shell_tool", "unified_exec",
                        "multi_agent", "hooks", "skill_search", "sleep_tool"):
            cmd.extend(["--disable", feature])
        cmd.append("-")
        with tempfile.TemporaryDirectory(prefix="factorlab-model-") as neutral_dir:
            try:
                result = subprocess.run(
                    cmd, input=content, text=True, capture_output=True,
                    cwd=neutral_dir, timeout=150, check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise ProviderError("Codex CLI unavailable or request timed out") from exc
        if result.returncode:
            raise ProviderError(f"Codex CLI exited with {result.returncode}; check 'codex login status'")
        answer = None
        for line in result.stdout.splitlines():
            event = json.loads(line)
            item = event.get("item", {})
            if event.get("type") in {"item.started", "item.completed"}:
                if item.get("type") not in {"agent_message", "reasoning"}:
                    raise ProviderError("Codex produced a non-text action during a proposal")
                if item.get("type") == "agent_message" and event["type"] == "item.completed":
                    answer = item.get("text")
            if event.get("type") == "turn.completed":
                self.last_usage = event.get("usage") or {}
        if answer is None:
            raise ProviderError("Codex CLI returned no assistant message")
        return answer


def create_provider(name: str, model: str | None = None) -> Provider:
    """Select a backend explicitly. An unavailable LLM raises an error."""
    if name == "demo":
        return DemoProvider("demo", "deterministic-offline", is_llm=False)
    model = model or os.getenv("FACTORLAB_MODEL")
    if name == "codex":
        if not shutil.which("codex"):
            raise ProviderError("Codex CLI is unavailable")
        return CodexProvider("codex", model or "gpt-6.1-sol", is_llm=True)
    if name == "openai":
        if not model:
            raise ValueError("set the model name or FACTORLAB_MODEL for this endpoint")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key = os.getenv("OPENAI_API_KEY")
        if base_url.rstrip("/") == "https://api.openai.com/v1" and not key:
            raise ProviderError("set OPENAI_API_KEY for the OpenAI endpoint")
        return OpenAICompatibleProvider(model, base_url, key)
    raise ValueError(f"unknown provider: {name}")
