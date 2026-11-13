"""LLM access layer.

* One `LLMClient` protocol, so the pipeline is provider-agnostic (DeepSeek, OpenAI, Mistral,
  vLLM, Ollama… anything OpenAI-compatible) and fully testable with `FakeLLM`.
* Retries with exponential back-off, per-call token/cost accounting (incl. DeepSeek's
  prompt-cache hits), and a deterministic SQLite response cache that makes evaluation runs
  reproducible and cheap to re-run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from medlens.schemas import Usage

log = logging.getLogger(__name__)

Message = dict[str, str]


class Prices(BaseModel):
    input_per_mtok: float = 0.0
    input_cached_per_mtok: float = 0.0
    output_per_mtok: float = 0.0


def record_usage(usage: Usage | None, prompt: int, completion: int, cached: int, prices: Prices) -> None:
    if usage is None:
        return
    usage.calls += 1
    usage.prompt_tokens += prompt
    usage.completion_tokens += completion
    usage.cached_prompt_tokens += cached
    usage.cost_usd += (
        (prompt - cached) * prices.input_per_mtok
        + cached * prices.input_cached_per_mtok
        + completion * prices.output_per_mtok
    ) / 1e6


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        usage: Usage | None = None,
        tag: str = "",
    ) -> str: ...

    def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        usage: Usage | None = None,
        tag: str = "",
    ) -> Iterator[str]: ...


# ------------------------------------------------------------ provider artefacts
# Some providers occasionally leak internal annotations into the completion text, e.g.
# DeepSeek's moderation tags "<ds_safety>…</ds_safety>". They are stripped from both
# complete() results and token streams (where a tag can be split across chunks).
LEAKED_TAGS = ("ds_safety",)
_LEAK_RE = re.compile("|".join(rf"<{t}>.*?</{t}>" for t in LEAKED_TAGS), re.S)


def strip_provider_artifacts(text: str) -> str:
    return _LEAK_RE.sub("", text)


class StreamSanitizer:
    """Incrementally removes <tag>…</tag> spans from a token stream."""

    def __init__(self, tags: tuple[str, ...] = LEAKED_TAGS) -> None:
        self.opens = [f"<{t}>" for t in tags]
        self.buf = ""
        self.close: str | None = None  # closing tag we are waiting for

    def _partial_suffix(self, s: str) -> int:
        """Length of the longest suffix of `s` that is a proper prefix of an opening tag."""
        best = 0
        for o in self.opens:
            for n in range(min(len(s), len(o) - 1), 0, -1):
                if o.startswith(s[-n:]):
                    best = max(best, n)
                    break
        return best

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out: list[str] = []
        while True:
            if self.close is not None:
                i = self.buf.find(self.close)
                if i == -1:
                    self.buf = self.buf[-(len(self.close) - 1):]
                    return "".join(out)
                self.buf = self.buf[i + len(self.close):]
                self.close = None
                continue
            hits = [(self.buf.find(o), o) for o in self.opens if o in self.buf]
            if hits:
                i, o = min(hits)
                out.append(self.buf[:i])
                self.buf = self.buf[i + len(o):]
                self.close = "</" + o[1:]
                continue
            k = self._partial_suffix(self.buf)
            out.append(self.buf[: len(self.buf) - k])
            self.buf = self.buf[len(self.buf) - k:]
            return "".join(out)

    def flush(self) -> str:
        out = "" if self.close is not None else self.buf
        self.buf, self.close = "", None
        return out


# --------------------------------------------------------------------------- cache
class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)")
        self._db.commit()

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def get(self, k: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM cache WHERE k = ?", (k,)).fetchone()
        return row[0] if row else None

    def put(self, k: str, v: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (k, v, time.time()))
            self._db.commit()


def _is_retryable(exc: BaseException) -> bool:
    import openai

    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


# ------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatibleClient:
    """Works with DeepSeek (`https://api.deepseek.com`) and any OpenAI-compatible server."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        timeout: float = 60.0,
        prices: Prices | None = None,
        extra_body: dict[str, Any] | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.prices = prices or Prices()
        self.extra_body = extra_body or {}
        self.cache = cache

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _create(self, **kwargs: Any) -> Any:
        return self._client.chat.completions.create(**kwargs)

    def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        usage: Usage | None = None,
        tag: str = "",
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        cache_key = None
        if self.cache is not None and kwargs["temperature"] == 0:
            cache_key = ResponseCache.key(kwargs)
            hit = self.cache.get(cache_key)
            if hit is not None:
                if usage is not None:
                    usage.calls += 1  # cached: no tokens billed
                return strip_provider_artifacts(hit)

        t0 = time.perf_counter()
        resp = self._create(**kwargs)
        content = strip_provider_artifacts(resp.choices[0].message.content or "")
        if not content.strip():
            log.warning("llm[%s] returned an empty answer (finish_reason=%s). If thinking mode is on, "
                        "raise MEDLENS_LLM_MAX_TOKENS or disable it via MEDLENS_LLM_EXTRA_BODY.",
                        tag, resp.choices[0].finish_reason)
        u = resp.usage
        if u is not None:
            cached = int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
            record_usage(usage, u.prompt_tokens, u.completion_tokens, cached, self.prices)
        log.debug("llm[%s] %.0f ms", tag, (time.perf_counter() - t0) * 1000)
        if cache_key is not None and content:
            self.cache.put(cache_key, content)  # type: ignore[union-attr]
        return content

    def stream(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        usage: Usage | None = None,
        tag: str = "",
    ) -> Iterator[str]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        sanitizer = StreamSanitizer()
        for event in self._create(**kwargs):
            if event.choices:
                delta = event.choices[0].delta.content
                if delta:
                    clean = sanitizer.feed(delta)
                    if clean:
                        yield clean
            if getattr(event, "usage", None):
                u = event.usage
                cached = int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
                record_usage(usage, u.prompt_tokens, u.completion_tokens, cached, self.prices)
        tail = sanitizer.flush()
        if tail:
            yield tail


# ------------------------------------------------------------------------- fake
class FakeLLM:
    """Deterministic stand-in for tests: `handler(tag, messages, json_mode) -> str`."""

    def __init__(self, handler: Callable[[str, list[Message], bool], str]) -> None:
        self.handler = handler
        self.model = "fake"
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, messages: list[Message], *, json_mode: bool = False, usage: Usage | None = None,
                 tag: str = "", **_: Any) -> str:
        self.calls.append((tag, messages))
        record_usage(usage, 100, 20, 0, Prices())
        return self.handler(tag, messages, json_mode)

    def stream(self, messages: list[Message], *, usage: Usage | None = None, tag: str = "", **_: Any) -> Iterator[str]:
        text = self.complete(messages, usage=usage, tag=tag)
        yield from re.findall(r"\S+\s*", text)


# -------------------------------------------------------------------------- utils
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction (handles code fences and leading/trailing prose)."""
    text = _FENCE_RE.sub("", text.strip())
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {"value": out}
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            try:
                return json.loads(text[s : e + 1])
            except json.JSONDecodeError:
                pass
    log.warning("Could not parse JSON from LLM output: %.200s", text)
    return {}


def build_llm(settings: Any) -> OpenAICompatibleClient:
    if settings.deepseek_api_key is None:
        raise RuntimeError("DEEPSEEK_API_KEY is not set (see .env.example).")
    return OpenAICompatibleClient(
        api_key=settings.deepseek_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_s,
        prices=Prices(
            input_per_mtok=settings.price_input_per_mtok,
            input_cached_per_mtok=settings.price_input_cached_per_mtok,
            output_per_mtok=settings.price_output_per_mtok,
        ),
        extra_body=settings.llm_extra_body,
        cache=ResponseCache(settings.cache_path) if settings.llm_cache else None,
    )
