"""LLM interface and local Ollama transport."""
import asyncio
from contextlib import suppress
from dataclasses import dataclass
from ipaddress import ip_address
import os
from typing import Literal, Protocol, TypedDict

import httpx
from pydantic import BaseModel, Field


class Settings(BaseModel):
    provider: Literal["ollama", "disabled"] = "ollama"
    model: str = Field(default="qwen2.5:3b", min_length=1, max_length=128)
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = Field(default=180, gt=0, le=280)
    connect_seconds: float = Field(default=2, gt=0, le=10)
    context_window: int = Field(default=4096, ge=2048, le=32768)
    max_output_tokens: int = Field(default=384, ge=64, le=1024)
    temperature: float = Field(default=0.1, ge=0, le=1)
    evidence_budget: int = Field(default=2400, ge=128, le=24000)
    max_passages: int = Field(default=5, ge=1, le=10)

    @classmethod
    def from_environment(cls):
        return cls(**{key: os.environ["LLM_" + key.upper()] for key in cls.model_fields
                      if "LLM_" + key.upper() in os.environ})


class Message(TypedDict):
    role: Literal["system", "user"]
    content: str


class ProviderError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Generation:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    load_ms: float | None = None
    tokens_per_second: float | None = None


class Provider(Protocol):
    name: str
    model: str
    settings: Settings

    def health(self) -> str: ...

    def generate(self, messages: list[Message], schema: dict) -> Generation: ...


class DisabledProvider:
    name = "disabled"
    model = ""

    def __init__(self, settings: Settings, reason: str = "provider_disabled"):
        self.settings = settings
        self.reason = reason

    def health(self) -> str:
        return self.reason

    def generate(self, messages, schema):
        raise ProviderError(self.reason)


class OllamaProvider:
    name = "ollama"
    claim_output = True

    def __init__(self, settings: Settings, transport=None, cancelled=None):
        try:
            url = httpx.URL(settings.base_url)
        except httpx.InvalidURL as exc:
            raise ValueError("Ollama requires a valid loopback HTTP origin") from exc
        try:
            local = ip_address(url.host).is_loopback
        except ValueError:
            local = url.host == "localhost"
        if (not local or url.scheme != "http" or url.userinfo or url.query or url.fragment
                or url.path not in ("", "/")):
            raise ValueError("Ollama requires a loopback HTTP origin")
        if "cloud" in settings.model.lower() or "://" in settings.model:
            raise ValueError("Ollama requires a local model tag")
        self.settings = settings
        self.model = settings.model if ":" in settings.model.rsplit("/", 1)[-1] else settings.model + ":latest"
        self.url = url
        self.transport = transport
        self.cancelled = cancelled

    def _interruptible_chat(self, kwargs):
        async def request():
            settings = self.settings
            async with httpx.AsyncClient(base_url=self.url, trust_env=False, follow_redirects=False,
                                         timeout=httpx.Timeout(settings.timeout_seconds,
                                                               connect=settings.connect_seconds)) as client:
                job = asyncio.create_task(client.post("/api/chat", **kwargs))
                try:
                    while not job.done():
                        if await asyncio.to_thread(self.cancelled):
                            raise ProviderError("generation_cancelled")
                        await asyncio.wait({job}, timeout=.4)
                    return await job
                finally:
                    if not job.done():
                        job.cancel()
                        with suppress(asyncio.CancelledError):
                            await job

        return asyncio.run(request())

    def _request(self, method, path, *, read_seconds=None, **kwargs):
        settings = self.settings
        try:
            if path == "/api/chat" and self.cancelled and self.transport is None:
                response = self._interruptible_chat(kwargs)
            else:
                with httpx.Client(base_url=self.url, trust_env=False, transport=self.transport,
                                  follow_redirects=False, timeout=httpx.Timeout(
                                      read_seconds or settings.timeout_seconds,
                                      connect=settings.connect_seconds)) as client:
                    response = client.request(method, path, **kwargs)
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderError("provider_timeout") from exc
        except httpx.RequestError as exc:
            raise ProviderError("runtime_unavailable") from exc
        except httpx.HTTPStatusError as exc:
            code = "model_unavailable" if path == "/api/chat" and exc.response.status_code == 404 else "provider_failed"
            raise ProviderError(code) from exc
        except ValueError as exc:
            raise ProviderError("provider_invalid_response") from exc
        if not isinstance(payload, dict):
            raise ProviderError("provider_invalid_response")
        return payload

    def health(self) -> str:
        try:
            models = self._request("GET", "/api/tags", read_seconds=3).get("models")
            if not isinstance(models, list):
                raise ProviderError("provider_invalid_response")
            if any(isinstance(row, dict) and (row.get("model") or row.get("name")) == self.model
                   and not row.get("remote_host") and not row.get("remote_model") for row in models):
                return "available"
            return "model_unavailable"
        except ProviderError as exc:
            return exc.code

    def generate(self, messages, schema):
        status = self.health()
        if status != "available":
            raise ProviderError(status)
        settings = self.settings
        payload = self._request("POST", "/api/chat", json={
            "model": self.model, "messages": messages, "stream": False, "format": schema,
            "think": False, "options": {"num_ctx": settings.context_window,
                                       "num_predict": settings.max_output_tokens,
                                       "temperature": settings.temperature},
        })
        message = payload.get("message")
        if (payload.get("done") is not True or payload.get("done_reason") == "length"
                or not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("tool_calls") or not isinstance(message.get("content"), str)):
            raise ProviderError("provider_invalid_response")

        def counter(key):
            value = payload.get(key)
            return value if type(value) is int and value >= 0 else None

        input_tokens, output_tokens = counter("prompt_eval_count"), counter("eval_count")
        load_ns, eval_ns = counter("load_duration"), counter("eval_duration")
        if input_tokens is not None and input_tokens + settings.max_output_tokens > settings.context_window:
            raise ProviderError("provider_context_overflow")
        return Generation(message["content"], input_tokens, output_tokens,
                          round(load_ns / 1e6, 3) if load_ns is not None else None,
                          round(output_tokens * 1e9 / eval_ns, 3)
                          if eval_ns and output_tokens is not None else None)
