"""Async client for llama.cpp's OpenAI-compatible chat-completions API.

Only the handful of endpoints oznach needs are wrapped:

* ``GET  /v1/models``            - list loaded models
* ``POST /v1/chat/completions``  - chat with optional images and JSON schema

Images are passed as ``data:`` URLs in ``image_url`` content parts, which is
what llama.cpp's server accepts for multimodal (mtmd) models.
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


class LlamaError(RuntimeError):
    """Base class for llama.cpp client failures."""


class LlamaConnectionError(LlamaError):
    """The server could not be reached at all."""


class LlamaHTTPError(LlamaError):
    """The server answered with a non-2xx status."""

    def __init__(self, status: int, body: str, url: str) -> None:
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")

    @property
    def retryable(self) -> bool:
        return self.status >= 500 or self.status in (408, 429)


class LlamaResponseError(LlamaError):
    """The server answered 2xx but the payload was unusable."""


@dataclass(slots=True)
class ChatResult:
    text: str
    model: str | None = None
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    latency_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelInfo:
    id: str
    created: int | None = None
    owned_by: str | None = None
    modalities: list[str] = field(default_factory=list)
    output_modalities: list[str] = field(default_factory=list)


def image_to_data_url(path: str | Path, *, max_side: int | None = None) -> str:
    """Encode an image file as a ``data:`` URL.

    ``max_side`` is intentionally *not* implemented here - resizing belongs to
    ffmpeg (see :mod:`oznach.media`) so that this module stays dependency-free.
    """

    path = Path(path)
    mime, _ = mimetypes.guess_type(path.name)
    if mime is None or not mime.startswith("image/"):
        mime = "image/jpeg"
    blob = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{blob}"


def build_messages(
    *,
    prompt: str,
    images: list[str] | None = None,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build a chat-completions ``messages`` array."""

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if images:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": url}} for url in images
        ]
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": prompt})
    return messages


class LlamaClient:
    """Thin async wrapper around llama.cpp's HTTP server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        *,
        api_key: str | None = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._client = client
        self._owns_client = client is None

    # -- lifecycle ---------------------------------------------------------
    async def __aenter__(self) -> LlamaClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_client = True
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # -- endpoints ---------------------------------------------------------
    async def list_models(self) -> list[ModelInfo]:
        url = f"{self.base_url}/models"
        try:
            response = await self.client.get(url, headers=self._headers())
        except httpx.HTTPError as exc:
            raise LlamaConnectionError(f"cannot reach {url}: {exc}") from exc
        if response.status_code >= 400:
            raise LlamaHTTPError(response.status_code, response.text, url)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise LlamaResponseError(f"invalid JSON from {url}") from exc
        models: list[ModelInfo] = []
        for entry in payload.get("data", []):
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            modalities: list[str] = []
            output_modalities: list[str] = []
            architecture = entry.get("architecture")
            if isinstance(architecture, dict):
                modalities = list(architecture.get("input_modalities") or [])
                output_modalities = list(architecture.get("output_modalities") or [])
            models.append(
                ModelInfo(
                    id=entry["id"],
                    created=entry.get("created"),
                    owned_by=entry.get("owned_by"),
                    modalities=modalities,
                    output_modalities=output_modalities,
                )
            )
        return models

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        top_p: float | None = None,
        max_tokens: int = 512,
        json_schema: dict[str, Any] | None = None,
        stop: list[str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Call ``/v1/chat/completions`` with retries on transient failures."""

        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if model:
            body["model"] = model
        if top_p is not None:
            body["top_p"] = top_p
        if stop:
            body["stop"] = stop
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema},
            }
        if extra_body:
            body.update(extra_body)

        attempt = 0
        started = time.monotonic()
        while True:
            attempt += 1
            try:
                response = await self.client.post(url, headers=self._headers(), json=body)
            except httpx.HTTPError as exc:
                if attempt > self.max_retries:
                    raise LlamaConnectionError(
                        f"cannot reach {url} after {attempt} attempts: {exc}"
                    ) from exc
                await asyncio.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                continue
            if response.status_code >= 400:
                error = LlamaHTTPError(response.status_code, response.text, url)
                if error.retryable and attempt <= self.max_retries:
                    await asyncio.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                raise error
            try:
                payload = response.json()
            except json.JSONDecodeError as exc:
                raise LlamaResponseError(f"invalid JSON from {url}") from exc
            return self._parse_chat(payload, started)

    @staticmethod
    def _parse_chat(payload: dict[str, Any], started: float) -> ChatResult:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlamaResponseError(f"no choices in response: {json.dumps(payload)[:500]}")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            # Some servers return content parts; concatenate the text ones.
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        elif isinstance(content, str):
            text = content
        else:
            text = ""
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if not text.strip() and isinstance(reasoning, str):
            text = reasoning
        return ChatResult(
            text=text.strip(),
            model=payload.get("model"),
            usage=payload.get("usage"),
            finish_reason=choice.get("finish_reason"),
            latency_ms=int((time.monotonic() - started) * 1000),
            raw=payload,
        )
