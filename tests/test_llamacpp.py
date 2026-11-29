from __future__ import annotations

import json

import httpx
import pytest

from oznach.llamacpp import (
    ChatResult,
    LlamaClient,
    LlamaConnectionError,
    LlamaHTTPError,
    LlamaResponseError,
    build_messages,
    image_to_data_url,
)


def test_build_messages_text_only():
    messages = build_messages(prompt="hello")
    assert messages == [{"role": "user", "content": "hello"}]


def test_build_messages_with_system_and_images():
    messages = build_messages(
        prompt="describe", images=["data:image/jpeg;base64,AAA"], system_prompt="be nice"
    )
    assert messages[0] == {"role": "system", "content": "be nice"}
    content = messages[1]["content"]
    assert content[0]["type"] == "image_url"
    assert content[1] == {"type": "text", "text": "describe"}


def test_image_to_data_url(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"abc")
    url = image_to_data_url(path)
    assert url.startswith("data:image/png;base64,")


def _client(handler) -> LlamaClient:
    transport = httpx.MockTransport(handler)
    return LlamaClient(
        base_url="http://test/v1",
        client=httpx.AsyncClient(transport=transport),
        retry_backoff=0.0,
    )


async def test_chat_success():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "  hello  "}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 5},
            },
        )

    client = _client(handler)
    try:
        result = await client.chat(
            [{"role": "user", "content": "hi"}],
            model="test-model",
            temperature=0.1,
            max_tokens=32,
            json_schema={"type": "object"},
        )
    finally:
        await client.close()
    assert captured["url"] == "http://test/v1/chat/completions"
    assert captured["body"]["response_format"]["type"] == "json_schema"
    assert isinstance(result, ChatResult)
    assert result.text == "hello"
    assert result.model == "test-model"
    assert result.usage == {"total_tokens": 5}
    assert result.finish_reason == "stop"


async def test_chat_retries_on_500():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _client(handler)
    try:
        result = await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()
    assert result.text == "ok"
    assert attempts["n"] == 3


async def test_chat_raises_after_retries():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="nope")

    client = _client(handler)
    try:
        with pytest.raises(LlamaHTTPError) as excinfo:
            await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()
    assert excinfo.value.status == 503
    assert excinfo.value.retryable


async def test_chat_4xx_is_not_retried():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(400, text="bad request")

    client = _client(handler)
    try:
        with pytest.raises(LlamaHTTPError):
            await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()
    assert attempts["n"] == 1


async def test_chat_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    client = _client(handler)
    try:
        with pytest.raises(LlamaConnectionError):
            await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()


async def test_chat_invalid_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client = _client(handler)
    try:
        with pytest.raises(LlamaResponseError):
            await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()


async def test_chat_content_parts_and_reasoning():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": "part"}],
                            "reasoning_content": "ignored",
                        }
                    }
                ]
            },
        )

    client = _client(handler)
    try:
        result = await client.chat([{"role": "user", "content": "x"}])
    finally:
        await client.close()
    assert result.text == "part"


async def test_list_models():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://test/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "model-a",
                        "owned_by": "local",
                        "architecture": {
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["text"],
                        },
                    },
                    {"id": "model-b"},
                    {"nope": True},
                ]
            },
        )

    client = _client(handler)
    try:
        models = await client.list_models()
    finally:
        await client.close()
    assert [model.id for model in models] == ["model-a", "model-b"]
    assert models[0].modalities == ["text", "image"]
    assert models[0].output_modalities == ["text"]
    assert models[1].output_modalities == []


async def test_list_models_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="down")

    client = _client(handler)
    try:
        with pytest.raises(LlamaHTTPError):
            await client.list_models()
    finally:
        await client.close()


async def test_client_lifecycle():
    client = LlamaClient(base_url="http://test/v1")
    await client.__aenter__()
    assert client._client is not None
    await client.__aexit__()
    assert client._client is None


async def test_chat_sends_extra_body():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = _client(handler)
    try:
        await client.chat(
            [{"role": "user", "content": "x"}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    finally:
        await client.close()
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": False}
