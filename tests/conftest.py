from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from oznach.config import Settings
from oznach.db import Database
from oznach.llamacpp import ChatResult

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def make_settings(tmp_path: Path) -> Settings:
    base = Settings()
    return replace(
        base,
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        db_path=tmp_path / "oznach.db",
        concurrency=2,
        request_timeout=30.0,
    )


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    return settings


@pytest.fixture()
def db(settings: Settings) -> Database:
    database = Database(settings.resolved_db_path)
    yield database
    database.close()


class FakeClient:
    """Records calls and returns scripted responses."""

    def __init__(self, responses: list[ChatResult] | None = None) -> None:
        self.calls: list[dict] = []
        self.responses = responses or []
        self.default = ChatResult(text="a detailed caption", model="fake-model")

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if self.responses:
            return self.responses.pop(0)
        return self.default


@pytest.fixture()
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture()
def image_file(tmp_path: Path) -> Path:
    path = tmp_path / "still.png"
    if HAS_FFMPEG:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=64x64:d=1",
                "-frames:v",
                "1",
                "-y",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
    else:  # pragma: no cover - fallback without ffmpeg
        import base64

        path.write_bytes(
            base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
            )
        )
    return path


@pytest.fixture()
def video_file(tmp_path: Path) -> Path:
    if not HAS_FFMPEG:  # pragma: no cover
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x120:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=1.5",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def user_text(messages: list[dict]) -> str:
    """The text parts of the user message (image parts are ignored)."""

    for message in reversed(messages):
        if message["role"] != "user":
            continue
        content = message["content"]
        if isinstance(content, str):
            return content
        return "\n".join(
            part.get("text", "") for part in content if part.get("type") == "text"
        )
    return ""


class RouterClient:
    """Answers by matching the prompt against keyword → text rules.

    Order matters: the first matching rule wins, and anything unmatched falls
    back to ``default``. Handy when a graph fires several calls concurrently and
    a fixed response list would be flaky.
    """

    def __init__(
        self,
        rules: list[tuple[str, str]] | None = None,
        *,
        default: str = "a detailed caption",
        finish_reason: str = "stop",
    ) -> None:
        self.rules = rules or []
        self.default = default
        self.finish_reason = finish_reason
        self.calls: list[dict] = []

    async def chat(self, messages, **kwargs):
        text = user_text(messages)
        self.calls.append({"messages": messages, "prompt": text, **kwargs})
        for needle, response in self.rules:
            if needle in text:
                return ChatResult(
                    text=response, model="fake-model", finish_reason=self.finish_reason
                )
        return ChatResult(text=self.default, model="fake-model", finish_reason=self.finish_reason)


@pytest.fixture()
def router_client() -> RouterClient:
    return RouterClient()
