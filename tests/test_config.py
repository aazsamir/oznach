from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from oznach.config import Settings, write_config


def test_defaults_are_sane():
    settings = Settings()
    assert settings.llm_base_url.endswith("/v1")
    assert settings.concurrency >= 1
    assert settings.resolved_db_path.name == "oznach.db"
    assert settings.artifacts_dir.name == "artifacts"


def test_derived_paths(tmp_path: Path):
    settings = replace(Settings(), data_dir=tmp_path / "data")
    assert settings.resolved_db_path == tmp_path / "data" / "oznach.db"
    assert settings.artifacts_dir == tmp_path / "data" / "cache" / "artifacts"


def test_from_dict_roundtrip(tmp_path: Path):
    settings = replace(Settings(), data_dir=tmp_path / "data", concurrency=4)
    restored = Settings.from_dict(settings.to_dict())
    assert restored.concurrency == 4
    assert restored.data_dir == settings.data_dir


def test_from_dict_rejects_unknown_keys():
    with pytest.raises(ValueError):
        Settings.from_dict({"nope": 1})


def test_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"concurrency": 2}), encoding="utf-8")
    monkeypatch.setenv("OZNACH_CONCURRENCY", "7")
    monkeypatch.setenv("OZNACH_LLM_BASE_URL", "http://example:1234/v1")
    monkeypatch.setenv("OZNACH_DATA_DIR", str(tmp_path / "data"))
    settings = Settings.load(config)
    assert settings.concurrency == 7
    assert settings.llm_base_url == "http://example:1234/v1"
    assert settings.data_dir == tmp_path / "data"


def test_allowed_roots(tmp_path: Path):
    inside = tmp_path / "inside"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    settings = replace(Settings(), allowed_roots=(inside,))
    assert settings.is_path_allowed(inside / "a.mp4")
    assert not settings.is_path_allowed(outside / "b.mp4")


def test_write_config(tmp_path: Path):
    target = tmp_path / "nested" / "config.json"
    settings = replace(Settings(), concurrency=3)
    written = write_config(settings, target)
    assert written == target
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["concurrency"] == 3
    assert Settings.from_dict(payload).concurrency == 3


def test_ensure_dirs(tmp_path: Path):
    settings = replace(Settings(), data_dir=tmp_path / "data")
    settings.ensure_dirs()
    assert settings.resolved_db_path.parent.exists()
    assert settings.artifacts_dir.exists()


def test_config_file_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tmp_path / "oznach.json"
    config.write_text(json.dumps({"concurrency": 9}), encoding="utf-8")
    monkeypatch.setenv("OZNACH_CONFIG", str(config))
    settings = Settings.load()
    assert settings.concurrency == 9
