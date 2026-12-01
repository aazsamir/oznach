from __future__ import annotations

import json
from pathlib import Path

import pytest

from oznach import cli
from oznach.llamacpp import ChatResult, ModelInfo
from tests.conftest import requires_ffmpeg


class FakeAsyncClient:
    def __init__(self, *args, **kwargs):
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if kwargs.get("json_schema"):
            return ChatResult(text='{"tags": []}', model="fake")
        return ChatResult(text="captioned by cli", model="fake")

    async def list_models(self):
        return [ModelInfo(id="fake-model", modalities=["text", "image"])]

    async def close(self):
        pass


@pytest.fixture()
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = tmp_path / "config.json"
    data_dir = tmp_path / "data"
    db_path = tmp_path / "oznach.db"
    monkeypatch.setattr(cli, "LlamaClient", FakeAsyncClient)
    args = [
        "--config",
        str(config),
        "--data-dir",
        str(data_dir),
        "--db",
        str(db_path),
    ]
    return args, tmp_path


def run(args, *extra) -> int:
    return cli.main([*args, *extra])


def test_config_init_and_show(cli_env, capsys):
    args, tmp_path = cli_env
    target = tmp_path / "cfg.json"
    assert run(args, "config", "init", "--out", str(target)) == 0
    assert target.exists()
    payload = json.loads(target.read_text())
    assert "llm_base_url" in payload
    capsys.readouterr()
    assert run(args, "--json", "config") == 0
    printed = json.loads(capsys.readouterr().out)
    assert "db_path" in printed


def test_pipeline_commands(cli_env, capsys):
    args, tmp_path = cli_env
    assert run(args, "pipeline", "show") == 0
    out = capsys.readouterr().out
    assert "nodes" in out

    export_path = tmp_path / "pipeline.json"
    assert run(args, "pipeline", "export", "--out", str(export_path)) == 0
    assert export_path.exists()
    capsys.readouterr()

    assert run(args, "pipeline", "validate", "--file", str(export_path)) == 0

    modified = json.loads(export_path.read_text())
    modified["name"] = "custom"
    modified_path = tmp_path / "custom.json"
    modified_path.write_text(json.dumps(modified))
    assert run(args, "pipeline", "import", "--file", str(modified_path)) == 0
    capsys.readouterr()
    assert run(args, "pipeline", "show") == 0
    assert json.loads(capsys.readouterr().out)["name"] == "custom"

    assert run(args, "pipeline", "reset") == 0
    capsys.readouterr()


def test_tags_commands(cli_env, capsys):
    args, tmp_path = cli_env
    assert run(args, "tags", "add", "my_tag", "--category", "test") == 0
    capsys.readouterr()
    assert run(args, "--json", "tags", "list") == 0
    tags = json.loads(capsys.readouterr().out)
    assert any(tag["name"] == "my_tag" for tag in tags)

    export_path = tmp_path / "tags.json"
    assert run(args, "tags", "export", "--out", str(export_path)) == 0
    capsys.readouterr()
    payload = json.loads(export_path.read_text())
    assert any(tag["name"] == "my_tag" for tag in payload)

    import_path = tmp_path / "new_tags.json"
    import_path.write_text(json.dumps([{"name": "imported_tag", "category": "test"}]))
    assert run(args, "tags", "import", "--file", str(import_path)) == 0
    capsys.readouterr()

    assert run(args, "--json", "tags", "list") == 0
    tags = json.loads(capsys.readouterr().out)
    imported = next(tag for tag in tags if tag["name"] == "imported_tag")
    assert run(args, "tags", "delete") != 0  # missing id
    assert run(args, "tags", "delete", str(imported["id"])) == 0


@requires_ffmpeg
def test_ingest_prepare_run_export(cli_env, capsys, image_file: Path):
    args, tmp_path = cli_env
    assert run(args, "--json", "ingest", str(image_file)) == 0
    items = json.loads(capsys.readouterr().out)
    assert len(items) == 1
    media_id = items[0]["id"]

    assert run(args, "prepare", "--media-ids", str(media_id)) == 0
    capsys.readouterr()
    assert run(args, "run", "--media-ids", str(media_id)) == 0
    capsys.readouterr()

    export_path = tmp_path / "export.jsonl"
    assert run(args, "export", "--out", str(export_path)) == 0
    rows = [json.loads(line) for line in export_path.read_text().splitlines()]
    assert rows[0]["media_id"] == media_id
    assert rows[0]["scenes"][0]["outputs"]

    export_json = tmp_path / "export.json"
    assert run(args, "export", "--format", "json", "--out", str(export_json)) == 0
    assert json.loads(export_json.read_text())[0]["media_id"] == media_id

    assert run(args, "--json", "media", "list") == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed[0]["id"] == media_id

    assert run(args, "media", "show", str(media_id)) == 0
    detail = json.loads(capsys.readouterr().out)
    assert detail["scenes"]

    assert run(args, "--json", "stats") == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["media"] == 1

    assert run(args, "media", "delete", str(media_id)) == 0


@requires_ffmpeg
def test_caption_scene(cli_env, capsys, image_file: Path):
    args, _ = cli_env
    assert run(args, "--json", "ingest", str(image_file)) == 0
    media_id = json.loads(capsys.readouterr().out)[0]["id"]
    assert run(args, "prepare", "--media-ids", str(media_id)) == 0
    capsys.readouterr()
    assert run(args, "--json", "media", "show", str(media_id)) == 0
    scene_id = json.loads(capsys.readouterr().out)["scenes"][0]["id"]
    assert run(args, "--json", "caption-scene", str(scene_id)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scene_id"] == scene_id


def test_jobs_and_models(cli_env, capsys):
    args, _ = cli_env
    assert run(args, "--json", "models") == 0
    models = json.loads(capsys.readouterr().out)
    assert models[0]["id"] == "fake-model"
    assert run(args, "jobs", "list") == 0
    assert run(args, "jobs", "show", "999") != 0


def test_unknown_command(cli_env):
    args, _ = cli_env
    with pytest.raises(SystemExit):
        run(args, "nope")


def test_ingest_missing_path(cli_env):
    args, _ = cli_env
    assert run(args, "ingest", "/nonexistent/path") == 1


def test_export_schema(cli_env, capsys):
    args, _ = cli_env
    assert run(args, "export", "--schema") == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["title"] == "ExportRow"


def test_pipeline_import_accepts_a_legacy_file(cli_env, capsys, tmp_path):
    """A pipeline file from before the graph still imports, converted."""

    import json

    args, tmp_path = cli_env
    legacy = {
        "name": "old",
        "steps": [
            {"id": "describe", "type": "image", "prompt": "describe it"},
            {"id": "tags", "type": "tags", "prompt": "tags\n{tag_list}\n{captions}"},
        ],
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy))
    assert run(args, "pipeline", "import", "--file", str(path)) == 0
    # literal+image, literal+tags+sink: five nodes, four wires
    assert "5 nodes and 4 edges" in capsys.readouterr().out
    assert run(args, "--json", "pipeline", "show") == 0
    shown = json.loads(capsys.readouterr().out)
    assert {"describe", "tags", "store_tags"} <= {node["id"] for node in shown["nodes"]}
    assert shown["edges"]


def test_serve_reload_flags_and_env_passthrough():
    """`--reload` (alias `--watch`) hands the CLI overrides to the child process."""

    import argparse

    from oznach.cli import _env_overrides, build_parser

    parser = build_parser()
    assert parser.parse_args(["serve", "--reload"]).reload is True
    assert parser.parse_args(["serve", "--watch"]).reload is True
    assert parser.parse_args(["serve"]).reload is False

    args = argparse.Namespace(
        db="/tmp/x.db",
        data_dir=None,
        base_url="http://host:1234/v1",
        image_model=None,
        video_model="vid",
        text_model=None,
        concurrency=4,
        host="0.0.0.0",
        port=9000,
        log_level="debug",
        access_log=False,
    )
    env = _env_overrides(args)
    assert env == {
        "OZNACH_DB_PATH": "/tmp/x.db",
        "OZNACH_LLM_BASE_URL": "http://host:1234/v1",
        "OZNACH_VIDEO_MODEL": "vid",
        "OZNACH_CONCURRENCY": "4",
        "OZNACH_HOST": "0.0.0.0",
        "OZNACH_PORT": "9000",
        "OZNACH_LOG_LEVEL": "debug",
        "OZNACH_ACCESS_LOG": "False",
    }
