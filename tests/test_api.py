from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oznach.app import create_app
from oznach.schemas import (
    Edge,
    ImageNode,
    LiteralNode,
    Pipeline,
    StoreTagsNode,
    TagsNode,
    TemplateNode,
)


def image_graph(*node_ids: str) -> Pipeline:
    """A literal -> image node chain per requested node id."""

    nodes: list = []
    edges: list[Edge] = []
    for node_id in node_ids:
        nodes.append(LiteralNode(id=f"prompt_{node_id}", text=f"prompt for {node_id}"))
        nodes.append(ImageNode(id=node_id))
        edges.append(
            Edge(**{"from": f"prompt_{node_id}", "to": node_id, "to_port": "prompt"})
        )
    return Pipeline(nodes=nodes, edges=edges)


def tags_graph() -> Pipeline:
    """The image chain plus a tag node reading its caption, and a sink."""

    pipeline = image_graph("describe")
    pipeline.nodes += [
        TemplateNode(id="tag_prompt", template="tags:\n{tag_list}\n{a}"),
        TagsNode(id="tags", max_tags=5),
        StoreTagsNode(id="store_tags"),
    ]
    pipeline.edges += [
        Edge(**{"from": "describe", "to": "tag_prompt", "to_port": "a"}),
        Edge(**{"from": "tag_prompt", "to": "tags", "to_port": "prompt"}),
        Edge(**{"from": "tags", "from_port": "tags", "to": "store_tags", "to_port": "tags"}),
    ]
    return pipeline


from tests.conftest import make_settings, requires_ffmpeg  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_config_masks_secrets(client: TestClient):
    response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json()["llm_api_key"] == "***"
    assert response.json()["api_token"] is None


def test_api_token_is_enforced(tmp_path: Path):
    from dataclasses import replace

    settings = replace(make_settings(tmp_path), api_token="s3cret")
    settings.ensure_dirs()
    with TestClient(create_app(settings)) as guarded:
        # Health and the schema stay open for probes and API clients.
        assert guarded.get("/api/health").status_code == 200
        assert guarded.get("/api/schema.json").status_code == 200
        assert guarded.get("/api/stats").status_code == 401
        assert (
            guarded.get("/api/stats", headers={"Authorization": "Bearer nope"}).status_code == 401
        )

        token = {"Authorization": "Bearer s3cret"}
        assert guarded.get("/api/stats", headers=token).status_code == 200
        # Scripts can use the simpler header too.
        assert guarded.get("/api/stats", headers={"X-API-Token": "s3cret"}).status_code == 200
        assert guarded.get("/api/config", headers=token).json()["api_token"] == "***"


def test_cors_origins_are_configurable(tmp_path: Path):
    from dataclasses import replace

    settings = replace(make_settings(tmp_path), cors_origins=("https://ui.example.com",))
    settings.ensure_dirs()
    with TestClient(create_app(settings)) as app_client:
        response = app_client.get("/api/health", headers={"Origin": "https://ui.example.com"})
        assert response.headers["access-control-allow-origin"] == "https://ui.example.com"
        other = app_client.get("/api/health", headers={"Origin": "https://nope.example"})
        assert "access-control-allow-origin" not in other.headers


def test_healthz(client: TestClient):
    response = client.get("/api/healthz")
    assert response.status_code == 200
    assert response.text.strip() == "ok"


def test_stats(client: TestClient):
    response = client.get("/api/stats")
    assert response.status_code == 200
    assert response.json()["media"] == 0


def test_pipeline_crud(client: TestClient):
    response = client.get("/api/pipeline")
    assert response.status_code == 200
    original = response.json()
    assert original["nodes"]

    pipeline = image_graph("solo")
    response = client.put("/api/pipeline", json=pipeline.model_dump(mode="json"))
    assert response.status_code == 200
    assert "solo" in [node["id"] for node in response.json()["nodes"]]

    response = client.post("/api/pipeline/reset")
    assert response.status_code == 200
    assert "solo" not in [node["id"] for node in response.json()["nodes"]]


def test_pipeline_node_types(client: TestClient):
    response = client.get("/api/pipeline/node-types")
    assert response.status_code == 200
    payload = response.json()
    assert payload["levels"] == ["run", "media", "scene"]
    types = {spec["type"] for spec in payload["node_types"]}
    assert {"literal", "template", "image", "video", "prompt", "tags", "combine"} <= types
    image = next(spec for spec in payload["node_types"] if spec["type"] == "image")
    assert image["levels"] == ["scene"]
    assert any(port["name"] == "prompt" for port in image["inputs"])
    widgets = {widget["name"] for widget in image["widgets"]}
    assert {"frame_position", "max_pixels", "temperature"} <= widgets

    detector = next(spec for spec in payload["node_types"] if spec["type"] == "nudenet")
    assert detector["levels"] == ["scene"]
    assert [port["name"] for port in detector["outputs"]] == ["tags", "text"]
    labels = next(widget for widget in detector["widgets"] if widget["name"] == "labels")
    assert labels["kind"] == "multi"
    assert "FACE_MALE" in labels["options"]
    assert "FACE_MALE" not in labels["default"]


def test_pipeline_accepts_a_detector_node(client: TestClient):
    payload = {
        "nodes": [
            {"id": "scan", "type": "nudenet", "labels": ["BELLY_EXPOSED"], "min_confidence": 0.5},
            {"id": "store", "type": "store_tags", "allow_new": True, "category": "nsfw"},
        ],
        "edges": [{"from": "scan", "from_port": "tags", "to": "store", "to_port": "tags"}],
    }
    response = client.put("/api/pipeline", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["nodes"][0]["labels"] == ["BELLY_EXPOSED"]
    assert response.json()["nodes"][0]["min_confidence"] == 0.5

    # An unknown label is a validation error, not a detector that finds nothing.
    payload["nodes"][0]["labels"] = ["NIPPLES"]
    assert client.put("/api/pipeline", json=payload).status_code == 422
    client.post("/api/pipeline/reset")


def test_pipeline_rejects_bad_wiring(client: TestClient):
    payload = {
        "nodes": [
            {"id": "text", "type": "literal", "text": "x"},
            {"id": "cap", "type": "image"},
        ],
        "edges": [{"from": "text", "to": "cap", "to_port": "nope"}],
    }
    assert client.put("/api/pipeline", json=payload).status_code == 422


def test_openapi_schema_available(client: TestClient):
    response = client.get("/api/schema.json")
    assert response.status_code == 200
    document = response.json()
    assert document["info"]["title"] == "oznach"
    paths = document["paths"]
    # The endpoints clients need are all in there.
    for path in ("/api/ingest", "/api/caption", "/api/jobs/{job_id}", "/api/tags/{tag_id}"):
        assert path in paths
    assert response.headers["content-type"].startswith("application/json")
    # Same document as FastAPI's default location.
    assert client.get("/openapi.json").json()["paths"].keys() == paths.keys()


def test_pipeline_schema(client: TestClient):
    response = client.get("/api/pipeline/schema")
    assert response.status_code == 200
    assert "properties" in response.json()


def test_pipeline_rejects_invalid(client: TestClient):
    response = client.put("/api/pipeline", json={"nodes": [{"id": "bad id", "type": "literal"}]})
    assert response.status_code == 422


def test_tags_crud(client: TestClient):
    response = client.get("/api/tags")
    assert response.status_code == 200
    seeded = len(response.json())
    assert seeded > 0

    response = client.post("/api/tags/one", json={"name": "test_tag", "category": "test"})
    assert response.status_code == 200
    tag_id = response.json()["id"]

    response = client.get("/api/tags", params={"query": "test_tag"})
    assert [tag["name"] for tag in response.json()] == ["test_tag"]

    response = client.delete(f"/api/tags/{tag_id}")
    assert response.status_code == 200
    assert response.json()["deleted"] is True

    response = client.delete(f"/api/tags/{tag_id}")
    assert response.status_code == 404


def test_tags_bulk(client: TestClient):
    payload = {"tags": [{"name": "a_tag"}, {"name": "b_tag"}], "replace": True}
    response = client.post("/api/tags", json=payload)
    assert response.status_code == 200
    assert [tag["name"] for tag in response.json()] == ["a_tag", "b_tag"]


def test_tag_read_and_update(client: TestClient):
    tag_id = client.post("/api/tags/one", json={"name": "crud_tag"}).json()["id"]

    response = client.get(f"/api/tags/{tag_id}")
    assert response.status_code == 200
    assert response.json()["name"] == "crud_tag"

    response = client.put(f"/api/tags/{tag_id}", json={"name": "crud_tag2", "enabled": False})
    assert response.status_code == 200
    assert response.json() == {
        "id": tag_id,
        "name": "crud_tag2",
        "category": None,
        "description": None,
        "enabled": False,
    }

    # PATCH is an alias, and partial updates leave other fields alone.
    response = client.patch(f"/api/tags/{tag_id}", json={"description": "hello"})
    assert response.json()["description"] == "hello"
    assert response.json()["enabled"] is False

    assert client.get("/api/tags/9999").status_code == 404
    assert client.put("/api/tags/9999", json={"name": "x"}).status_code == 404
    client.post("/api/tags/one", json={"name": "other_tag"})
    assert client.put(f"/api/tags/{tag_id}", json={"name": "other_tag"}).status_code == 409


def stub_runner(monkeypatch, client: TestClient) -> None:
    """Swap the LLM client used by background jobs for a canned one."""

    from oznach.llamacpp import ChatResult
    from oznach.runner import GraphRunner

    class StubClient:
        async def chat(self, messages, **kwargs):
            if kwargs.get("json_schema") is not None:  # tag step
                return ChatResult(text='{"tags": ["bedroom"]}')
            return ChatResult(text="stub caption")

        async def close(self):
            pass

    def factory(db, settings, on_progress=None):
        return GraphRunner(db, settings, client=StubClient(), on_progress=on_progress)

    monkeypatch.setattr(client.app.state.oz.jobs, "runner_factory", factory)
    pipeline = image_graph("describe")
    client.put("/api/pipeline", json=pipeline.model_dump(mode="json"))


@requires_ffmpeg
def test_ingest_job_returns_id_and_result(client: TestClient, image_file: Path):
    response = client.post("/api/ingest", json={"paths": [str(image_file)]})
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "ingest"
    assert job["result"] is None

    finished = wait_for_job(client, job["id"])
    assert finished["status"] == "done"
    assert finished["result"]["media"] == 1
    media_id = finished["result"]["media_ids"][0]
    # prepare defaults to true, so a scene already exists.
    assert client.get(f"/api/media/{media_id}").json()["scene_count"] == 1


@requires_ffmpeg
def test_ingest_and_caption_in_one_request(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    response = client.post(
        "/api/ingest",
        json={"paths": [str(image_file)], "prepare": True, "caption": True},
    )
    assert response.status_code == 202
    finished = wait_for_job(client, response.json()["id"])
    assert finished["status"] == "done"
    assert finished["result"]["media"] == 1
    assert finished["result"]["captions"] == 1

    media_id = finished["result"]["media_ids"][0]
    detail = client.get(f"/api/media/{media_id}").json()
    scene_id = detail["scenes"][0]["id"]
    outputs = client.get(f"/api/scenes/{scene_id}").json()["outputs"]
    assert [output["text"] for output in outputs] == ["stub caption"]


@requires_ffmpeg
def test_caption_job_by_path_ingests_first(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    response = client.post("/api/caption", json={"path": str(image_file)})
    assert response.status_code == 202
    assert response.json()["kind"] == "ingest"

    finished = wait_for_job(client, response.json()["id"])
    assert finished["status"] == "done"
    assert finished["result"]["captions"] == 1


@requires_ffmpeg
def test_caption_job_by_media_id(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    media_id = client.post("/api/media/ingest", json={"paths": [str(image_file)]}).json()[0]["id"]
    response = client.post("/api/caption", json={"media_id": media_id})
    assert response.status_code == 202
    assert response.json()["kind"] == "caption"
    finished = wait_for_job(client, response.json()["id"])
    assert finished["status"] == "done"

    assert client.post("/api/caption", json={"media_id": 999}).status_code == 404
    # Exactly one of path/media_id is required.
    assert client.post("/api/caption", json={}).status_code == 422
    assert client.post("/api/caption", json={"path": "x", "media_id": 1}).status_code == 422


@requires_ffmpeg
def test_ingest_job_path_not_allowed(tmp_path: Path):
    from dataclasses import replace

    settings = replace(make_settings(tmp_path), allowed_roots=(tmp_path / "allowed",))
    settings.ensure_dirs()
    app = create_app(settings)
    with TestClient(app) as test_client:
        response = test_client.post("/api/ingest", json={"paths": [str(tmp_path)]})
        assert response.status_code == 403
        response = test_client.post("/api/caption", json={"path": str(tmp_path)})
        assert response.status_code == 403


@requires_ffmpeg
def test_ingest_job_accepts_a_directory(client: TestClient, tmp_path: Path, image_file: Path):
    folder = tmp_path / "set"
    folder.mkdir()
    (folder / image_file.name).write_bytes(image_file.read_bytes())
    response = client.post("/api/ingest", json={"paths": [str(folder)]})
    assert response.status_code == 202
    finished = wait_for_job(client, response.json()["id"])
    assert finished["status"] == "done"
    assert finished["result"]["media"] == 1


@requires_ffmpeg
def test_media_filters_by_captions_and_tags(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    client.put("/api/pipeline", json=tags_graph().model_dump(mode="json"))
    client.post("/api/tags/one", json={"name": "bedroom"})
    captioned = client.post("/api/ingest", json={"paths": [str(image_file)], "caption": True})
    job = wait_for_job(client, captioned.json()["id"])
    assert job["status"] == "done"
    media_id = job["result"]["media_ids"][0]

    # Second media, deliberately never captioned.
    folder = image_file.parent / "extra"
    folder.mkdir(exist_ok=True)
    other = folder / "other.jpg"
    other.write_bytes(image_file.read_bytes())
    client.post("/api/media/ingest", json={"paths": [str(other)]})

    assert len(client.get("/api/media").json()) == 2
    with_captions = client.get("/api/media", params={"has_captions": "true"}).json()
    assert [item["id"] for item in with_captions] == [media_id]
    without = client.get("/api/media", params={"has_captions": "false"}).json()
    assert len(without) == 1 and without[0]["id"] != media_id

    # Caption text search hits the stub caption; a miss returns nothing.
    hits = client.get("/api/media", params={"caption_query": "stub"}).json()
    assert [item["id"] for item in hits] == [media_id]
    assert client.get("/api/media", params={"caption_query": "zzz-none"}).json() == []

    # Tags come from the stub tag step and are filterable, including "any"/"all".
    tagged = client.get("/api/media", params={"tag": "bedroom"}).json()
    assert [item["id"] for item in tagged] == [media_id]
    assert client.get("/api/media", params=[("tag", "bedroom"), ("tag", "nope")]).json() == []
    assert [
        item["id"]
        for item in client.get(
            "/api/media", params=[("tag", "bedroom"), ("tag", "nope"), ("tag_mode", "any")]
        ).json()
    ] == [media_id]


@requires_ffmpeg
def test_bulk_prepare_without_captioning(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    first = client.post("/api/media/ingest", json={"paths": [str(image_file)]}).json()[0]
    folder = image_file.parent / "prep"
    folder.mkdir(exist_ok=True)
    second_file = folder / "second.jpg"
    second_file.write_bytes(image_file.read_bytes())
    second = client.post("/api/media/ingest", json={"paths": [str(second_file)]}).json()[0]

    # Nothing has scenes yet, but prepare defaults to true on ingest — force a
    # clean slate by deleting the scenes through a fresh media item instead.
    fresh_file = folder / "third.jpg"
    fresh_file.write_bytes(image_file.read_bytes())
    fresh = client.post(
        "/api/media/ingest", json={"paths": [str(fresh_file)], "prepare": False}
    ).json()
    assert fresh is not None
    unplanned = client.get("/api/media", params={"has_scenes": "false"}).json()
    unplanned_ids = [item["id"] for item in unplanned]
    assert unplanned_ids, "a media item without scenes is needed for this test"

    response = client.post("/api/media/prepare", json={"scope": "missing_scenes"})
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "prepare"
    assert job["params"]["media_ids"] == unplanned_ids
    finished = wait_for_job(client, job["id"])
    assert finished["status"] == "done"
    assert finished["result"]["media"] == len(unplanned_ids)
    assert finished["result"]["scenes"] >= len(unplanned_ids)
    # Preparing does not caption anything.
    captions = [
        caption for caption in client.get("/api/media").json() if caption["id"] in unplanned_ids
    ]
    assert all(item["caption_count"] == 0 for item in captions)

    # Explicit selection, and the empty/unknown cases.
    selected = client.post(
        "/api/media/prepare",
        json={"scope": "media_ids", "media_ids": [first["id"]], "force": True},
    )
    assert selected.status_code == 202
    assert wait_for_job(client, selected.json()["id"])["status"] == "done"
    nothing = client.post("/api/media/prepare", json={"scope": "missing_scenes"})
    assert nothing.status_code == 409
    empty = client.post("/api/media/prepare", json={"scope": "media_ids", "media_ids": []})
    assert empty.status_code == 422
    unknown = client.post("/api/media/prepare", json={"scope": "media_ids", "media_ids": [999]})
    assert unknown.status_code == 404
    assert client.post("/api/media/prepare", json={"scope": "nope"}).status_code == 422
    assert second["id"]  # silence unused warnings


@requires_ffmpeg
def test_bulk_recaption_targets(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    first = client.post("/api/media/ingest", json={"paths": [str(image_file)]}).json()[0]
    folder = image_file.parent / "more"
    folder.mkdir(exist_ok=True)
    second_file = folder / "second.jpg"
    second_file.write_bytes(image_file.read_bytes())
    second = client.post("/api/media/ingest", json={"paths": [str(second_file)]}).json()[0]

    # Explicit selection.
    response = client.post(
        "/api/media/recaption", json={"scope": "media_ids", "media_ids": [second["id"]]}
    )
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "run"
    assert job["params"]["media_ids"] == [second["id"]]
    finished = wait_for_job(client, job["id"])
    assert finished["status"] == "done"
    assert finished["result"]["media_ids"] == [second["id"]]

    # Only the media that still has no captions.
    response = client.post("/api/media/recaption", json={"scope": "missing_captions"})
    assert response.status_code == 202
    job = response.json()
    assert job["params"]["media_ids"] == [first["id"]]
    assert wait_for_job(client, job["id"])["status"] == "done"

    # Nothing missing any more.
    assert (
        client.post("/api/media/recaption", json={"scope": "missing_captions"}).status_code == 409
    )
    # Everything.
    job = client.post("/api/media/recaption", json={"scope": "all"}).json()
    assert sorted(job["params"]["media_ids"]) == sorted([first["id"], second["id"]])
    wait_for_job(client, job["id"])
    # Validation.
    empty = client.post("/api/media/recaption", json={"scope": "media_ids", "media_ids": []})
    assert empty.status_code == 422
    assert (
        client.post(
            "/api/media/recaption", json={"scope": "media_ids", "media_ids": [999]}
        ).status_code
        == 404
    )
    assert client.post("/api/media/recaption", json={"scope": "nope"}).status_code == 422


@requires_ffmpeg
def test_ingest_skips_a_bad_file(client: TestClient, image_file: Path, monkeypatch):
    """One unreadable file must not lose the rest of the batch."""

    from oznach import media as media_mod

    folder = tmp_path = image_file.parent / "mixed_ingest"
    folder.mkdir(exist_ok=True)
    good = folder / "good.jpg"
    good.write_bytes(image_file.read_bytes())
    bad = folder / "bad.jpg"
    bad.write_bytes(image_file.read_bytes())

    real_probe = media_mod.probe

    def probe(path):
        if Path(path).name == "bad.jpg":
            raise OSError("permission denied")
        return real_probe(path)

    monkeypatch.setattr(media_mod, "probe", probe)
    response = client.post("/api/ingest", json={"paths": [str(folder)]})
    assert response.status_code == 202
    finished = wait_for_job(client, response.json()["id"])
    # The job still succeeds, the skipped file is reported.
    assert finished["status"] == "done"
    assert finished["result"]["media"] == 1
    assert finished["result"]["errors"]
    assert "bad.jpg" in finished["result"]["errors"][0]
    assert [item["path"] for item in client.get("/api/media").json()] == [str(good.resolve())]
    assert tmp_path  # keep the variable used


@requires_ffmpeg
def test_caption_job_survives_a_broken_media(client: TestClient, image_file: Path, monkeypatch):
    stub_runner(monkeypatch, client)
    good = image_file.parent / "fine.jpg"
    good.write_bytes(image_file.read_bytes())
    broken = image_file.parent / "broken.jpg"
    broken.write_bytes(image_file.read_bytes())
    ids = [
        item["id"]
        for item in client.post(
            "/api/media/ingest", json={"paths": [str(good), str(broken)]}
        ).json()
    ]
    broken_item = next(item for item in client.get("/api/media").json() if "broken" in item["path"])
    # Unreadable source: the caption step for that media fails, the rest run.
    broken_item_path = Path(broken_item["path"])
    broken_item_path.chmod(0o000)
    try:
        response = client.post("/api/media/recaption", json={"scope": "all", "force": True})
        assert response.status_code == 202
        finished = wait_for_job(client, response.json()["id"])
    finally:
        broken_item_path.chmod(0o644)

    # The batch finishes; the broken item is flagged, not fatal.
    assert finished["status"] == "done"
    assert finished["failed"] >= 1
    assert finished["result"]["errors"]
    # The healthy media is in the summary; the broken one only in errors.
    assert set(finished["result"]["media_ids"]) <= set(ids)
    assert len(finished["result"]["media_ids"]) == 1
    good_item = next(item for item in client.get("/api/media").json() if "fine" in item["path"])
    assert good_item["caption_count"] >= 1


@requires_ffmpeg
def test_ingest_and_media_detail(client: TestClient, image_file: Path):
    response = client.post("/api/media/ingest", json={"paths": [str(image_file)]})
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 1
    media_id = items[0]["id"]

    response = client.get("/api/media")
    assert response.status_code == 200
    assert len(response.json()) == 1

    response = client.get(f"/api/media/{media_id}")
    assert response.status_code == 200
    assert response.json()["scenes"] == []

    response = client.post(f"/api/media/{media_id}/prepare")
    assert response.status_code == 200
    assert response.json()["scene_count"] == 1

    response = client.get(f"/api/media/{media_id}")
    detail = response.json()
    scene_id = detail["scenes"][0]["id"]
    assert detail["scenes"][0]["keyframe"]

    response = client.get(f"/api/scenes/{scene_id}")
    assert response.status_code == 200
    assert response.json()["id"] == scene_id

    response = client.get(f"/api/scenes/{scene_id}/keyframe")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")

    response = client.get(f"/api/media/{media_id}/file")
    assert response.status_code == 200


def test_ingest_missing_path(client: TestClient):
    response = client.post("/api/media/ingest", json={"paths": ["/does/not/exist"]})
    assert response.status_code == 400


def test_ingest_path_not_allowed(tmp_path: Path):
    from dataclasses import replace

    settings = replace(make_settings(tmp_path), allowed_roots=(tmp_path / "allowed",))
    settings.ensure_dirs()
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post("/api/media/ingest", json={"paths": [str(tmp_path)]})
        assert response.status_code == 403


def test_media_not_found(client: TestClient):
    assert client.get("/api/media/999").status_code == 404
    assert client.delete("/api/media/999").status_code == 404
    assert client.get("/api/scenes/999").status_code == 404


def wait_for_job(client: TestClient, job_id: int, timeout: float = 15.0) -> dict:
    """Poll a job until it settles (the API returns 202 and the UI polls)."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


@requires_ffmpeg
def test_caption_scene_endpoint(client: TestClient, image_file: Path, monkeypatch):
    from oznach.runner import GraphRunner

    class StubClient:
        async def chat(self, messages, **kwargs):
            from oznach.llamacpp import ChatResult

            return ChatResult(text="stub caption")

        async def close(self):
            pass

    def factory(db, settings, on_progress=None):
        return GraphRunner(db, settings, client=StubClient(), on_progress=on_progress)

    # The endpoint queues a background job, so the stub has to reach JobManager.
    monkeypatch.setattr(client.app.state.oz.jobs, "runner_factory", factory)
    pipeline = image_graph("describe", "describe_again")
    client.put("/api/pipeline", json=pipeline.model_dump(mode="json"))
    response = client.post("/api/media/ingest", json={"paths": [str(image_file)]})
    media_id = response.json()[0]["id"]
    client.post(f"/api/media/{media_id}/prepare")
    scene_id = client.get(f"/api/media/{media_id}").json()["scenes"][0]["id"]

    response = client.post(f"/api/scenes/{scene_id}/caption", json={})
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "caption"
    assert job["params"]["scene_id"] == scene_id

    finished = wait_for_job(client, job["id"])
    assert finished["status"] == "done"
    # One job unit per node evaluation, so the UI can draw a progress bar:
    # two literals plus two caption nodes on the single scene.
    assert (finished["done"], finished["total"]) == (4, 4)

    detail = client.get(f"/api/scenes/{scene_id}").json()
    assert [output["text"] for output in detail["outputs"]] == ["stub caption", "stub caption"]


def test_caption_scene_endpoint_404(client: TestClient):
    assert client.post("/api/scenes/999/caption", json={}).status_code == 404
    assert client.post("/api/media/999/caption", json={}).status_code == 404


@requires_ffmpeg
def test_export_endpoints(client: TestClient, image_file: Path):
    client.post("/api/media/ingest", json={"paths": [str(image_file)]})
    response = client.get("/api/export", params={"format": "jsonl"})
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line]
    assert len(lines) == 1
    json.loads(lines[0])

    response = client.get("/api/export", params={"format": "json"})
    assert response.status_code == 200
    payload = json.loads(response.text)
    assert isinstance(payload, list)


def test_jobs_endpoints(client: TestClient):
    response = client.post("/api/jobs", json={"kind": "run", "params": {"media_ids": []}})
    assert response.status_code == 200
    job_id = response.json()["id"]

    response = client.get("/api/jobs")
    assert response.status_code == 200
    assert any(job["id"] == job_id for job in response.json())

    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200

    response = client.get("/api/jobs/9999")
    assert response.status_code == 404

    response = client.post(f"/api/jobs/{job_id}/cancel")
    assert response.status_code == 200


def test_models_endpoint_reports_llama_error(client: TestClient):
    response = client.get("/api/models")
    # No llama.cpp server in CI: 502 with a detail message.
    assert response.status_code in (200, 502)
    if response.status_code == 502:
        assert "detail" in response.json()


@requires_ffmpeg
def test_scene_frame_endpoints(client: TestClient, image_file: Path, video_file: Path):
    for path in (image_file, video_file):
        response = client.post("/api/media/ingest", json={"paths": [str(path)]})
        assert response.status_code == 200
        media_id = response.json()[0]["id"]
        client.post(f"/api/media/{media_id}/prepare")
        scene_id = client.get(f"/api/media/{media_id}").json()["scenes"][0]["id"]
        response = client.get(f"/api/scenes/{scene_id}/frame", params={"position": 0.25})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/")
        assert client.get(f"/api/scenes/{scene_id}/keyframe").status_code == 200


def test_keyframe_missing(client: TestClient, image_file: Path):
    response = client.post("/api/media/ingest", json={"paths": [str(image_file)]})
    media_id = response.json()[0]["id"]
    # No scenes prepared yet.
    assert client.get("/api/scenes/999/keyframe").status_code == 404


@requires_ffmpeg
def test_delete_media_and_missing_file(client: TestClient, image_file: Path):
    response = client.post("/api/media/ingest", json={"paths": [str(image_file)]})
    media_id = response.json()[0]["id"]
    image_file.unlink()
    assert client.get(f"/api/media/{media_id}/file").status_code == 404
    assert client.delete(f"/api/media/{media_id}").status_code == 200


def test_events_stream(client: TestClient):
    with client.stream("GET", "/api/jobs/events/stream") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        first = next(response.iter_lines())
        assert first.startswith(":")


@requires_ffmpeg
def test_thumbnail_endpoint(client: TestClient, image_file: Path, video_file: Path):
    for path in (image_file, video_file):
        response = client.post("/api/media/ingest", json={"paths": [str(path)]})
        media_id = response.json()[0]["id"]
        response = client.get(f"/api/media/{media_id}/thumbnail")
        assert response.status_code == 200
        client.post(f"/api/media/{media_id}/prepare")
        response = client.get(f"/api/media/{media_id}/thumbnail")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/")
    assert client.get("/api/media/999/thumbnail").status_code == 404


def test_export_schema(client: TestClient):
    response = client.get("/api/export/schema")
    assert response.status_code == 200
    schema = response.json()
    assert schema["title"] == "ExportRow"
    assert "scenes" in schema["properties"]


def test_pipeline_levels_endpoint(client: TestClient):
    response = client.get("/api/pipeline/levels")
    assert response.status_code == 200
    levels = response.json()
    # The default graph: literals per run, the caption node per scene.
    assert levels["prompt_describe"] == "run"
    assert levels["describe"] == "scene"
    assert levels["media_captions"] == "media"


@requires_ffmpeg
def test_delete_media_keeps_the_file_on_disk(client: TestClient, image_file: Path):
    """Deleting from the library removes rows and cached frames, never the file."""

    media_id = client.post("/api/media/ingest", json={"paths": [str(image_file)]}).json()[0]["id"]
    client.post(f"/api/media/{media_id}/prepare")
    assert client.get(f"/api/media/{media_id}").json()["scene_count"] == 1

    response = client.delete(f"/api/media/{media_id}")
    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert client.get(f"/api/media/{media_id}").status_code == 404
    assert client.get("/api/media").json() == []
    # The source file is untouched.
    assert image_file.exists() and image_file.stat().st_size > 0
    # Re-ingesting the same path brings it back, without captions.
    again = client.post("/api/media/ingest", json={"paths": [str(image_file)]}).json()[0]
    assert again["id"] != media_id
    assert again["caption_count"] == 0


@requires_ffmpeg
def test_bulk_delete_media(client: TestClient, image_file: Path, tmp_path: Path):
    second = tmp_path / "second.png"
    second.write_bytes(image_file.read_bytes())
    ids = [
        item["id"]
        for item in client.post(
            "/api/media/ingest", json={"paths": [str(image_file), str(second)]}
        ).json()
    ]
    response = client.post("/api/media/delete", json={"media_ids": ids})
    assert response.status_code == 200
    assert response.json()["deleted"] == 2
    assert client.get("/api/media").json() == []
    assert image_file.exists() and second.exists()

    assert client.post("/api/media/delete", json={"media_ids": []}).status_code == 422
    assert client.post("/api/media/delete", json={"media_ids": [999]}).status_code == 404
    assert client.post("/api/media/delete", json={}).status_code == 422
