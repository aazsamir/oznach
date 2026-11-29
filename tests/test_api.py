from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from oznach.app import create_app
from oznach.schemas import ImageCaptionStep, Pipeline
from tests.conftest import make_settings, requires_ffmpeg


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


def test_config_hides_api_key(client: TestClient):
    response = client.get("/api/config")
    assert response.status_code == 200
    assert "llm_api_key" not in response.json()


def test_stats(client: TestClient):
    response = client.get("/api/stats")
    assert response.status_code == 200
    assert response.json()["media"] == 0


def test_pipeline_crud(client: TestClient):
    response = client.get("/api/pipeline")
    assert response.status_code == 200
    original = response.json()
    assert original["steps"]

    pipeline = Pipeline(steps=[ImageCaptionStep(id="solo", prompt="x")])
    response = client.put("/api/pipeline", json=pipeline.model_dump(mode="json"))
    assert response.status_code == 200
    assert response.json()["steps"][0]["id"] == "solo"

    response = client.post("/api/pipeline/reset")
    assert response.status_code == 200
    assert response.json()["steps"][0]["id"] != "solo"


def test_pipeline_schema(client: TestClient):
    response = client.get("/api/pipeline/schema")
    assert response.status_code == 200
    assert "properties" in response.json()


def test_pipeline_rejects_invalid(client: TestClient):
    response = client.put("/api/pipeline", json={"steps": []})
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
    from oznach.runner import PipelineRunner

    class StubClient:
        async def chat(self, messages, **kwargs):
            from oznach.llamacpp import ChatResult

            return ChatResult(text="stub caption")

        async def close(self):
            pass

    def factory(db, settings, on_progress=None):
        return PipelineRunner(db, settings, client=StubClient(), on_progress=on_progress)

    # The endpoint queues a background job, so the stub has to reach JobManager.
    monkeypatch.setattr(client.app.state.oz.jobs, "runner_factory", factory)
    pipeline = Pipeline(
        steps=[
            ImageCaptionStep(id="describe", prompt="x"),
            ImageCaptionStep(id="describe_again", prompt="y"),
        ]
    )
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
    # One job unit per pipeline step, so the UI can draw a progress bar.
    assert (finished["done"], finished["total"]) == (2, 2)

    detail = client.get(f"/api/scenes/{scene_id}").json()
    assert [caption["text"] for caption in detail["captions"]] == ["stub caption", "stub caption"]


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
