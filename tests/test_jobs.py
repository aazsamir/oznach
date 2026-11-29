from __future__ import annotations

import asyncio
from pathlib import Path

from oznach.db import Database
from oznach.jobs import JobManager
from oznach.llamacpp import ChatResult
from oznach.runner import PipelineRunner
from oznach.schemas import ImageCaptionStep, JobKind, JobStatus, Pipeline
from tests.conftest import FakeClient, make_settings, requires_ffmpeg


def _setup(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    return settings, db


def _factory(client: FakeClient):
    def factory(db, settings, on_progress=None):
        return PipelineRunner(db, settings, client=client, on_progress=on_progress)

    return factory


@requires_ffmpeg
async def test_run_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    client = FakeClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = PipelineRunner(db, settings, client=client)
    item = runner.ingest([image_file])[0]

    job = await manager.submit(JobKind.RUN, {"media_ids": [item.id]})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert finished.done == 1
    assert db.get_captions(db.list_scenes(item.id)[0].id)
    await manager.shutdown()
    db.close()


@requires_ffmpeg
async def test_ingest_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    manager = JobManager(db, settings, runner_factory=_factory(FakeClient()))
    job = await manager.submit(JobKind.INGEST, {"paths": [str(image_file)]})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert db.count_media() == 1
    await manager.shutdown()
    db.close()


@requires_ffmpeg
async def test_prepare_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    manager = JobManager(db, settings, runner_factory=_factory(FakeClient()))
    runner = PipelineRunner(db, settings, client=FakeClient())
    item = runner.ingest([image_file])[0]
    job = await manager.submit(JobKind.PREPARE, {"media_ids": [item.id]})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert db.get_media(item.id).scene_count == 1
    await manager.shutdown()
    db.close()


class SlowClient(FakeClient):
    async def chat(self, messages, **kwargs):
        await asyncio.sleep(0.05)
        return ChatResult(text="slow caption")


@requires_ffmpeg
async def test_cancel_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    client = SlowClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = PipelineRunner(db, settings, client=client)
    items = [runner.ingest([image_file])[0] for _ in range(3)]
    job = await manager.submit(JobKind.RUN, {"media_ids": [item.id for item in items]})
    await asyncio.sleep(0.02)
    await manager.cancel(job.id)
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.CANCELLED
    await manager.shutdown()
    db.close()


async def test_subscribers_receive_events(tmp_path: Path):
    settings, db = _setup(tmp_path)
    manager = JobManager(db, settings, runner_factory=_factory(FakeClient()))
    queue = manager.subscribe()
    job = await manager.submit(JobKind.INGEST, {"paths": []})
    await manager.wait(job.id)
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    manager.unsubscribe(queue)
    assert any(event["type"] == "job_queued" for event in events)
    assert any(event["type"] == "job_finished" for event in events)
    await manager.shutdown()
    db.close()


async def test_unknown_job_kind_fails(tmp_path: Path):
    settings, db = _setup(tmp_path)
    manager = JobManager(db, settings, runner_factory=_factory(FakeClient()))
    job = await manager.submit(JobKind.RUN, {"media_ids": []})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    await manager.shutdown()
    db.close()


async def test_cancel_unknown_job(tmp_path: Path):
    settings, db = _setup(tmp_path)
    manager = JobManager(db, settings, runner_factory=_factory(FakeClient()))
    assert await manager.cancel(9999) is False
    await manager.shutdown()
    db.close()
