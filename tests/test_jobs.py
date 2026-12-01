from __future__ import annotations

import asyncio
from pathlib import Path

from oznach.db import Database
from oznach.jobs import JobManager
from oznach.llamacpp import ChatResult
from oznach.runner import GraphRunner
from oznach.schemas import Edge, ImageNode, JobKind, JobStatus, LiteralNode, MediaKind, Pipeline
from tests.conftest import FakeClient, make_settings, requires_ffmpeg


def _setup(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    db.set_pipeline(
        Pipeline(
            nodes=[LiteralNode(id="prompt", text="x"), ImageNode(id="describe")],
            edges=[Edge(**{"from": "prompt", "to": "describe", "to_port": "prompt"})],
        )
    )
    return settings, db


def _factory(client: FakeClient):
    def factory(db, settings, on_progress=None):
        return GraphRunner(db, settings, client=client, on_progress=on_progress)

    return factory


@requires_ffmpeg
def test_jobs_are_capped_by_max_concurrent_jobs(tmp_path: Path):
    """Only ``max_concurrent_jobs`` jobs run at once; the rest stay queued."""

    from dataclasses import replace

    settings = replace(make_settings(tmp_path), max_concurrent_jobs=1)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    manager = JobManager(db, settings)
    seen_max = 0
    running = 0

    class SlowRunner:
        def __init__(self, db, settings, on_progress=None):
            pass

        @property
        def cancelled(self):
            return False

        async def run_media(self, media_id, options=None):
            nonlocal running, seen_max
            running += 1
            seen_max = max(seen_max, running)
            await asyncio.sleep(0.05)
            running -= 1

    manager.runner_factory = SlowRunner
    item, _created = db.upsert_media(str(tmp_path / "x.mp4"), MediaKind.VIDEO, size=1, mtime=0.0)
    media_id = item.id

    async def scenario():
        first = await manager.submit(JobKind.RUN, {"media_ids": [media_id]})
        second = await manager.submit(JobKind.RUN, {"media_ids": [media_id]})
        await manager.wait(first.id)
        await manager.wait(second.id)
        return first, second

    first, second = asyncio.run(scenario())
    assert seen_max == 1
    assert db.get_job(first.id).status is JobStatus.DONE
    assert db.get_job(second.id).status is JobStatus.DONE
    db.close()


async def test_run_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    client = FakeClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = GraphRunner(db, settings, client=client)
    item = runner.ingest([image_file])[0]

    job = await manager.submit(JobKind.RUN, {"media_ids": [item.id]})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert finished.done == 1
    assert db.list_outputs(scene_id=db.list_scenes(item.id)[0].id)
    await manager.shutdown()
    db.close()


@requires_ffmpeg
async def test_caption_media_job(tmp_path: Path, image_file: Path):
    settings, db = _setup(tmp_path)
    client = FakeClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = GraphRunner(db, settings, client=client)
    item = runner.ingest([image_file])[0]
    # Three scenes for one image: the model is stubbed, so the frames do not
    # need to exist. Progress counts node evaluations: one literal plus one
    # caption node per scene.
    db.replace_scenes(item.id, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])
    scenes = db.list_scenes(item.id)
    assert len(scenes) == 3

    job = await manager.submit(JobKind.CAPTION, {"media_id": item.id, "force": True})
    assert job.total == 0  # only known once the run starts
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert (finished.done, finished.total, finished.failed) == (4, 4, 0)
    assert all(db.list_outputs(scene_id=scene.id) for scene in scenes)
    await manager.shutdown()
    db.close()


class _SlowClient(FakeClient):
    """FakeClient with a small delay, so a job can be cancelled mid-run."""

    async def chat(self, messages, **kwargs):
        await asyncio.sleep(0.2)
        return await super().chat(messages, **kwargs)


@requires_ffmpeg
async def test_cancel_caption_media_job(tmp_path: Path, image_file: Path):
    from dataclasses import replace

    settings, db = _setup(tmp_path)
    settings = replace(settings, concurrency=1)
    client = _SlowClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = GraphRunner(db, settings, client=client)
    item = runner.ingest([image_file])[0]
    db.replace_scenes(item.id, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)])
    scenes = db.list_scenes(item.id)

    job = await manager.submit(JobKind.CAPTION, {"media_id": item.id, "force": True})
    await asyncio.sleep(0.3)  # first scene is underway
    assert await manager.cancel(job.id) is True

    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.CANCELLED
    assert 0 < finished.done < finished.total
    assert db.list_outputs(scene_id=scenes[0].id)
    assert not db.list_outputs(scene_id=scenes[-1].id)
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
    runner = GraphRunner(db, settings, client=FakeClient())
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
    runner = GraphRunner(db, settings, client=client)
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


@requires_ffmpeg
async def test_scene_caption_job_finishes_its_own_progress(tmp_path: Path, image_file: Path):
    """A per-scene job reports 100%: media-level nodes are not part of it."""

    settings, db = _setup(tmp_path)
    client = FakeClient()
    manager = JobManager(db, settings, runner_factory=_factory(client))
    runner = GraphRunner(db, settings, client=client)
    item = runner.ingest([image_file])[0]
    runner.prepare_media(item.id)
    scene = db.list_scenes(item.id)[0]
    # add a media-level branch that a single-scene run must ignore
    pipeline = db.get_pipeline()
    doc = pipeline.model_dump(mode="json")
    doc["nodes"] += [
        {"id": "block", "type": "combine"},
        {"id": "title_prompt", "type": "template", "template": "title: {a}"},
        {"id": "title", "type": "prompt"},
        {"id": "store_title", "type": "store_field", "field": "title"},
    ]
    doc["edges"] += [
        {"from": "describe", "from_port": "text", "to": "block", "to_port": "items"},
        {"from": "block", "from_port": "text", "to": "title_prompt", "to_port": "a"},
        {"from": "title_prompt", "from_port": "text", "to": "title", "to_port": "prompt"},
        {"from": "title", "from_port": "text", "to": "store_title", "to_port": "value"},
    ]
    from oznach.schemas import Pipeline

    db.set_pipeline(Pipeline.model_validate(doc))

    job = await manager.submit(JobKind.CAPTION, {"scene_id": scene.id, "force": True})
    finished = await manager.wait(job.id)
    assert finished.status is JobStatus.DONE
    assert finished.total > 0
    assert finished.done == finished.total, (finished.done, finished.total)
    # and the media-level branch really was left alone
    assert db.get_media(item.id).title is None
    await manager.shutdown()
    db.close()
