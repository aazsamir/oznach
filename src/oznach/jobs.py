"""Background job execution.

Long runs happen in asyncio tasks owned by :class:`JobManager`. Job state lives
in SQLite so it survives restarts; the manager additionally fans events out to
any number of subscribers (used by the web UI's SSE endpoint).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Iterable
from itertools import islice
from typing import Any

from .config import Settings
from .db import Database
from .runner import PipelineError, PipelineRunner, RunOptions
from .schemas import Job, JobKind, JobStatus, Scene

log = logging.getLogger(__name__)


class JobManager:
    """Owns running jobs and broadcasts progress events."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        *,
        runner_factory: type[PipelineRunner] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.runner_factory = runner_factory or PipelineRunner
        self._tasks: dict[int, asyncio.Task[Any]] = {}
        self._runners: dict[int, PipelineRunner] = {}
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._lock = asyncio.Lock()

    # -- subscriptions -----------------------------------------------------
    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def _broadcast(self, event: dict[str, Any]) -> None:
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # A slow consumer: drop it rather than stall the pipeline.
                self._subscribers.discard(queue)

    # -- submission --------------------------------------------------------
    async def submit(self, kind: JobKind, params: dict[str, Any]) -> Job:
        job = self.db.create_job(kind, params)
        async with self._lock:
            task = asyncio.create_task(self._run(job.id), name=f"oznach-job-{job.id}")
            self._tasks[job.id] = task
        task.add_done_callback(lambda _t, jid=job.id: self._tasks.pop(jid, None))
        self._broadcast({"type": "job_queued", "job": job.model_dump(mode="json")})
        return job

    async def cancel(self, job_id: int) -> bool:
        ok = self.db.request_cancel(job_id)
        runner = self._runners.get(job_id)
        if runner is not None:
            runner.cancel()
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            # Give the runner a moment to notice the cancel flag, then stop it.
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()
        return ok

    async def shutdown(self) -> None:
        for runner in list(self._runners.values()):
            runner.cancel()
        tasks = [task for task in self._tasks.values() if not task.done()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def wait(self, job_id: int) -> Job | None:
        task = self._tasks.get(job_id)
        if task is not None:
            with contextlib.suppress(Exception):
                await task
        return self.db.get_job(job_id)

    @property
    def running(self) -> Iterable[int]:
        return [job_id for job_id, task in self._tasks.items() if not task.done()]

    # -- execution ---------------------------------------------------------
    def _make_runner(self, job_id: int) -> PipelineRunner:
        def on_progress(event: dict[str, Any]) -> None:
            event = {**event, "job_id": job_id}
            self._broadcast(event)

        runner = self.runner_factory(self.db, self.settings, on_progress=on_progress)
        self._runners[job_id] = runner
        return runner

    async def _run(self, job_id: int) -> None:
        job = self.db.get_job(job_id)
        if job is None:
            return
        self.db.update_job(job_id, status=JobStatus.RUNNING, started=True, error=None)
        self._broadcast({"type": "job_started", "job_id": job_id})
        runner = self._make_runner(job_id)
        try:
            if job.kind is JobKind.INGEST:
                await asyncio.to_thread(self._run_ingest, runner, job)
            elif job.kind is JobKind.PREPARE:
                await self._run_prepare(runner, job)
            elif job.kind is JobKind.RUN:
                await self._run_pipeline(runner, job)
            elif job.kind is JobKind.CAPTION:
                await self._run_caption(runner, job)
            else:  # pragma: no cover - defensive
                raise ValueError(f"unknown job kind {job.kind}")
            final = self.db.get_job(job_id)
            if final and final.cancel_requested:
                self.db.update_job(job_id, status=JobStatus.CANCELLED, finished=True)
            else:
                self.db.update_job(job_id, status=JobStatus.DONE, finished=True)
        except asyncio.CancelledError:
            self.db.update_job(job_id, status=JobStatus.CANCELLED, finished=True, error="cancelled")
            raise
        except Exception as exc:  # pragma: no cover - exercised via API tests
            log.exception("job %s failed", job_id)
            self.db.update_job(job_id, status=JobStatus.FAILED, finished=True, error=str(exc))
        finally:
            self._runners.pop(job_id, None)
            final = self.db.get_job(job_id)
            if final is not None:
                self._broadcast(
                    {
                        "type": "job_finished",
                        "job": final.model_dump(mode="json"),
                    }
                )

    async def _run_caption(self, runner: PipelineRunner, job: Job) -> None:
        """Caption one scene, or every scene of a media item, one at a time.

        ``total``/``done``/``failed`` track pipeline steps, so a media-wide run
        reports progress across ``scenes * steps`` units.
        """

        params = job.params
        pipeline = self.db.get_pipeline()
        options = RunOptions(
            force=bool(params.get("force", False)),
            step_ids=params.get("step_ids"),
        )
        steps = [
            step
            for step in pipeline.enabled_steps
            if options.step_ids is None or step.id in options.step_ids
        ]
        scenes = self._scenes_for_caption(params)
        items = {
            scene.media_id: self.db.get_media(scene.media_id) for scene in scenes
        }
        for media_id, item in items.items():
            if item is None:
                raise ValueError(f"media {media_id} not found")
        self.db.update_job(job.id, total=len(scenes) * len(steps))

        # The runner emits caption_step_* events; count the finished ones so
        # GET /api/jobs/{id} (what the UI polls) reports real progress.
        broadcast = runner.on_progress
        watched = {scene.id for scene in scenes}

        def on_progress(event: dict[str, Any]) -> None:
            if event.get("scene_id") in watched:
                if event.get("type") == "caption_step_done":
                    self.db.increment_job(job.id, done=1)
                elif event.get("type") == "caption_step_failed":
                    self.db.increment_job(job.id, failed=1)
            if broadcast is not None:
                broadcast(event)

        runner.on_progress = on_progress
        errors: list[str] = []
        try:
            for scene in scenes:
                if runner.cancelled:
                    break
                try:
                    await runner.caption_scene(
                        items[scene.media_id], scene, pipeline, options=options
                    )
                except Exception as exc:
                    # One bad scene must not stop the rest of the media item.
                    errors.append(f"scene {scene.idx + 1}: {exc}")
        finally:
            runner.on_progress = broadcast
        if errors:
            raise PipelineError("; ".join(errors))

    def _scenes_for_caption(self, params: dict[str, Any]) -> list[Scene]:
        if params.get("scene_id") is not None:
            scene_id = int(params["scene_id"])
            scene = self.db.get_scene(scene_id)
            if scene is None:
                raise ValueError(f"scene {scene_id} not found")
            return [scene]
        media_id = int(params.get("media_id") or 0)
        if self.db.get_media(media_id) is None:
            raise ValueError(f"media {media_id} not found")
        return self.db.list_scenes(media_id)

    def _run_ingest(self, runner: PipelineRunner, job: Job) -> None:
        params = job.params
        paths = params.get("paths") or []
        recursive = bool(params.get("recursive", False))
        extensions = params.get("extensions")
        self.db.update_job(job.id, total=len(paths))
        items = runner.ingest(paths, recursive=recursive, extensions=extensions)
        self.db.update_job(job.id, done=len(items), total=len(items))
        self._broadcast(
            {
                "type": "ingest_done",
                "job_id": job.id,
                "count": len(items),
            }
        )

    async def _run_prepare(self, runner: PipelineRunner, job: Job) -> None:
        params = job.params
        media_ids = params.get("media_ids")
        force = bool(params.get("force", False))
        if media_ids:
            ids: Iterable[int] = [int(media_id) for media_id in media_ids]
        else:
            ids = self.db.iter_media_ids()
        self.db.update_job(job.id, total=len(media_ids) if media_ids else 0)
        for count, media_id in enumerate(ids, start=1):
            if runner.cancelled:
                break
            try:
                await asyncio.to_thread(runner.prepare_media, int(media_id), force=force)
                self.db.increment_job(job.id, done=1)
            except Exception as exc:
                self.db.increment_job(job.id, failed=1)
                self._broadcast(
                    {
                        "type": "prepare_error",
                        "job_id": job.id,
                        "media_id": media_id,
                        "error": str(exc),
                    }
                )
            if not media_ids:
                self.db.update_job(job.id, total=count)
            self._broadcast(
                {
                    "type": "prepare_progress",
                    "job_id": job.id,
                    "media_id": media_id,
                }
            )

    async def _run_pipeline(self, runner: PipelineRunner, job: Job) -> None:
        params = job.params
        media_ids = params.get("media_ids")
        if media_ids:
            ids: Iterable[int] = [int(media_id) for media_id in media_ids]
        else:
            ids = self.db.iter_media_ids()
        if params.get("limit"):
            ids = islice(ids, int(params["limit"]))
        options = RunOptions(
            force=bool(params.get("force", False)),
            step_ids=params.get("step_ids"),
        )
        total = len(media_ids) if media_ids else 0
        self.db.update_job(job.id, total=total)
        for index, media_id in enumerate(ids, start=1):
            if runner.cancelled:
                break
            try:
                stats = await runner.run_media(int(media_id), options=options)
                self.db.increment_job(job.id, done=1, failed=1 if stats.failed else 0)
            except Exception as exc:
                self.db.increment_job(job.id, failed=1)
                self._broadcast(
                    {
                        "type": "media_error",
                        "job_id": job.id,
                        "media_id": media_id,
                        "error": str(exc),
                    }
                )
            if not media_ids:
                self.db.update_job(job.id, total=index)
            self._broadcast(
                {
                    "type": "media_progress",
                    "job_id": job.id,
                    "index": index,
                    "total": total,
                    "media_id": media_id,
                }
            )
