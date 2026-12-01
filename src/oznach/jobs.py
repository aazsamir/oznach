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
from .schemas import Job, JobKind, JobStatus, MediaItem, Scene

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
        # Jobs talk to one local LLM server; running a configurable number at a
        # time keeps the queue (and the progress numbers) honest.
        self._slots = asyncio.Semaphore(max(1, settings.max_concurrent_jobs))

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
        async with self._slots:
            await self._execute(job)

    async def _execute(self, job: Job) -> None:
        job_id = job.id
        self.db.update_job(job_id, status=JobStatus.RUNNING, started=True, error=None)
        self._broadcast({"type": "job_started", "job_id": job_id})
        runner = self._make_runner(job_id)
        try:
            if job.kind is JobKind.INGEST:
                await self._run_ingest(runner, job)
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
            if (options.step_ids is None or step.id in options.step_ids)
            and not runner._is_media_step(step)
        ]
        scenes = self._scenes_for_caption(params)
        items = {scene.media_id: self.db.get_media(scene.media_id) for scene in scenes}
        for media_id, item in items.items():
            if item is None:
                raise ValueError(f"media {media_id} not found")
        media_steps = runner.media_steps(pipeline, options)
        media_ids = list(items) if params.get("scene_id") is None else []
        self.db.update_job(
            job.id, total=len(scenes) * len(steps) + len(media_ids) * len(media_steps)
        )

        # The runner emits caption_step_* events; count the finished ones so
        # GET /api/jobs/{id} (what the UI polls) reports real progress.
        broadcast = runner.on_progress
        watched = {scene.id for scene in scenes}
        errors: list[str] = []

        def on_progress(event: dict[str, Any]) -> None:
            if event.get("scene_id") in watched:
                if event.get("type") == "caption_step_done":
                    self.db.increment_job(job.id, done=1)
                elif event.get("type") == "caption_step_failed":
                    self.db.increment_job(job.id, failed=1)
            if broadcast is not None:
                broadcast(event)

        runner.on_progress = on_progress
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
        if not runner.cancelled and media_steps:
            # Media-wide tag steps: one request per media item, not per scene.
            for media_id in media_ids:
                item = items[media_id]
                try:
                    done_steps = await runner.run_media_tags(item, pipeline, options=options)
                    self.db.increment_job(job.id, done=len(done_steps))
                except Exception as exc:
                    self.db.increment_job(job.id, failed=len(media_steps))
                    errors.append(f"tags: {exc}")
        summary = self._caption_summary(scenes)
        if errors:
            # A broken scene is reported, not fatal: everything else was captioned.
            summary["errors"] = errors[:20]
        self.db.update_job(job.id, result=summary)

    def _caption_summary(self, scenes: list[Scene]) -> dict[str, Any]:
        return {
            "media_ids": sorted({scene.media_id for scene in scenes}),
            "scenes": len(scenes),
            "captions": sum(len(self.db.get_captions(scene.id)) for scene in scenes),
            "tags": sum(len(self.db.get_scene_tags(scene.id)) for scene in scenes),
        }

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

    async def _run_ingest(self, runner: PipelineRunner, job: Job) -> None:
        """Ingest paths, then (optionally) prepare and caption what arrived."""

        params = job.params
        paths = params.get("paths") or []
        recursive = bool(params.get("recursive", False))
        extensions = params.get("extensions")
        self.db.update_job(job.id, total=len(paths))
        items = await asyncio.to_thread(
            runner.ingest, paths, recursive=recursive, extensions=extensions
        )
        skipped = list(runner.ingest_errors)
        for message in skipped:
            self._broadcast({"type": "ingest_error", "job_id": job.id, "error": message})
        self.db.update_job(
            job.id,
            done=len(items),
            total=len(items),
            result={
                "media_ids": [item.id for item in items],
                "media": len(items),
                **({"errors": skipped[:20]} if skipped else {}),
            },
        )
        if skipped and not items:
            raise PipelineError("nothing could be ingested: " + "; ".join(skipped[:5]))
        self._broadcast(
            {
                "type": "ingest_done",
                "job_id": job.id,
                "count": len(items),
                "media_ids": [item.id for item in items],
            }
        )
        if not items or not params.get("prepare", True):
            return
        prepare_errors: list[str] = []
        for item in items:
            if runner.cancelled:
                return
            try:
                await asyncio.to_thread(runner.prepare_media, item.id)
            except Exception as exc:
                # A corrupt or unreadable file is flagged and skipped; the rest
                # of the batch keeps going.
                prepare_errors.append(f"media {item.id}: {exc}")
                self.db.increment_job(job.id, failed=1)
                self._broadcast(
                    {
                        "type": "prepare_error",
                        "job_id": job.id,
                        "media_id": item.id,
                        "error": str(exc),
                    }
                )
        skipped.extend(prepare_errors)
        if not params.get("caption", False):
            summary = self._ingest_summary(items)
            if skipped:
                summary["errors"] = skipped[:20]
            self.db.update_job(job.id, result=summary)
            return
        await self._caption_media_items(runner, job, items, ingest_errors=skipped)

    async def _caption_media_items(
        self,
        runner: PipelineRunner,
        job: Job,
        items: list[MediaItem],
        *,
        ingest_errors: list[str] | None = None,
    ) -> None:
        """Caption every scene of the given media items, one step at a time."""

        params = job.params
        pipeline = self.db.get_pipeline()
        options = RunOptions(
            force=bool(params.get("force", False)), step_ids=params.get("step_ids")
        )
        steps = [
            step
            for step in pipeline.enabled_steps
            if (options.step_ids is None or step.id in options.step_ids)
            and not runner._is_media_step(step)
        ]
        scenes = [scene for item in items for scene in self.db.list_scenes(item.id)]
        media_steps = runner.media_steps(pipeline, options)
        self.db.update_job(
            job.id,
            total=len(scenes) * len(steps) + len(items) * len(media_steps),
            done=0,
        )
        watched = {scene.id for scene in scenes}
        broadcast = runner.on_progress

        def on_progress(event: dict[str, Any]) -> None:
            if event.get("scene_id") in watched:
                if event.get("type") == "caption_step_done":
                    self.db.increment_job(job.id, done=1)
                elif event.get("type") == "caption_step_failed":
                    self.db.increment_job(job.id, failed=1)
            if broadcast is not None:
                broadcast(event)

        runner.on_progress = on_progress
        errors: list[str] = list(ingest_errors or [])
        try:
            for scene in scenes:
                if runner.cancelled:
                    break
                try:
                    await runner.caption_scene(
                        self.db.get_media(scene.media_id), scene, pipeline, options=options
                    )
                except Exception as exc:
                    errors.append(f"scene {scene.idx + 1}: {exc}")
        finally:
            runner.on_progress = broadcast
        if not runner.cancelled and media_steps:
            for item in items:
                try:
                    done_steps = await runner.run_media_tags(item, pipeline, options=options)
                    self.db.increment_job(job.id, done=len(done_steps))
                except Exception as exc:
                    self.db.increment_job(job.id, failed=len(media_steps))
                    errors.append(f"media {item.id} tags: {exc}")
        summary = self._ingest_summary(items)
        if errors:
            summary["errors"] = errors[:20]
        self.db.update_job(job.id, result=summary)

    def _ingest_summary(self, items: list[MediaItem]) -> dict[str, Any]:
        scenes = [scene for item in items for scene in self.db.list_scenes(item.id)]
        return {"media": len(items), **self._caption_summary(scenes)}

    async def _run_prepare(self, runner: PipelineRunner, job: Job) -> None:
        params = job.params
        media_ids = params.get("media_ids")
        force = bool(params.get("force", False))
        if media_ids:
            ids: Iterable[int] = [int(media_id) for media_id in media_ids]
        else:
            ids = self.db.iter_media_ids()
        self.db.update_job(job.id, total=len(media_ids) if media_ids else 0)
        prepared: list[int] = []
        for count, media_id in enumerate(ids, start=1):
            if runner.cancelled:
                break
            try:
                await asyncio.to_thread(runner.prepare_media, int(media_id), force=force)
                prepared.append(int(media_id))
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
        self.db.update_job(
            job.id,
            result={
                "media_ids": prepared,
                "media": len(prepared),
                "scenes": sum(len(self.db.list_scenes(media_id)) for media_id in prepared),
            },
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
        ids = list(ids)
        options = RunOptions(
            force=bool(params.get("force", False)),
            step_ids=params.get("step_ids"),
        )
        total = len(ids)
        errors: list[str] = []
        self.db.update_job(job.id, total=total)
        for index, media_id in enumerate(ids, start=1):
            if runner.cancelled:
                break
            try:
                stats = await runner.run_media(int(media_id), options=options)
                errors.extend(f"media {media_id}: {message}" for message in stats.errors)
                self.db.increment_job(job.id, done=1, failed=1 if stats.failed else 0)
            except Exception as exc:
                errors.append(f"media {media_id}: {exc}")
                self.db.increment_job(job.id, failed=1)
                self._broadcast(
                    {
                        "type": "media_error",
                        "job_id": job.id,
                        "media_id": media_id,
                        "error": str(exc),
                    }
                )
            self._broadcast(
                {
                    "type": "media_progress",
                    "job_id": job.id,
                    "index": index,
                    "total": total,
                    "media_id": media_id,
                }
            )
        scenes = [scene for media_id in ids for scene in self.db.list_scenes(int(media_id))]
        summary = self._caption_summary(scenes)
        if errors:
            summary["errors"] = errors[:20]
        self.db.update_job(job.id, result=summary)
