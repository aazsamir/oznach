"""FastAPI application: JSON API + static web UI.

Run with ``oznach serve`` or ``uvicorn oznach.app:create_app --factory``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .db import Database
from .jobs import JobManager
from .llamacpp import LlamaClient, LlamaError
from .runner import PipelineRunner
from .schemas import (
    ExportRow,
    IngestRequest,
    Job,
    JobKind,
    JobStatus,
    MediaDetail,
    MediaItem,
    MediaKind,
    MediaStatus,
    Pipeline,
    SceneDetail,
    Stats,
    Tag,
    TagBulkUpsert,
    TagUpsert,
)

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"


class JobCreate(BaseModel):
    kind: JobKind
    params: dict[str, Any] = Field(default_factory=dict)


class CaptionRequest(BaseModel):
    """Body for the caption endpoints (one scene, or every scene of a media)."""

    step_ids: list[str] | None = None
    force: bool = False


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.resolved_db_path)
        self.jobs = JobManager(self.db, settings)
        self.llama = LlamaClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
            retry_backoff=settings.retry_backoff,
        )

    async def close(self) -> None:
        await self.jobs.shutdown()
        await self.llama.close()
        self.db.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    settings.ensure_dirs()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = AppState(settings)
        app.state.oz = state
        state.db.recover_interrupted_jobs()
        try:
            yield
        finally:
            await state.close()

    app = FastAPI(
        title="oznach",
        version="0.1.0",
        description="Local-first AI captioning for images and videos.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_state(request: Request) -> AppState:
        return request.app.state.oz

    # -- health / config ---------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": app.version}

    @app.get("/api/config")
    def get_config(state: AppState = Depends(get_state)) -> dict[str, Any]:
        data = state.settings.to_dict()
        data.pop("llm_api_key", None)
        return data

    @app.get("/api/stats", response_model=Stats)
    def get_stats(state: AppState = Depends(get_state)) -> Stats:
        return state.db.stats()

    @app.get("/api/models")
    async def list_models(state: AppState = Depends(get_state)) -> dict[str, Any]:
        try:
            models = await state.llama.list_models()
        except LlamaError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "models": [
                {
                    "id": model.id,
                    "created": model.created,
                    "owned_by": model.owned_by,
                    "modalities": model.modalities,
                    "output_modalities": model.output_modalities,
                }
                for model in models
            ]
        }

    # -- pipeline ----------------------------------------------------------
    @app.get("/api/pipeline", response_model=Pipeline)
    def get_pipeline(state: AppState = Depends(get_state)) -> Pipeline:
        return state.db.get_pipeline()

    @app.put("/api/pipeline", response_model=Pipeline)
    def put_pipeline(
        pipeline: Pipeline = Body(...), state: AppState = Depends(get_state)
    ) -> Pipeline:
        state.db.set_pipeline(pipeline)
        return pipeline

    @app.post("/api/pipeline/reset", response_model=Pipeline)
    def reset_pipeline(state: AppState = Depends(get_state)) -> Pipeline:
        return state.db.reset_pipeline()

    @app.get("/api/pipeline/schema")
    def pipeline_schema() -> dict[str, Any]:
        return Pipeline.model_json_schema()

    # -- tags --------------------------------------------------------------
    @app.get("/api/tags", response_model=list[Tag])
    def list_tags(
        query: str | None = None,
        enabled_only: bool = False,
        limit: int = Query(default=1000, ge=1, le=10000),
        state: AppState = Depends(get_state),
    ) -> list[Tag]:
        return state.db.list_tags(query=query, enabled_only=enabled_only, limit=limit)

    @app.post("/api/tags", response_model=list[Tag])
    def bulk_upsert_tags(body: TagBulkUpsert, state: AppState = Depends(get_state)) -> list[Tag]:
        state.db.upsert_tags(body.tags, replace=body.replace)
        return state.db.list_tags(limit=10000)

    @app.post("/api/tags/one", response_model=Tag)
    def upsert_one_tag(body: TagUpsert, state: AppState = Depends(get_state)) -> Tag:
        return state.db.upsert_tag(body)

    @app.delete("/api/tags/{tag_id}")
    def delete_tag(tag_id: int, state: AppState = Depends(get_state)) -> dict[str, bool]:
        if not state.db.delete_tag(tag_id):
            raise HTTPException(status_code=404, detail="tag not found")
        return {"deleted": True}

    # -- media -------------------------------------------------------------
    @app.get("/api/media", response_model=list[MediaItem])
    def list_media(
        status: MediaStatus | None = None,
        kind: MediaKind | None = None,
        query: str | None = None,
        limit: int = Query(default=100, ge=1, le=10000),
        offset: int = Query(default=0, ge=0),
        state: AppState = Depends(get_state),
    ) -> list[MediaItem]:
        return state.db.list_media(
            status=status, kind=kind, query=query, limit=limit, offset=offset
        )

    @app.post("/api/media/ingest", response_model=list[MediaItem])
    def ingest_media(body: IngestRequest, state: AppState = Depends(get_state)) -> list[MediaItem]:
        for raw in body.paths:
            path = Path(raw).expanduser()
            if not state.settings.is_path_allowed(path):
                raise HTTPException(
                    status_code=403,
                    detail=f"path not allowed by configuration: {path}",
                )
        runner = PipelineRunner(state.db, state.settings)
        try:
            return runner.ingest(body.paths, recursive=body.recursive, extensions=body.extensions)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/media/{media_id}", response_model=MediaDetail)
    def get_media(media_id: int, state: AppState = Depends(get_state)) -> MediaDetail:
        detail = state.db.get_media_detail(media_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="media not found")
        return detail

    @app.delete("/api/media/{media_id}")
    def delete_media(media_id: int, state: AppState = Depends(get_state)) -> dict[str, bool]:
        if not state.db.delete_media(media_id):
            raise HTTPException(status_code=404, detail="media not found")
        return {"deleted": True}

    @app.post("/api/media/{media_id}/prepare", response_model=MediaItem)
    async def prepare_media(
        media_id: int,
        force: bool = False,
        state: AppState = Depends(get_state),
    ) -> MediaItem:
        runner = PipelineRunner(state.db, state.settings)
        try:
            return await asyncio.to_thread(runner.prepare_media, media_id, force=force)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/media/{media_id}/thumbnail")
    def media_thumbnail(media_id: int, state: AppState = Depends(get_state)) -> FileResponse:
        item = state.db.get_media(media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="media not found")
        if item.kind is MediaKind.IMAGE:
            path = Path(item.path)
        else:
            scenes = state.db.list_scenes(media_id)
            keyframe = next((s.keyframe for s in scenes if s.keyframe), None)
            path = Path(keyframe) if keyframe else Path(item.path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="thumbnail not available")
        return FileResponse(path)

    @app.get("/api/media/{media_id}/file")
    def media_file(media_id: int, state: AppState = Depends(get_state)) -> FileResponse:
        item = state.db.get_media(media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="media not found")
        path = Path(item.path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="file missing on disk")
        return FileResponse(path)

    # -- scenes ------------------------------------------------------------
    @app.get("/api/scenes/{scene_id}", response_model=SceneDetail)
    def get_scene(scene_id: int, state: AppState = Depends(get_state)) -> SceneDetail:
        scene = state.db.get_scene(scene_id)
        if scene is None:
            raise HTTPException(status_code=404, detail="scene not found")
        return SceneDetail(
            **scene.model_dump(),
            captions=state.db.get_captions(scene_id),
            tags=state.db.get_scene_tags(scene_id),
        )

    @app.get("/api/scenes/{scene_id}/keyframe")
    def scene_keyframe(scene_id: int, state: AppState = Depends(get_state)) -> FileResponse:
        scene = state.db.get_scene(scene_id)
        if scene is None or not scene.keyframe:
            raise HTTPException(status_code=404, detail="keyframe not available")
        path = Path(scene.keyframe)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="keyframe file missing")
        return FileResponse(path)

    @app.get("/api/scenes/{scene_id}/frame")
    async def scene_frame(
        scene_id: int,
        position: float = Query(default=0.5, ge=0.0, le=1.0),
        state: AppState = Depends(get_state),
    ) -> FileResponse:
        scene = state.db.get_scene(scene_id)
        if scene is None:
            raise HTTPException(status_code=404, detail="scene not found")
        item = state.db.get_media(scene.media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="media not found")
        if item.kind is MediaKind.IMAGE:
            return FileResponse(item.path)
        runner = PipelineRunner(state.db, state.settings)
        try:
            frame = await asyncio.to_thread(runner.frame_for_position, item, scene, position, None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(frame)

    @app.post("/api/scenes/{scene_id}/caption", response_model=Job, status_code=202)
    async def caption_scene(
        scene_id: int,
        body: CaptionRequest | None = None,
        state: AppState = Depends(get_state),
    ) -> Job:
        """Queue captioning for one scene and return the job immediately.

        Captioning talks to a local LLM and can take minutes, so the work runs
        as a background job: poll ``GET /api/jobs/{id}`` for ``done``/``total``
        (one unit per pipeline step) and ``GET /api/scenes/{id}`` for the result.
        """

        body = body or CaptionRequest()
        scene = state.db.get_scene(scene_id)
        if scene is None:
            raise HTTPException(status_code=404, detail="scene not found")
        if state.db.get_media(scene.media_id) is None:
            raise HTTPException(status_code=404, detail="media not found")
        return await state.jobs.submit(
            JobKind.CAPTION,
            {
                "scene_id": scene_id,
                "force": body.force,
                "step_ids": body.step_ids,
            },
        )

    @app.post("/api/media/{media_id}/caption", response_model=Job, status_code=202)
    async def caption_media(
        media_id: int,
        body: CaptionRequest | None = None,
        state: AppState = Depends(get_state),
    ) -> Job:
        """Queue captioning for every scene of a media item, one at a time.

        Returns 202 with the job; poll ``GET /api/jobs/{id}`` for progress
        (one unit per step per scene).
        """

        body = body or CaptionRequest()
        if state.db.get_media(media_id) is None:
            raise HTTPException(status_code=404, detail="media not found")
        return await state.jobs.submit(
            JobKind.CAPTION,
            {
                "media_id": media_id,
                "force": body.force,
                "step_ids": body.step_ids,
            },
        )

    # -- jobs --------------------------------------------------------------
    @app.post("/api/jobs", response_model=Job)
    async def create_job(body: JobCreate, state: AppState = Depends(get_state)) -> Job:
        return await state.jobs.submit(body.kind, body.params)

    @app.get("/api/jobs", response_model=list[Job])
    def list_jobs(
        limit: int = Query(default=50, ge=1, le=500),
        status: str | None = None,
        state: AppState = Depends(get_state),
    ) -> list[Job]:
        parsed = JobStatus(status) if status else None
        return state.db.list_jobs(limit=limit, status=parsed)

    @app.get("/api/jobs/{job_id}", response_model=Job)
    def get_job(job_id: int, state: AppState = Depends(get_state)) -> Job:
        job = state.db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/api/jobs/{job_id}/cancel", response_model=Job)
    async def cancel_job(job_id: int, state: AppState = Depends(get_state)) -> Job:
        job = state.db.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        await state.jobs.cancel(job_id)
        refreshed = state.db.get_job(job_id)
        assert refreshed is not None
        return refreshed

    @app.get("/api/jobs/events/stream")
    async def job_events(
        request: Request, state: AppState = Depends(get_state)
    ) -> StreamingResponse:
        queue = state.jobs.subscribe()

        async def generator() -> AsyncIterator[bytes]:
            try:
                yield b": connected\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    payload = json.dumps(event, default=str)
                    yield f"data: {payload}\n\n".encode()
            finally:
                state.jobs.unsubscribe(queue)

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # -- export ------------------------------------------------------------
    @app.get("/api/export/schema")
    def export_schema() -> dict[str, Any]:
        return ExportRow.model_json_schema()

    @app.get("/api/export")
    def export(
        format: str = Query(default="jsonl", pattern="^(jsonl|json)$"),
        media_ids: str | None = None,
        state: AppState = Depends(get_state),
    ) -> StreamingResponse:
        ids = [int(part) for part in media_ids.split(",") if part.strip()] if media_ids else None
        rows = state.db.iter_export_rows(ids)
        if format == "json":
            payload = json.dumps(list(rows), indent=2, default=str)
            return StreamingResponse(
                iter([payload.encode()]),
                media_type="application/json",
                headers={"Content-Disposition": "attachment; filename=oznach-export.json"},
            )

        def lines() -> AsyncIterator[bytes]:
            for row in rows:
                yield (json.dumps(row, default=str) + "\n").encode()

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": "attachment; filename=oznach-export.jsonl"},
        )

    # -- web UI ------------------------------------------------------------
    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


def __getattr__(name: str) -> Any:
    """Lazily build the default app so importing the module has no side effects.

    ``uvicorn oznach.app:app`` triggers this; ``create_app(settings)`` is used
    by tests and the CLI.
    """

    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
