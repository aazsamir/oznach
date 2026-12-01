"""FastAPI application: JSON API + static web UI.

Run with ``oznach serve`` or ``uvicorn oznach.app:create_app --factory``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import shutil
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .db import Database
from .jobs import JobManager
from .llamacpp import LlamaClient, LlamaError
from .runner import GraphRunner
from .schemas import (
    NODE_TYPES,
    CaptionJobRequest,
    ExportRow,
    IngestJobRequest,
    IngestRequest,
    Job,
    JobKind,
    JobStatus,
    MediaDetail,
    MediaItem,
    MediaKind,
    MediaStatus,
    NodeLevel,
    Pipeline,
    PortType,
    SceneDetail,
    Stats,
    Tag,
    TagBulkUpsert,
    TagUpdate,
    TagUpsert,
)

log = logging.getLogger(__name__)
access_log = logging.getLogger("oznach.access")

WEB_DIR = Path(__file__).parent / "web"

# Endpoints that stay reachable without a token: liveness probes and the schema
# are useful to orchestration and to clients that only read the API contract.
PUBLIC_PATHS = {"/api/health", "/api/healthz", "/api/schema.json", "/openapi.json"}


def app_version() -> str:
    try:
        return package_version("oznach")
    except PackageNotFoundError:  # pragma: no cover - running from a source tree
        return "0.1.0"


class JobCreate(BaseModel):
    kind: JobKind
    params: dict[str, Any] = Field(default_factory=dict)


class CaptionRequest(BaseModel):
    """Body for the caption endpoints (one scene, or every scene of a media)."""

    node_ids: list[str] | None = None
    force: bool = False


class PrepareRequest(BaseModel):
    """Targets for scene detection without captioning."""

    scope: str = Field(default="missing_scenes", pattern="^(all|missing_scenes|media_ids)$")
    media_ids: list[int] | None = None
    force: bool = False


class RecaptionRequest(BaseModel):
    """Targets for a dashboard-wide re-caption run."""

    scope: str = Field(default="all", pattern="^(all|missing_captions|media_ids)$")
    media_ids: list[int] | None = None
    force: bool = True
    node_ids: list[str] | None = None


class DeleteRequest(BaseModel):
    """Media ids to forget (files on disk are never touched)."""

    media_ids: list[int] = Field(min_length=1)


def _drop_artifacts(settings: Settings, media_id: int) -> int:
    """Remove the derived files (keyframes, frames, resized images) of a media."""

    removed = 0
    for subdir in ("keyframes", "frames", "images"):
        target = settings.artifacts_dir / subdir / str(media_id)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            removed += 1
    return removed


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
        version=app_version(),
        description="Local-first AI captioning for images and videos.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
            allow_credentials=False,
        )

    @app.middleware("http")
    async def revalidate_ui_assets(request: Request, call_next: Any) -> Any:
        """Make browsers revalidate the bundled UI instead of caching it.

        A locally served app.js that a browser keeps from before an upgrade
        silently talks to a newer API — that is how a UI bug can outlive its
        fix. Revalidation keeps the ETag (a 304 is still cheap).
        """

        response = await call_next(request)
        if request.url.path.endswith((".js", ".css", ".html")) or request.url.path == "/":
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.middleware("http")
    async def request_log(request: Request, call_next: Any) -> Any:
        started = time.monotonic()
        response = await call_next(request)
        if settings.access_log:
            access_log.info(
                "%s %s -> %s (%.1f ms)",
                request.method,
                request.url.path,
                response.status_code,
                (time.monotonic() - started) * 1000,
            )
        return response

    @app.middleware("http")
    async def require_token(request: Request, call_next: Any) -> Any:
        """Bearer-token guard for ``/api/*`` when ``api_token`` is configured."""

        if (
            settings.api_token
            and request.method != "OPTIONS"  # CORS preflight carries no token
            and request.url.path not in PUBLIC_PATHS
        ):
            supplied = _bearer_token(request)
            if not supplied or not secrets.compare_digest(supplied, settings.api_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "missing or invalid API token"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    def get_state(request: Request) -> AppState:
        return request.app.state.oz

    def _bearer_token(request: Request) -> str | None:
        header = request.headers.get("authorization", "")
        scheme, _, value = header.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
        # Convenience for curl/scripts that would rather not build the header.
        return request.headers.get("x-api-token")

    def _check_paths(paths: list[str], state: AppState) -> None:
        for raw in paths:
            path = Path(raw).expanduser()
            if not state.settings.is_path_allowed(path):
                raise HTTPException(
                    status_code=403,
                    detail=f"path not allowed by configuration: {path}",
                )

    # -- health / config ---------------------------------------------------
    @app.get("/api/health")
    def health(state: AppState = Depends(get_state)) -> JSONResponse:
        """Liveness + readiness: checks the database is queryable."""

        payload: dict[str, Any] = {"status": "ok", "version": app.version}
        try:
            state.db.stats()
        except Exception as exc:  # pragma: no cover - only on a broken database
            log.exception("health check failed")
            payload.update({"status": "error", "database": str(exc)})
            return JSONResponse(status_code=503, content=payload)
        return JSONResponse(content=payload)

    @app.get("/api/healthz", include_in_schema=False)
    def health_plain(state: AppState = Depends(get_state)) -> PlainTextResponse:
        """Bare ``ok``/``error`` for ``HEALTHCHECK``-style probes."""

        try:
            state.db.stats()
        except Exception:  # pragma: no cover - only on a broken database
            return PlainTextResponse("error", status_code=503)
        return PlainTextResponse("ok")

    @app.get("/api/config")
    def get_config(state: AppState = Depends(get_state)) -> dict[str, Any]:
        data = state.settings.to_dict()
        for secret in ("llm_api_key", "api_token"):
            if data.get(secret):
                data[secret] = "***"
        return data

    @app.get("/api/schema.json", include_in_schema=False)
    def openapi_schema() -> JSONResponse:
        """The OpenAPI document (same payload as FastAPI's ``/openapi.json``)."""

        return JSONResponse(app.openapi())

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

    @app.get("/api/pipeline/levels")
    def pipeline_levels(state: AppState = Depends(get_state)) -> dict[str, str]:
        """Resolved level of every node, so the editor can label them.

        The level is derived from the wiring on the server; the UI only displays
        it (per run / per media item / per scene) and never recomputes it.
        """

        return {node_id: level.value for node_id, level in state.db.get_pipeline().levels().items()}

    @app.get("/api/pipeline/node-types")
    def node_types() -> dict[str, Any]:
        """Everything the editor needs to draw a node and its side panel.

        The web UI builds its node classes from this response, so a new node
        type only ever has to be added on the Python side.
        """

        return {
            "levels": [level.value for level in NodeLevel],
            "port_types": [port.value for port in PortType],
            "node_types": [spec.model_dump(mode="json") for spec in NODE_TYPES],
        }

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

    @app.get("/api/tags/{tag_id}", response_model=Tag)
    def get_tag(tag_id: int, state: AppState = Depends(get_state)) -> Tag:
        tag = state.db.get_tag(tag_id)
        if tag is None:
            raise HTTPException(status_code=404, detail="tag not found")
        return tag

    @app.put("/api/tags/{tag_id}", response_model=Tag)
    @app.patch("/api/tags/{tag_id}", response_model=Tag)
    def update_tag(tag_id: int, body: TagUpdate, state: AppState = Depends(get_state)) -> Tag:
        if state.db.get_tag(tag_id) is None:
            raise HTTPException(status_code=404, detail="tag not found")
        try:
            tag = state.db.update_tag(tag_id, body)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if tag is None:  # pragma: no cover - deleted mid-request
            raise HTTPException(status_code=404, detail="tag not found")
        return tag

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
        has_captions: bool | None = Query(
            default=None, description="true = at least one caption, false = none yet"
        ),
        has_scenes: bool | None = Query(
            default=None, description="true = scenes detected already, false = not yet"
        ),
        caption_query: str | None = Query(
            default=None, description="text that must appear in one of the captions"
        ),
        tag: list[str] | None = Query(default=None, description="repeatable tag name filter"),
        tag_mode: str = Query(default="all", pattern="^(all|any)$"),
        limit: int = Query(default=100, ge=1, le=10000),
        offset: int = Query(default=0, ge=0),
        state: AppState = Depends(get_state),
    ) -> list[MediaItem]:
        return state.db.list_media(
            status=status,
            kind=kind,
            query=query,
            has_captions=has_captions,
            has_scenes=has_scenes,
            caption_query=caption_query,
            tags=tag,
            tag_mode=tag_mode,
            limit=limit,
            offset=offset,
        )

    @app.post("/api/media/prepare", response_model=Job, status_code=202)
    async def prepare_media_batch(
        body: PrepareRequest, state: AppState = Depends(get_state)
    ) -> Job:
        """Queue scene detection (and keyframes) for a selection, without captioning.

        ``scope`` is ``missing_scenes`` (the default: only media without scenes),
        ``all`` (re-detect everything; combine with ``force``), or an explicit
        ``media_ids`` list. Poll ``GET /api/jobs/{id}``; the finished job's
        ``result`` lists the media and how many scenes each ended up with.
        """

        if body.scope == "media_ids":
            ids = list(dict.fromkeys(body.media_ids or []))
            if not ids:
                raise HTTPException(status_code=422, detail="media_ids is required for this scope")
            missing = [media_id for media_id in ids if state.db.get_media(media_id) is None]
            if missing:
                raise HTTPException(status_code=404, detail=f"media not found: {missing[:5]}")
        elif body.scope == "missing_scenes":
            ids = state.db.media_ids_for(has_scenes=False)
        else:
            ids = state.db.media_ids_for()
        if not ids:
            raise HTTPException(status_code=409, detail="nothing to prepare")
        return await state.jobs.submit(
            JobKind.PREPARE,
            {"media_ids": ids, "force": body.force},
        )

    @app.post("/api/media/recaption", response_model=Job, status_code=202)
    async def recaption_media(body: RecaptionRequest, state: AppState = Depends(get_state)) -> Job:
        """Queue one job that re-captions a whole selection.

        ``scope`` picks the target set on the server: every media item, only
        those with no captions yet, or an explicit ``media_ids`` list — so the
        dashboard does not have to page through thousands of ids. Poll
        ``GET /api/jobs/{id}`` for progress; the job's ``result`` lists the media
        ids and caption counts when it finishes.
        """

        if body.scope == "media_ids":
            ids = list(dict.fromkeys(body.media_ids or []))
            if not ids:
                raise HTTPException(status_code=422, detail="media_ids is required for this scope")
            missing = [media_id for media_id in ids if state.db.get_media(media_id) is None]
            if missing:
                raise HTTPException(status_code=404, detail=f"media not found: {missing[:5]}")
        elif body.scope == "missing_captions":
            ids = state.db.media_ids_for(has_captions=False)
        else:
            ids = state.db.media_ids_for()
        if not ids:
            raise HTTPException(status_code=409, detail="nothing to caption")
        return await state.jobs.submit(
            JobKind.RUN,
            {
                "media_ids": ids,
                "force": body.force,
                "node_ids": body.node_ids,
            },
        )

    @app.post("/api/media/ingest", response_model=list[MediaItem])
    def ingest_media(
        body: IngestRequest,
        response: Response,
        state: AppState = Depends(get_state),
    ) -> list[MediaItem]:
        """Ingest synchronously; files that fail are skipped and reported.

        ``X-Oznach-Skipped`` carries the count (the job variant in
        ``POST /api/ingest`` lists the reasons in ``result.errors``).
        """

        for raw in body.paths:
            path = Path(raw).expanduser()
            if not state.settings.is_path_allowed(path):
                raise HTTPException(
                    status_code=403,
                    detail=f"path not allowed by configuration: {path}",
                )
        runner = GraphRunner(state.db, state.settings)
        try:
            items = runner.ingest(body.paths, recursive=body.recursive, extensions=body.extensions)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if runner.ingest_errors:
            response.headers["X-Oznach-Skipped"] = str(len(runner.ingest_errors))
            for message in runner.ingest_errors:
                log.warning("skipped %s", message)
        return items

    @app.post("/api/ingest", response_model=Job, status_code=202)
    async def ingest_job(body: IngestJobRequest, state: AppState = Depends(get_state)) -> Job:
        """Ingest files or directories in the background.

        Returns a job id immediately: poll ``GET /api/jobs/{id}``. With
        ``caption: true`` the same job detects scenes and captions everything it
        ingested, so one request is enough for "put this in and describe it".
        ``result.media_ids`` lists what was created once the job is done.
        """

        _check_paths(body.paths, state)
        return await state.jobs.submit(
            JobKind.INGEST,
            {
                "paths": body.paths,
                "recursive": body.recursive,
                "extensions": body.extensions,
                "prepare": body.prepare,
                "caption": body.caption,
                "force": body.force,
                "node_ids": body.node_ids,
            },
        )

    @app.post("/api/caption", response_model=Job, status_code=202)
    async def caption_job(body: CaptionJobRequest, state: AppState = Depends(get_state)) -> Job:
        """Caption one file, given a path or an already ingested media id.

        With ``path`` the job also ingests (and prepares) the file, so a single
        call covers a file that oznach has never seen. Poll
        ``GET /api/jobs/{id}``; ``result`` carries the media ids and caption
        counts, and ``GET /api/media/{id}`` returns the captions themselves.
        """

        if body.media_id is not None:
            if state.db.get_media(body.media_id) is None:
                raise HTTPException(status_code=404, detail="media not found")
            return await state.jobs.submit(
                JobKind.CAPTION,
                {
                    "media_id": body.media_id,
                    "force": body.force,
                    "node_ids": body.node_ids,
                },
            )
        assert body.path is not None
        _check_paths([body.path], state)
        return await state.jobs.submit(
            JobKind.INGEST,
            {
                "paths": [body.path],
                "recursive": False,
                "extensions": None,
                "prepare": body.prepare,
                "caption": True,
                "force": body.force,
                "node_ids": body.node_ids,
            },
        )

    @app.get("/api/media/{media_id}", response_model=MediaDetail)
    def get_media(media_id: int, state: AppState = Depends(get_state)) -> MediaDetail:
        detail = state.db.get_media_detail(media_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="media not found")
        return detail

    @app.delete("/api/media/{media_id}")
    def delete_media(media_id: int, state: AppState = Depends(get_state)) -> dict[str, Any]:
        """Forget a media item: database rows and cached frames, never the file.

        The original file is only referenced, never copied, so it stays exactly
        where it is — re-ingesting the path brings the item back (with no
        captions).
        """

        if state.db.get_media(media_id) is None:
            raise HTTPException(status_code=404, detail="media not found")
        state.db.delete_media(media_id)
        removed = _drop_artifacts(state.settings, media_id)
        return {"deleted": True, "artifacts_removed": removed}

    @app.post("/api/media/delete")
    def delete_media_bulk(
        body: DeleteRequest, state: AppState = Depends(get_state)
    ) -> dict[str, Any]:
        """Forget several media items at once (the files are left alone)."""

        ids = list(dict.fromkeys(body.media_ids))
        if not ids:
            raise HTTPException(status_code=422, detail="media_ids is required")
        missing = [media_id for media_id in ids if state.db.get_media(media_id) is None]
        if missing:
            raise HTTPException(status_code=404, detail=f"media not found: {missing[:5]}")
        for media_id in ids:
            state.db.delete_media(media_id)
            _drop_artifacts(state.settings, media_id)
        return {"deleted": len(ids), "media_ids": ids}

    @app.post("/api/media/{media_id}/prepare", response_model=MediaItem)
    async def prepare_media(
        media_id: int,
        force: bool = False,
        state: AppState = Depends(get_state),
    ) -> MediaItem:
        runner = GraphRunner(state.db, state.settings)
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
            outputs=state.db.list_outputs(scene_id=scene_id),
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
        runner = GraphRunner(state.db, state.settings)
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
                "node_ids": body.node_ids,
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
                "node_ids": body.node_ids,
            },
        )

    # -- jobs --------------------------------------------------------------
    @app.post("/api/jobs", response_model=Job)
    async def create_job(body: JobCreate, state: AppState = Depends(get_state)) -> Job:
        paths = body.params.get("paths")
        if isinstance(paths, list):
            _check_paths([str(path) for path in paths], state)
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
