"""Command line interface for oznach."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import Settings, write_config
from .db import Database
from .llamacpp import LlamaClient, LlamaError
from .runner import GraphRunner, RunOptions
from .schemas import (
    MediaKind,
    MediaStatus,
    Pipeline,
    TagUpsert,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _settings(args: argparse.Namespace) -> Settings:
    base = Settings.load(getattr(args, "config", None))
    overrides: dict[str, Any] = {}
    if getattr(args, "db", None):
        overrides["db_path"] = Path(args.db)
    if getattr(args, "data_dir", None):
        overrides["data_dir"] = Path(args.data_dir)
    if getattr(args, "base_url", None):
        overrides["llm_base_url"] = args.base_url
    if getattr(args, "image_model", None):
        overrides["image_model"] = args.image_model
    if getattr(args, "video_model", None):
        overrides["video_model"] = args.video_model
    if getattr(args, "text_model", None):
        overrides["text_model"] = args.text_model
    if getattr(args, "concurrency", None):
        overrides["concurrency"] = args.concurrency
    if not overrides:
        return base
    from dataclasses import replace

    return replace(base, **overrides)


def _db(args: argparse.Namespace) -> Database:
    settings = _settings(args)
    settings.ensure_dirs()
    return Database(settings.resolved_db_path)


def _print(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return
    if isinstance(data, list):
        if not data:
            print("(empty)")
            return
        for row in data:
            if isinstance(row, dict):
                print("  ".join(f"{key}={value}" for key, value in row.items()))
            else:
                print(row)
        return
    if isinstance(data, dict):
        for key, value in data.items():
            print(f"{key}: {value}")
        return
    print(data)


def _nodes(args: argparse.Namespace) -> list[str] | None:
    raw = getattr(args, "nodes", None)
    if not raw:
        return None
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _media_ids(args: argparse.Namespace) -> list[int] | None:
    ids = getattr(args, "media_ids", None)
    if ids:
        return [int(part) for part in str(ids).split(",") if part.strip()]
    return None


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_config(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if args.action == "init":
        target = Path(args.out) if args.out else settings.config_path
        write_config(settings, target)
        print(f"wrote {target}")
        return 0
    _print(settings.to_dict(), args.json)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    settings = _settings(args)

    async def run() -> list[dict[str, Any]]:
        client = LlamaClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.request_timeout,
        )
        try:
            models = await client.list_models()
        finally:
            await client.close()
        return [
            {
                "id": model.id,
                "owned_by": model.owned_by,
                "modalities": model.modalities,
            }
            for model in models
        ]

    try:
        models = asyncio.run(run())
    except LlamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print(models, args.json)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    runner = GraphRunner(db, settings)
    try:
        items = runner.ingest(args.paths, recursive=args.recursive, extensions=args.ext)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    _print(
        [
            {
                "id": item.id,
                "kind": item.kind.value,
                "path": item.path,
                "duration": item.duration,
            }
            for item in items
        ],
        args.json,
    )
    for message in runner.ingest_errors:
        print(f"skipped {message}", file=sys.stderr)
    print(f"ingested {len(items)} media file(s)", file=sys.stderr)
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    runner = GraphRunner(db, settings)
    ids = _media_ids(args)
    if not ids:
        ids = [item.id for item in db.list_media(limit=1_000_000)]
    failures = 0
    try:
        for media_id in ids:
            try:
                item = runner.prepare_media(media_id, force=args.force)
                print(f"media {item.id}: {item.scene_count} scene(s) [{item.status.value}]")
            except Exception as exc:
                failures += 1
                print(f"media {media_id}: error: {exc}", file=sys.stderr)
    finally:
        db.close()
    return 1 if failures else 0


def cmd_run(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)

    async def run() -> dict[str, Any]:
        client = LlamaClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
            retry_backoff=settings.retry_backoff,
        )
        runner = GraphRunner(db, settings, client=client)
        try:
            stats = await runner.run(
                _media_ids(args),
                options=RunOptions(
                    force=args.force,
                    node_ids=_nodes(args),
                    limit=args.limit,
                    concurrency=args.concurrency,
                ),
            )
        finally:
            await client.close()
        return {
            "media": stats.media,
            "scenes": stats.scenes,
            "nodes": stats.nodes,
            "cached": stats.cached,
            "failed": stats.failed,
            "errors": stats.errors,
        }

    try:
        result = asyncio.run(run())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    _print(result, args.json)
    return 0 if result["failed"] == 0 else 1


def cmd_caption_scene(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)

    async def run() -> dict[str, Any]:
        client = LlamaClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.request_timeout,
        )
        runner = GraphRunner(db, settings, client=client)
        try:
            scene = db.get_scene(args.scene_id)
            if scene is None:
                raise SystemExit(f"scene {args.scene_id} not found")
            item = db.get_media(scene.media_id)
            if item is None:
                raise SystemExit(f"media {scene.media_id} not found")
            await runner.run_scene(
                item,
                scene,
                db.get_pipeline(),
                options=RunOptions(force=args.force, node_ids=_nodes(args)),
            )
        finally:
            await client.close()
        outputs = db.list_outputs(scene_id=args.scene_id)
        tags = db.get_scene_tags(args.scene_id)
        return {
            "scene_id": args.scene_id,
            "outputs": [
                {"node_id": o.node_id, "kind": o.kind.value, "text": o.text} for o in outputs
            ],
            "tags": [t.tag.name for t in tags],
        }

    try:
        result = asyncio.run(run())
    except SystemExit as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    _print(result, args.json)
    return 0


def _load_pipeline_file(path: Path) -> Pipeline:
    """Load a graph file, converting a pre-graph (``steps``) pipeline."""

    import json as _json

    from .migrate import graph_from_legacy_pipeline, is_legacy

    data = _json.loads(path.read_text("utf-8"))
    if is_legacy(data):
        return graph_from_legacy_pipeline(data)
    return Pipeline.model_validate(data)


def cmd_pipeline(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        if args.action == "show":
            _print(db.get_pipeline().model_dump(mode="json", by_alias=True), True)
        elif args.action == "export":
            target = Path(args.out)
            target.write_text(
                db.get_pipeline().model_dump_json(indent=2, by_alias=True) + "\n",
                encoding="utf-8",
            )
            print(f"wrote {target}")
        elif args.action == "import":
            pipeline = _load_pipeline_file(Path(args.file))
            db.set_pipeline(pipeline)
            print(
                f"imported pipeline {pipeline.name!r} with "
                f"{len(pipeline.nodes)} nodes and {len(pipeline.edges)} edges"
            )
        elif args.action == "reset":
            db.reset_pipeline()
            print("pipeline reset to defaults")
        elif args.action == "validate":
            pipeline = _load_pipeline_file(Path(args.file))
            _print(
                {
                    "name": pipeline.name,
                    "nodes": [node.id for node in pipeline.nodes],
                    "levels": {key: value.value for key, value in pipeline.levels().items()},
                    "valid": True,
                },
                args.json,
            )
    finally:
        db.close()
    return 0


def cmd_tags(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        if args.action == "list":
            tags = db.list_tags(query=args.query, enabled_only=args.enabled_only, limit=args.limit)
            _print(
                [
                    {
                        "id": tag.id,
                        "name": tag.name,
                        "category": tag.category,
                        "enabled": tag.enabled,
                    }
                    for tag in tags
                ],
                args.json,
            )
        elif args.action == "export":
            tags = db.list_tags(limit=100000)
            payload = [
                {
                    "name": tag.name,
                    "category": tag.category,
                    "description": tag.description,
                    "enabled": tag.enabled,
                }
                for tag in tags
            ]
            target = Path(args.out)
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {len(payload)} tags to {target}")
        elif args.action == "import":
            raw = json.loads(Path(args.file).read_text("utf-8"))
            entries = raw.get("tags", raw) if isinstance(raw, dict) else raw
            upserts = [TagUpsert.model_validate(entry) for entry in entries]
            count = db.upsert_tags(upserts, replace=args.replace)
            print(f"imported {count} tags")
        elif args.action == "add":
            name = args.name or args.target
            if not name:
                print("error: tag name required", file=sys.stderr)
                return 1
            tag = db.upsert_tag(
                TagUpsert(
                    name=name,
                    category=args.category,
                    description=args.description,
                )
            )
            _print({"id": tag.id, "name": tag.name}, args.json)
        elif args.action == "delete":
            tag_id = args.tag_id or (int(args.target) if args.target else None)
            if tag_id is None or not db.delete_tag(tag_id):
                print(f"error: tag {tag_id} not found", file=sys.stderr)
                return 1
            print(f"deleted tag {tag_id}")
    finally:
        db.close()
    return 0


def cmd_media(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        if args.action == "list":
            items = db.list_media(
                status=MediaStatus(args.status) if args.status else None,
                kind=MediaKind(args.kind) if args.kind else None,
                query=args.query,
                limit=args.limit,
                offset=args.offset,
            )
            _print(
                [
                    {
                        "id": item.id,
                        "kind": item.kind.value,
                        "status": item.status.value,
                        "scenes": item.scene_count,
                        "captions": item.caption_count,
                        "path": item.path,
                    }
                    for item in items
                ],
                args.json,
            )
        elif args.action == "show":
            media_id = args.media_id or (int(args.target) if args.target else None)
            detail = db.get_media_detail(media_id) if media_id else None
            if detail is None:
                print(f"error: media {media_id} not found", file=sys.stderr)
                return 1
            _print(detail.model_dump(mode="json"), True)
        elif args.action == "delete":
            media_id = args.media_id or (int(args.target) if args.target else None)
            if media_id is None or not db.delete_media(media_id):
                print(f"error: media {media_id} not found", file=sys.stderr)
                return 1
            print(f"deleted media {media_id}")
    finally:
        db.close()
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .schemas import ExportRow

    if getattr(args, "schema", False):
        print(json.dumps(ExportRow.model_json_schema(), indent=2))
        return 0
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        rows = db.iter_export_rows(_media_ids(args))
        out = Path(args.out) if args.out else None
        handle = out.open("w", encoding="utf-8") if out else sys.stdout
        count = 0
        try:
            if args.format == "json":
                handle.write("[\n")
                first = True
                for row in rows:
                    if not first:
                        handle.write(",\n")
                    handle.write(json.dumps(row, default=str))
                    first = False
                    count += 1
                handle.write("\n]\n")
            else:
                for row in rows:
                    handle.write(json.dumps(row, default=str) + "\n")
                    count += 1
        finally:
            if out:
                handle.close()
        print(f"exported {count} media item(s)", file=sys.stderr)
    finally:
        db.close()
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        if args.action == "list":
            _print(
                [
                    {
                        "id": job.id,
                        "kind": job.kind.value,
                        "status": job.status.value,
                        "done": job.done,
                        "failed": job.failed,
                        "total": job.total,
                    }
                    for job in db.list_jobs(limit=args.limit)
                ],
                args.json,
            )
        elif args.action == "show":
            job_id = args.job_id or (int(args.target) if args.target else None)
            job = db.get_job(job_id) if job_id else None
            if job is None:
                print(f"error: job {job_id} not found", file=sys.stderr)
                return 1
            _print(job.model_dump(mode="json"), True)
        elif args.action == "cancel":
            job_id = args.job_id or (int(args.target) if args.target else None)
            if job_id is None or not db.request_cancel(job_id):
                print(f"error: job {job_id} is not running", file=sys.stderr)
                return 1
            print(f"cancel requested for job {job_id}")
    finally:
        db.close()
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    db = Database(settings.resolved_db_path)
    try:
        _print(db.stats().model_dump(), args.json)
    finally:
        db.close()
    return 0


def _env_overrides(args: argparse.Namespace) -> dict[str, str]:
    """The CLI flags, as ``OZNACH_*`` variables.

    The reloader starts the app in a *child* process, so settings cannot be
    handed over as an object: they travel through the environment (which is the
    highest-precedence source anyway).
    """

    pairs = {
        "db_path": getattr(args, "db", None),
        "data_dir": getattr(args, "data_dir", None),
        "llm_base_url": getattr(args, "base_url", None),
        "image_model": getattr(args, "image_model", None),
        "video_model": getattr(args, "video_model", None),
        "text_model": getattr(args, "text_model", None),
        "concurrency": getattr(args, "concurrency", None),
        "host": getattr(args, "host", None),
        "port": getattr(args, "port", None),
        "log_level": getattr(args, "log_level", None),
        "access_log": getattr(args, "access_log", None),
    }
    return {
        f"OZNACH_{key.upper()}": str(value)
        for key, value in pairs.items()
        if value is not None
    }


def cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings(args)
    settings.ensure_dirs()
    import uvicorn

    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log_level = (args.log_level or settings.log_level).lower()
    access_log_enabled = settings.access_log if args.access_log is None else args.access_log
    host = args.host or settings.host
    port = args.port or settings.port
    log.info(
        "serving on http://%s:%s (auth=%s, jobs=%d%s)",
        host,
        port,
        "token" if settings.auth_enabled else "off",
        settings.max_concurrent_jobs,
        ", reload" if args.reload else "",
    )
    common = {
        "host": host,
        "port": port,
        "log_level": log_level,
        "access_log": access_log_enabled,
        # The job manager and SQLite live in this process: keep one worker.
        "workers": 1,
        # `/api/jobs/events/stream` is a long-lived SSE response; without a cap
        # a browser tab keeps it open and uvicorn waits for it forever, which
        # makes Ctrl-C and the reloader hang on "Waiting for connections".
        "timeout_graceful_shutdown": 3,
    }
    if args.reload:
        # A reload needs an import string: uvicorn re-imports the module in a
        # fresh process, and `oznach.app.__getattr__` rebuilds the app from the
        # environment we just wrote.
        os.environ.update(_env_overrides(args))
        uvicorn.run(
            "oznach.app:app",
            reload=True,
            reload_dirs=[str(Path(__file__).parent)],
            reload_includes=["*.py"],
            **{key: value for key, value in common.items() if key != "workers"},
        )
        return 0
    from .app import create_app

    uvicorn.run(create_app(settings), reload=False, **common)
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oznach",
        description="AI captioning for local image and video datasets.",
    )
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--db", help="override the database path")
    parser.add_argument("--data-dir", help="override the data directory")
    parser.add_argument("--base-url", help="llama.cpp base URL (…/v1)")
    parser.add_argument("--image-model", help="default image model id")
    parser.add_argument("--video-model", help="default video model id")
    parser.add_argument("--text-model", help="default text model id")
    parser.add_argument("--concurrency", type=int, help="parallel scene workers")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("config", help="show or initialise configuration")
    p.add_argument("action", nargs="?", default="show", choices=["show", "init"])
    p.add_argument("--out", help="where to write the config file")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("models", help="list models exposed by llama.cpp")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("ingest", help="add local media files to the database")
    p.add_argument("paths", nargs="+")
    p.add_argument("--recursive", "-r", action="store_true")
    p.add_argument("--ext", action="append", help="limit to these extensions")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("prepare", help="probe media and detect scenes")
    p.add_argument("--media-ids", help="comma separated media ids")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="run the captioning pipeline")
    p.add_argument("--media-ids", help="comma separated media ids")
    p.add_argument("--force", action="store_true", help="ignore cached captions")
    p.add_argument("--limit", type=int, help="stop after N media items")
    p.add_argument("--nodes", help="comma separated node ids to run")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("caption-scene", help="re-caption a single scene")
    p.add_argument("scene_id", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--nodes", help="comma separated node ids")
    p.set_defaults(func=cmd_caption_scene)

    p = sub.add_parser("pipeline", help="inspect or edit the pipeline")
    p.add_argument(
        "action",
        choices=["show", "export", "import", "reset", "validate"],
        nargs="?",
        default="show",
    )
    p.add_argument("--file", help="pipeline JSON file for import/validate")
    p.add_argument("--out", help="output file for export")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("tags", help="manage the tag vocabulary")
    p.add_argument(
        "action",
        choices=["list", "export", "import", "add", "delete"],
        nargs="?",
        default="list",
    )
    p.add_argument("target", nargs="?", help="tag id for delete")
    p.add_argument("--query")
    p.add_argument("--enabled-only", action="store_true")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--file", help="tags JSON file for import")
    p.add_argument("--out", help="output file for export")
    p.add_argument("--replace", action="store_true", help="replace the whole vocabulary")
    p.add_argument("--name", help="tag name for add")
    p.add_argument("--category", help="tag category for add")
    p.add_argument("--description", help="tag description for add")
    p.add_argument("--tag-id", type=int, help="tag id for delete")
    p.set_defaults(func=cmd_tags)

    p = sub.add_parser("media", help="inspect or delete media")
    p.add_argument("action", choices=["list", "show", "delete"], nargs="?", default="list")
    p.add_argument("target", nargs="?", help="media id")
    p.add_argument("--media-id", type=int)
    p.add_argument("--status", choices=[s.value for s in MediaStatus])
    p.add_argument("--kind", choices=[k.value for k in MediaKind])
    p.add_argument("--query")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.set_defaults(func=cmd_media)

    p = sub.add_parser("export", help="export captions as JSONL or JSON")
    p.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    p.add_argument("--out", help="output file (default: stdout)")
    p.add_argument("--media-ids", help="comma separated media ids")
    p.add_argument("--schema", action="store_true", help="print the JSON schema and exit")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("jobs", help="inspect background jobs")
    p.add_argument("action", choices=["list", "show", "cancel"], nargs="?", default="list")
    p.add_argument("target", nargs="?", help="job id")
    p.add_argument("--job-id", type=int)
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_jobs)

    p = sub.add_parser("stats", help="show database statistics")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("serve", help="run the API server and web UI")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--log-level", help="debug, info, warning, error (default: from settings)")
    p.add_argument(
        "--access-log",
        dest="access_log",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="log one line per HTTP request",
    )
    p.add_argument(
        "--reload",
        "--watch",
        dest="reload",
        action="store_true",
        help="restart the server when the Python code changes (development)",
    )
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:  # pragma: no cover - argparse enforces a subcommand
        parser.print_help()
        return 2
    return int(func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
