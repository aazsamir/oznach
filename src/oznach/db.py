"""SQLite persistence layer.

The database is the single source of truth: the pipeline graph, the tag
vocabulary, media items, detected scenes, node outputs and jobs all live here.
Media itself is never copied into the database - only paths are stored.

``outputs`` is both the result store and the node cache: one row per
(graph node, subject, node hash). A row that already exists for the current hash
is what makes a re-run cheap.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from . import defaults
from .migrate import graph_from_legacy_pipeline, is_legacy
from .schemas import (
    Job,
    JobKind,
    JobStatus,
    MediaDetail,
    MediaItem,
    MediaKind,
    MediaStatus,
    NodeLevel,
    Output,
    OutputKind,
    Pipeline,
    Scene,
    SceneDetail,
    SceneStatus,
    SceneTag,
    Stats,
    Tag,
    TagUpdate,
    TagUpsert,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    size INTEGER,
    mtime REAL,
    duration REAL,
    width INTEGER,
    height INTEGER,
    codec TEXT,
    title TEXT,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_status ON media(status);

CREATE TABLE IF NOT EXISTS scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    keyframe TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    UNIQUE(media_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_scenes_media ON scenes(media_id, idx);

-- One row per (node, subject, hash). Doubles as the node cache: a matching
-- row means the node does not have to call the model again.
CREATE TABLE IF NOT EXISTS outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    scene_id INTEGER REFERENCES scenes(id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    node_name TEXT,
    node_type TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'caption',
    node_hash TEXT NOT NULL,
    prompt TEXT,
    model TEXT,
    text TEXT NOT NULL,
    data TEXT,
    usage TEXT,
    finish_reason TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_outputs_scene
    ON outputs(scene_id, node_id, node_hash) WHERE scope = 'scene';
CREATE UNIQUE INDEX IF NOT EXISTS idx_outputs_media
    ON outputs(media_id, node_id, node_hash) WHERE scope = 'media';
CREATE INDEX IF NOT EXISTS idx_outputs_scene_media ON outputs(media_id, scope);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    category TEXT,
    description TEXT,
    enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS scene_tags (
    scene_id INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    confidence REAL,
    source TEXT,
    PRIMARY KEY (scene_id, tag_id)
);
CREATE INDEX IF NOT EXISTS idx_scene_tags_tag ON scene_tags(tag_id);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    params TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    result TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _row_to_media(row: sqlite3.Row) -> MediaItem:
    return MediaItem(
        id=row["id"],
        path=row["path"],
        kind=MediaKind(row["kind"]),
        size=row["size"],
        mtime=row["mtime"],
        duration=row["duration"],
        width=row["width"],
        height=row["height"],
        codec=row["codec"],
        status=MediaStatus(row["status"]),
        error=row["error"],
        title=row["title"] if "title" in row.keys() else None,
        description=row["description"] if "description" in row.keys() else None,
        scene_count=row["scene_count"] if "scene_count" in row.keys() else 0,
        caption_count=row["caption_count"] if "caption_count" in row.keys() else 0,
        created_at=_parse_dt(row["created_at"]),
        updated_at=_parse_dt(row["updated_at"]),
    )


def _row_to_scene(row: sqlite3.Row) -> Scene:
    return Scene(
        id=row["id"],
        media_id=row["media_id"],
        idx=row["idx"],
        start=row["start"],
        end=row["end"],
        keyframe=row["keyframe"],
        status=SceneStatus(row["status"]),
        error=row["error"],
    )


def _loads(text: str | None) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _row_to_output(row: sqlite3.Row) -> Output:
    return Output(
        id=row["id"],
        scope=NodeLevel(row["scope"]),
        media_id=row["media_id"],
        scene_id=row["scene_id"],
        node_id=row["node_id"],
        node_name=row["node_name"],
        node_type=row["node_type"],
        kind=OutputKind(row["kind"]),
        node_hash=row["node_hash"],
        prompt=row["prompt"],
        model=row["model"],
        text=row["text"],
        data=_loads(row["data"]),
        usage=_loads(row["usage"]),
        finish_reason=row["finish_reason"],
        latency_ms=row["latency_ms"],
        created_at=_parse_dt(row["created_at"]),
    )


def _row_to_tag(row: sqlite3.Row) -> Tag:
    return Tag(
        id=row["id"],
        name=row["name"],
        category=row["category"],
        description=row["description"],
        enabled=bool(row["enabled"]),
    )


def _row_to_job(row: sqlite3.Row) -> Job:
    try:
        params = json.loads(row["params"] or "{}")
    except json.JSONDecodeError:
        params = {}
    try:
        result = json.loads(row["result"] or "null")
    except (json.JSONDecodeError, KeyError):
        result = None
    return Job(
        id=row["id"],
        kind=JobKind(row["kind"]),
        params=params,
        result=result if isinstance(result, dict) else None,
        status=JobStatus(row["status"]),
        total=row["total"],
        done=row["done"],
        failed=row["failed"],
        error=row["error"],
        cancel_requested=bool(row["cancel_requested"]),
        created_at=_parse_dt(row["created_at"]),
        started_at=_parse_dt(row["started_at"]),
        finished_at=_parse_dt(row["finished_at"]),
    )


class Database:
    """Thread-safe, synchronous SQLite wrapper."""

    def __init__(self, path: str | Path, *, seed: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self._migrate()
        if seed:
            self.seed_defaults()

    # -- plumbing ----------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def _query_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()

    def _cursor(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        """Return a cursor for streaming; the caller must consume it promptly."""

        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def _execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def _migrate(self) -> None:
        """Rewrite data left behind by older versions.

        The linear pipeline stored one ``captions`` row per (scene, step); the
        graph stores every node result in ``outputs`` instead. Old rows are
        copied over as scene-scope caption outputs so nothing is lost, then the
        old table is dropped.
        """

        if self.get_meta("outputs_migrated"):
            return
        tables = {
            row["name"]
            for row in self._query("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if "captions" in tables:
            with self.transaction() as conn:
                conn.execute(
                    "DELETE FROM captions WHERE id NOT IN ("
                    "SELECT MAX(id) FROM captions GROUP BY scene_id, step_id)"
                )
                conn.execute(
                    "INSERT INTO outputs(scope, media_id, scene_id, node_id, "
                    "node_name, node_type, kind, node_hash, prompt, model, text, "
                    "usage, finish_reason, latency_ms, created_at) "
                    "SELECT 'scene', s.media_id, c.scene_id, c.step_id, "
                    "c.step_name, c.method, 'caption', c.step_hash, c.prompt, "
                    "c.model, c.text, c.usage, c.finish_reason, c.latency_ms, "
                    "c.created_at FROM captions c JOIN scenes s ON s.id = c.scene_id"
                )
                conn.execute("DROP TABLE captions")
        self.set_meta("outputs_migrated", "1")

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        columns = {row["name"] for row in self._query(f"PRAGMA table_info({table})")}
        if column not in columns:
            self._execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        self._ensure_column("media", "title", "TEXT")
        self._ensure_column("media", "description", "TEXT")
        self._ensure_column("jobs", "result", "TEXT")

    # -- meta --------------------------------------------------------------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._query_one("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # -- pipeline ----------------------------------------------------------
    def get_pipeline(self) -> Pipeline:
        """Load the stored graph, upgrading or rescuing it when it does not fit.

        A pipeline stored before the graph existed is converted on first read.
        Anything else that fails validation is *kept* (the raw JSON stays in
        ``meta``) and the defaults are returned, so a hand-broken graph never
        locks the UI out.
        """

        raw = self.get_meta("pipeline")
        if not raw:
            return defaults.default_pipeline()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("stored pipeline is not JSON; using defaults")
            return defaults.default_pipeline()
        if is_legacy(data):
            pipeline = graph_from_legacy_pipeline(data)
            self.set_pipeline(pipeline)
            return pipeline
        try:
            return Pipeline.model_validate(data)
        except ValidationError as exc:
            log.warning("stored pipeline does not validate (%s); using defaults", exc.error_count())
            return defaults.default_pipeline()

    def set_pipeline(self, pipeline: Pipeline) -> None:
        # By alias: one canonical JSON shape ("from"/"to") for the database, the
        # API, `pipeline export` and the files `pipeline import` accepts.
        self.set_meta("pipeline", pipeline.model_dump_json(by_alias=True))

    def reset_pipeline(self) -> Pipeline:
        pipeline = defaults.default_pipeline()
        self.set_pipeline(pipeline)
        return pipeline

    # -- tags --------------------------------------------------------------
    def seed_defaults(self) -> None:
        """Install the default pipeline and tag vocabulary if missing."""

        if not self.get_meta("pipeline"):
            self.set_pipeline(defaults.default_pipeline())
        if not self.get_meta("tags_seeded"):
            self.upsert_tags(
                [
                    TagUpsert(name=name, category=category, description=description)
                    for name, category, description in defaults.DEFAULT_TAG_VOCABULARY
                ]
            )
            self.set_meta("tags_seeded", "1")

    def list_tags(
        self, *, query: str | None = None, enabled_only: bool = False, limit: int = 1000
    ) -> list[Tag]:
        sql = "SELECT * FROM tags"
        clauses: list[str] = []
        params: list[Any] = []
        if query:
            clauses.append("(name LIKE ? OR description LIKE ?)")
            params.extend([f"%{query}%", f"%{query}%"])
        if enabled_only:
            clauses.append("enabled = 1")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY name LIMIT ?"
        params.append(limit)
        return [_row_to_tag(row) for row in self._query(sql, params)]

    def get_tag(self, tag_id: int) -> Tag | None:
        row = self._query_one("SELECT * FROM tags WHERE id = ?", (tag_id,))
        return _row_to_tag(row) if row else None

    def get_tags_by_names(self, names: Iterable[str]) -> dict[str, Tag]:
        names = [name for name in names if name]
        if not names:
            return {}
        placeholders = ",".join("?" for _ in names)
        rows = self._query(f"SELECT * FROM tags WHERE name IN ({placeholders})", names)
        return {row["name"]: _row_to_tag(row) for row in rows}

    def upsert_tag(self, tag: TagUpsert) -> Tag:
        self._execute(
            "INSERT INTO tags(name, category, description, enabled) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET "
            "category = excluded.category, description = excluded.description, "
            "enabled = excluded.enabled",
            (tag.name, tag.category, tag.description, int(tag.enabled)),
        )
        row = self._query_one("SELECT * FROM tags WHERE name = ?", (tag.name,))
        assert row is not None
        return _row_to_tag(row)

    def upsert_tags(self, tags: Iterable[TagUpsert], *, replace: bool = False) -> int:
        tags = list(tags)
        with self.transaction() as conn:
            if replace:
                conn.execute("DELETE FROM tags")
            for tag in tags:
                conn.execute(
                    "INSERT INTO tags(name, category, description, enabled) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(name) DO UPDATE SET "
                    "category = excluded.category, "
                    "description = excluded.description, "
                    "enabled = excluded.enabled",
                    (tag.name, tag.category, tag.description, int(tag.enabled)),
                )
        return len(tags)

    def update_tag(self, tag_id: int, patch: TagUpdate) -> Tag | None:
        """Patch the fields that were actually sent (``PUT``/``PATCH``)."""

        assignments: list[str] = []
        params: list[Any] = []
        for column in ("name", "category", "description", "enabled"):
            if column not in patch.model_fields_set:
                continue
            value = getattr(patch, column)
            assignments.append(f"{column} = ?")
            params.append(int(bool(value)) if column == "enabled" else value)
        if not assignments:
            return self.get_tag(tag_id)
        params.append(tag_id)
        try:
            self._execute(f"UPDATE tags SET {', '.join(assignments)} WHERE id = ?", params)
        except sqlite3.IntegrityError:
            raise ValueError("another tag already uses that name") from None
        return self.get_tag(tag_id)

    def delete_tag(self, tag_id: int) -> bool:
        cursor = self._execute("DELETE FROM tags WHERE id = ?", (tag_id,))
        return cursor.rowcount > 0

    def get_scene_tags(self, scene_id: int) -> list[SceneTag]:
        rows = self._query(
            "SELECT t.*, st.confidence AS st_confidence, st.source AS st_source "
            "FROM scene_tags st JOIN tags t ON t.id = st.tag_id "
            "WHERE st.scene_id = ? ORDER BY t.name",
            (scene_id,),
        )
        return [
            SceneTag(
                tag=_row_to_tag(row),
                confidence=row["st_confidence"],
                source=row["st_source"],
            )
            for row in rows
        ]

    def set_scene_tags(
        self,
        scene_id: int,
        tags: Iterable[tuple[str, float | None]],
        *,
        source: str,
        replace_source: bool = True,
        allow_new: bool = False,
        category: str | None = None,
    ) -> int:
        """Attach tags to a scene, creating unknown tags when ``allow_new``."""

        pairs = [(name, confidence) for name, confidence in tags if name]
        with self.transaction() as conn:
            if replace_source:
                conn.execute(
                    "DELETE FROM scene_tags WHERE scene_id = ? AND source = ?",
                    (scene_id, source),
                )
            if not pairs:
                return 0
            names = [name for name, _ in pairs]
            placeholders = ",".join("?" for _ in names)
            rows = conn.execute(
                f"SELECT id, name FROM tags WHERE name IN ({placeholders})", names
            ).fetchall()
            known = {row["name"]: row["id"] for row in rows}
            for name, confidence in pairs:
                tag_id = known.get(name)
                if tag_id is None:
                    if not allow_new:
                        continue
                    cursor = conn.execute(
                        "INSERT INTO tags(name, category, enabled) VALUES (?, ?, 1)",
                        (name, category),
                    )
                    tag_id = int(cursor.lastrowid)
                    known[name] = tag_id
                conn.execute(
                    "INSERT INTO scene_tags(scene_id, tag_id, confidence, source) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(scene_id, tag_id) DO UPDATE SET "
                    "confidence = excluded.confidence, source = excluded.source",
                    (scene_id, tag_id, confidence, source),
                )
        return len(pairs)

    # -- media -------------------------------------------------------------
    def upsert_media(
        self,
        path: str,
        kind: MediaKind,
        *,
        size: int | None = None,
        mtime: float | None = None,
        duration: float | None = None,
        width: int | None = None,
        height: int | None = None,
        codec: str | None = None,
    ) -> tuple[MediaItem, bool]:
        """Insert or refresh a media row. Returns ``(item, created)``."""

        now = _now()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM media WHERE path = ?", (path,)).fetchone()
            if row is None:
                cursor = conn.execute(
                    "INSERT INTO media(path, kind, size, mtime, duration, width, "
                    "height, codec, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        path,
                        kind.value,
                        size,
                        mtime,
                        duration,
                        width,
                        height,
                        codec,
                        MediaStatus.PENDING.value,
                        now,
                        now,
                    ),
                )
                media_id = int(cursor.lastrowid)
                created = True
            else:
                conn.execute(
                    "UPDATE media SET kind = ?, size = ?, mtime = ?, duration = ?, "
                    "width = ?, height = ?, codec = ?, updated_at = ? WHERE id = ?",
                    (
                        kind.value,
                        size,
                        mtime,
                        duration,
                        width,
                        height,
                        codec,
                        now,
                        row["id"],
                    ),
                )
                media_id = int(row["id"])
                created = False
        item = self.get_media(media_id)
        assert item is not None
        return item, created

    def get_media(self, media_id: int) -> MediaItem | None:
        row = self._query_one(
            "SELECT m.*, "
            "(SELECT COUNT(*) FROM scenes s WHERE s.media_id = m.id) AS scene_count, "
            "(SELECT COUNT(*) FROM outputs o WHERE o.media_id = m.id "
            " AND o.kind = 'caption') AS caption_count "
            "FROM media m WHERE m.id = ?",
            (media_id,),
        )
        return _row_to_media(row) if row else None

    def get_media_by_path(self, path: str) -> MediaItem | None:
        row = self._query_one("SELECT * FROM media WHERE path = ?", (path,))
        return _row_to_media(row) if row else None

    @staticmethod
    def _media_clauses(
        *,
        status: MediaStatus | None = None,
        kind: MediaKind | None = None,
        query: str | None = None,
        ids: list[int] | None = None,
        has_captions: bool | None = None,
        has_scenes: bool | None = None,
        caption_query: str | None = None,
        tags: Sequence[str] | None = None,
        tag_mode: str = "all",
    ) -> tuple[list[str], list[Any]]:
        """WHERE clauses shared by the media list and the bulk-target query."""

        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("m.status = ?")
            params.append(status.value)
        if kind is not None:
            clauses.append("m.kind = ?")
            params.append(kind.value)
        if query:
            clauses.append("m.path LIKE ?")
            params.append(f"%{query}%")
        if ids:
            placeholders = ",".join("?" for _ in ids)
            clauses.append(f"m.id IN ({placeholders})")
            params.extend(ids)
        if has_scenes is not None:
            scenes = "EXISTS (SELECT 1 FROM scenes s WHERE s.media_id = m.id)"
            clauses.append(scenes if has_scenes else f"NOT {scenes}")
        if has_captions is not None:
            exists = (
                "EXISTS (SELECT 1 FROM outputs o WHERE o.media_id = m.id "
                "AND o.kind = 'caption')"
            )
            clauses.append(exists if has_captions else f"NOT {exists}")
        if caption_query:
            clauses.append(
                "EXISTS (SELECT 1 FROM outputs o WHERE o.media_id = m.id "
                "AND o.kind = 'caption' AND o.text LIKE ?)"
            )
            params.append(f"%{caption_query}%")
        names = [name.strip().lower().replace(" ", "_") for name in (tags or []) if name.strip()]
        if names:
            tag_exists = (
                "EXISTS (SELECT 1 FROM scenes s JOIN scene_tags st ON st.scene_id = s.id "
                "JOIN tags t ON t.id = st.tag_id WHERE s.media_id = m.id AND t.name {})"
            )
            if tag_mode == "any":
                placeholders = ",".join("?" for _ in names)
                clauses.append(tag_exists.format(f"IN ({placeholders})"))
                params.extend(names)
            else:
                for name in names:
                    clauses.append(tag_exists.format("= ?"))
                    params.append(name)
        return clauses, params

    def list_media(
        self,
        *,
        status: MediaStatus | None = None,
        kind: MediaKind | None = None,
        query: str | None = None,
        limit: int = 100,
        offset: int = 0,
        ids: list[int] | None = None,
        has_captions: bool | None = None,
        has_scenes: bool | None = None,
        caption_query: str | None = None,
        tags: Sequence[str] | None = None,
        tag_mode: str = "all",
    ) -> list[MediaItem]:
        sql = (
            "SELECT m.*, "
            "(SELECT COUNT(*) FROM scenes s WHERE s.media_id = m.id) AS scene_count, "
            "(SELECT COUNT(*) FROM outputs o WHERE o.media_id = m.id "
            " AND o.kind = 'caption') AS caption_count "
            "FROM media m"
        )
        clauses, params = self._media_clauses(
            status=status,
            kind=kind,
            query=query,
            ids=ids,
            has_captions=has_captions,
            has_scenes=has_scenes,
            caption_query=caption_query,
            tags=tags,
            tag_mode=tag_mode,
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY m.id LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return [_row_to_media(row) for row in self._query(sql, params)]

    def media_ids_for(
        self,
        *,
        status: MediaStatus | None = None,
        kind: MediaKind | None = None,
        query: str | None = None,
        has_captions: bool | None = None,
        has_scenes: bool | None = None,
        caption_query: str | None = None,
        tags: Sequence[str] | None = None,
        tag_mode: str = "all",
    ) -> list[int]:
        """Every matching media id, unbounded (used to target bulk jobs)."""

        clauses, params = self._media_clauses(
            status=status,
            kind=kind,
            query=query,
            has_captions=has_captions,
            has_scenes=has_scenes,
            caption_query=caption_query,
            tags=tags,
            tag_mode=tag_mode,
        )
        sql = "SELECT m.id FROM media m"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY m.id"
        return [int(row["id"]) for row in self._query(sql, params)]

    def set_media_status(
        self, media_id: int, status: MediaStatus, error: str | None = None
    ) -> None:
        self._execute(
            "UPDATE media SET status = ?, error = ?, updated_at = ? WHERE id = ?",
            (status.value, error, _now(), media_id),
        )

    def update_media_probe(
        self,
        media_id: int,
        *,
        kind: MediaKind | None = None,
        duration: float | None = None,
        width: int | None = None,
        height: int | None = None,
        codec: str | None = None,
    ) -> None:
        updates: list[tuple[str, Any]] = []
        if kind is not None:
            updates.append(("kind", kind.value))
        if duration is not None:
            updates.append(("duration", duration))
        if width is not None:
            updates.append(("width", width))
        if height is not None:
            updates.append(("height", height))
        if codec is not None:
            updates.append(("codec", codec))
        if not updates:
            return
        assignments = ", ".join(f"{key} = ?" for key, _ in updates)
        params: list[Any] = [value for _, value in updates]
        params.extend([_now(), media_id])
        self._execute(f"UPDATE media SET {assignments}, updated_at = ? WHERE id = ?", params)

    def delete_media(self, media_id: int) -> bool:
        cursor = self._execute("DELETE FROM media WHERE id = ?", (media_id,))
        return cursor.rowcount > 0

    def count_media(self, status: MediaStatus | None = None) -> int:
        if status is None:
            row = self._query_one("SELECT COUNT(*) AS n FROM media")
        else:
            row = self._query_one(
                "SELECT COUNT(*) AS n FROM media WHERE status = ?", (status.value,)
            )
        return int(row["n"]) if row else 0

    # -- scenes ------------------------------------------------------------
    def replace_scenes(self, media_id: int, spans: Iterable[tuple[float, float]]) -> list[Scene]:
        spans = list(spans)
        with self.transaction() as conn:
            conn.execute("DELETE FROM scenes WHERE media_id = ?", (media_id,))
            for idx, (start, end) in enumerate(spans):
                conn.execute(
                    "INSERT INTO scenes(media_id, idx, start, end) VALUES (?, ?, ?, ?)",
                    (media_id, idx, start, end),
                )
        return self.list_scenes(media_id)

    def list_scenes(self, media_id: int) -> list[Scene]:
        rows = self._query("SELECT * FROM scenes WHERE media_id = ? ORDER BY idx", (media_id,))
        return [_row_to_scene(row) for row in rows]

    def get_scene(self, scene_id: int) -> Scene | None:
        row = self._query_one("SELECT * FROM scenes WHERE id = ?", (scene_id,))
        return _row_to_scene(row) if row else None

    def update_scene(
        self,
        scene_id: int,
        *,
        keyframe: str | None = None,
        status: SceneStatus | None = None,
        error: str | None = None,
    ) -> None:
        assignments: list[str] = []
        params: list[Any] = []
        if keyframe is not None:
            assignments.append("keyframe = ?")
            params.append(keyframe)
        if status is not None:
            assignments.append("status = ?")
            params.append(status.value)
        if error is not None:
            assignments.append("error = ?")
            params.append(error)
        if not assignments:
            return
        params.append(scene_id)
        self._execute(f"UPDATE scenes SET {', '.join(assignments)} WHERE id = ?", params)

    def count_scenes(self, media_id: int | None = None) -> int:
        if media_id is None:
            row = self._query_one("SELECT COUNT(*) AS n FROM scenes")
        else:
            row = self._query_one(
                "SELECT COUNT(*) AS n FROM scenes WHERE media_id = ?", (media_id,)
            )
        return int(row["n"]) if row else 0

    # -- outputs -----------------------------------------------------------
    def upsert_output(
        self,
        *,
        scope: NodeLevel,
        media_id: int,
        scene_id: int | None,
        node_id: str,
        node_name: str | None,
        node_type: str,
        kind: OutputKind,
        node_hash: str,
        text: str,
        prompt: str | None = None,
        model: str | None = None,
        data: Any | None = None,
        usage: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        latency_ms: int | None = None,
    ) -> Output:
        """Store a node's result for one subject.

        A node is identified by its id, so a new hash supersedes the previous
        row: keeping the old one would show a stale caption next to the new one.
        """

        if scope is NodeLevel.scene and scene_id is None:
            raise ValueError("scene-scope outputs need a scene_id")
        subject_sql = (
            "scene_id = ?" if scope is NodeLevel.scene else "media_id = ? AND scope = 'media'"
        )
        subject_id = scene_id if scope is NodeLevel.scene else media_id
        with self.transaction() as conn:
            conn.execute(
                f"DELETE FROM outputs WHERE {subject_sql} AND node_id = ? AND node_hash != ?",
                (subject_id, node_id, node_hash),
            )
            conn.execute(
                "INSERT INTO outputs(scope, media_id, scene_id, node_id, node_name, "
                "node_type, kind, node_hash, prompt, model, text, data, usage, "
                "finish_reason, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT DO UPDATE SET text = excluded.text, "
                "model = excluded.model, data = excluded.data, usage = excluded.usage, "
                "finish_reason = excluded.finish_reason, "
                "latency_ms = excluded.latency_ms, created_at = excluded.created_at",
                (
                    scope.value,
                    media_id,
                    scene_id,
                    node_id,
                    node_name,
                    node_type,
                    kind.value,
                    node_hash,
                    prompt,
                    model,
                    text,
                    json.dumps(data) if data is not None else None,
                    json.dumps(usage) if usage else None,
                    finish_reason,
                    latency_ms,
                    _now(),
                ),
            )
        row = self._query_one(
            "SELECT * FROM outputs WHERE scope = ? AND node_id = ? AND node_hash = ? "
            + ("AND scene_id = ?" if scope is NodeLevel.scene else "AND media_id = ?"),
            (scope.value, node_id, node_hash, subject_id),
        )
        assert row is not None
        return _row_to_output(row)

    def get_output(
        self,
        *,
        scope: NodeLevel,
        media_id: int,
        scene_id: int | None,
        node_id: str,
        node_hash: str,
    ) -> Output | None:
        if scope is NodeLevel.scene:
            row = self._query_one(
                "SELECT * FROM outputs WHERE scene_id = ? AND node_id = ? AND node_hash = ?",
                (scene_id, node_id, node_hash),
            )
        else:
            row = self._query_one(
                "SELECT * FROM outputs WHERE media_id = ? AND scope = 'media' "
                "AND node_id = ? AND node_hash = ?",
                (media_id, node_id, node_hash),
            )
        return _row_to_output(row) if row else None

    def get_output_by_id(self, output_id: int) -> Output | None:
        row = self._query_one("SELECT * FROM outputs WHERE id = ?", (output_id,))
        return _row_to_output(row) if row else None

    def list_outputs(
        self,
        *,
        scene_id: int | None = None,
        media_id: int | None = None,
        scope: NodeLevel | None = None,
        kinds: Sequence[OutputKind] | None = None,
    ) -> list[Output]:
        clauses: list[str] = []
        params: list[Any] = []
        if scene_id is not None:
            clauses.append("scene_id = ?")
            params.append(scene_id)
        if media_id is not None:
            clauses.append("media_id = ?")
            params.append(media_id)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope.value)
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"kind IN ({placeholders})")
            params.extend(kind.value for kind in kinds)
        sql = "SELECT * FROM outputs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id"
        return [_row_to_output(row) for row in self._query(sql, params)]

    def set_media_field(self, media_id: int, field: str, value: str) -> None:
        """Write a projected value (a title, a description) onto the media row."""

        if field not in ("title", "description"):
            raise ValueError(f"unknown media field {field!r}")
        self._execute(
            f"UPDATE media SET {field} = ?, updated_at = ? WHERE id = ?",
            (value, _now(), media_id),
        )

    def count_captions(self, media_id: int | None = None) -> int:
        if media_id is None:
            row = self._query_one("SELECT COUNT(*) AS n FROM outputs WHERE kind = 'caption'")
        else:
            row = self._query_one(
                "SELECT COUNT(*) AS n FROM outputs WHERE kind = 'caption' AND media_id = ?",
                (media_id,),
            )
        return int(row["n"]) if row else 0

    # -- detail ------------------------------------------------------------
    def get_media_detail(self, media_id: int) -> MediaDetail | None:
        item = self.get_media(media_id)
        if item is None:
            return None
        scenes = [
            SceneDetail(
                **_row_to_scene(row).model_dump(),
                outputs=self.list_outputs(scene_id=row["id"], scope=NodeLevel.scene),
                tags=self.get_scene_tags(row["id"]),
            )
            for row in self._query(
                "SELECT * FROM scenes WHERE media_id = ? ORDER BY idx", (media_id,)
            )
        ]
        return MediaDetail(
            **item.model_dump(),
            scenes=scenes,
            outputs=self.list_outputs(media_id=media_id, scope=NodeLevel.media),
        )

    # -- jobs --------------------------------------------------------------
    def create_job(self, kind: JobKind, params: dict[str, Any]) -> Job:
        cursor = self._execute(
            "INSERT INTO jobs(kind, params, status, created_at) VALUES (?, ?, ?, ?)",
            (kind.value, json.dumps(params), JobStatus.QUEUED.value, _now()),
        )
        job = self.get_job(int(cursor.lastrowid))
        assert job is not None
        return job

    def get_job(self, job_id: int) -> Job | None:
        row = self._query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return _row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50, status: JobStatus | None = None) -> list[Job]:
        if status is None:
            rows = self._query("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = self._query(
                "SELECT * FROM jobs WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status.value, limit),
            )
        return [_row_to_job(row) for row in rows]

    def update_job(
        self,
        job_id: int,
        *,
        status: JobStatus | None = None,
        total: int | None = None,
        done: int | None = None,
        failed: int | None = None,
        error: str | None = None,
        result: dict[str, Any] | None = None,
        cancel_requested: bool | None = None,
        started: bool = False,
        finished: bool = False,
    ) -> Job | None:
        assignments: list[str] = []
        params: list[Any] = []
        if status is not None:
            assignments.append("status = ?")
            params.append(status.value)
        if total is not None:
            assignments.append("total = ?")
            params.append(total)
        if done is not None:
            assignments.append("done = ?")
            params.append(done)
        if failed is not None:
            assignments.append("failed = ?")
            params.append(failed)
        if error is not None:
            assignments.append("error = ?")
            params.append(error)
        if result is not None:
            assignments.append("result = ?")
            params.append(json.dumps(result))
        if cancel_requested is not None:
            assignments.append("cancel_requested = ?")
            params.append(int(cancel_requested))
        if started:
            assignments.append("started_at = ?")
            params.append(_now())
        if finished:
            assignments.append("finished_at = ?")
            params.append(_now())
        if assignments:
            params.append(job_id)
            self._execute(f"UPDATE jobs SET {', '.join(assignments)} WHERE id = ?", params)
        return self.get_job(job_id)

    def increment_job(self, job_id: int, *, done: int = 0, failed: int = 0) -> None:
        self._execute(
            "UPDATE jobs SET done = done + ?, failed = failed + ? WHERE id = ?",
            (done, failed, job_id),
        )

    def request_cancel(self, job_id: int) -> bool:
        cursor = self._execute(
            "UPDATE jobs SET cancel_requested = 1 WHERE id = ? AND status IN (?, ?)",
            (job_id, JobStatus.QUEUED.value, JobStatus.RUNNING.value),
        )
        return cursor.rowcount > 0

    def is_cancel_requested(self, job_id: int) -> bool:
        row = self._query_one("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,))
        return bool(row and row["cancel_requested"])

    def recover_interrupted_jobs(self) -> list[Job]:
        """Mark jobs left running by a previous process as failed."""

        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status IN (?, ?)",
                (JobStatus.RUNNING.value, JobStatus.QUEUED.value),
            ).fetchall()
            conn.execute(
                "UPDATE jobs SET status = ?, error = COALESCE(error, ?), "
                "finished_at = ? WHERE status IN (?, ?)",
                (
                    JobStatus.FAILED.value,
                    "interrupted by server restart",
                    _now(),
                    JobStatus.RUNNING.value,
                    JobStatus.QUEUED.value,
                ),
            )
        return [_row_to_job(row) for row in rows]

    def iter_media_ids(
        self,
        *,
        status: MediaStatus | None = None,
        batch_size: int = 1000,
    ) -> Iterator[int]:
        """Stream media ids in batches so huge datasets never load at once."""

        last_id = 0
        while True:
            if status is None:
                rows = self._query(
                    "SELECT id FROM media WHERE id > ? ORDER BY id LIMIT ?",
                    (last_id, batch_size),
                )
            else:
                rows = self._query(
                    "SELECT id FROM media WHERE id > ? AND status = ? ORDER BY id LIMIT ?",
                    (last_id, status.value, batch_size),
                )
            if not rows:
                return
            for row in rows:
                last_id = int(row["id"])
                yield last_id
            if len(rows) < batch_size:
                return

    # -- stats -------------------------------------------------------------
    def stats(self) -> Stats:
        def scalar(sql: str) -> int:
            row = self._query_one(sql)
            return int(row["n"]) if row else 0

        return Stats(
            media=scalar("SELECT COUNT(*) AS n FROM media"),
            media_done=scalar("SELECT COUNT(*) AS n FROM media WHERE status = 'done'"),
            media_error=scalar("SELECT COUNT(*) AS n FROM media WHERE status = 'error'"),
            scenes=scalar("SELECT COUNT(*) AS n FROM scenes"),
            captions=scalar("SELECT COUNT(*) AS n FROM outputs WHERE kind = 'caption'"),
            tags=scalar("SELECT COUNT(*) AS n FROM tags"),
            scene_tags=scalar("SELECT COUNT(*) AS n FROM scene_tags"),
        )

    # -- export ------------------------------------------------------------
    def iter_export_rows(self, media_ids: list[int] | None = None) -> Iterator[dict[str, Any]]:
        """Yield export dictionaries, one per media item, streaming."""

        sql = "SELECT * FROM media"
        params: list[Any] = []
        if media_ids:
            placeholders = ",".join("?" for _ in media_ids)
            sql += f" WHERE id IN ({placeholders})"
            params.extend(media_ids)
        sql += " ORDER BY id"
        for media_row in self._cursor(sql, params):
            media_id = int(media_row["id"])
            scenes: list[dict[str, Any]] = []
            for scene_row in self._query(
                "SELECT * FROM scenes WHERE media_id = ? ORDER BY idx", (media_id,)
            ):
                scene_id = int(scene_row["id"])
                outputs = [
                    {
                        "node_id": row["node_id"],
                        "node_type": row["node_type"],
                        "kind": row["kind"],
                        "text": row["text"],
                        "model": row["model"],
                        "finish_reason": row["finish_reason"],
                    }
                    for row in self._query(
                        "SELECT * FROM outputs WHERE scene_id = ? "
                        "AND kind IN ('caption', 'tags') ORDER BY id",
                        (scene_id,),
                    )
                ]
                tags = [
                    row["name"]
                    for row in self._query(
                        "SELECT t.name FROM scene_tags st JOIN tags t ON t.id = st.tag_id "
                        "WHERE st.scene_id = ? ORDER BY t.name",
                        (scene_id,),
                    )
                ]
                scenes.append(
                    {
                        "index": scene_row["idx"],
                        "start": scene_row["start"],
                        "end": scene_row["end"],
                        "duration": round(scene_row["end"] - scene_row["start"], 3),
                        "outputs": outputs,
                        "tags": tags,
                    }
                )
            media_outputs = [
                {
                    "node_id": row["node_id"],
                    "node_type": row["node_type"],
                    "kind": row["kind"],
                    "text": row["text"],
                    "model": row["model"],
                    "finish_reason": row["finish_reason"],
                }
                for row in self._query(
                    "SELECT * FROM outputs WHERE media_id = ? AND scope = 'media' "
                    "AND kind != 'value' ORDER BY id",
                    (media_id,),
                )
            ]
            yield {
                "media_id": media_id,
                "path": media_row["path"],
                "kind": media_row["kind"],
                "duration": media_row["duration"],
                "width": media_row["width"],
                "height": media_row["height"],
                "title": media_row["title"],
                "outputs": media_outputs,
                "scenes": scenes,
            }


def open_database(path: str | Path) -> Database:
    return Database(path)
