"""The captioning engine.

:class:`GraphRunner` turns a media item into scenes and node outputs by walking
the user-editable graph. It is transport agnostic: the CLI and the API both call
into it, and tests inject a fake llama.cpp client.

The evaluator is a memoised walk, not a scheduler. ``value(node, scene)``
resolves its inputs first (concurrently), hashes them together with the node's
own config, and returns the cached row when the hash has been seen before. A
node's *level* decides how many subjects it is evaluated for:

``run``
    once, whatever the media (literals, prompts-as-constants)
``media``
    once per media item (a title, a whole-video tag call)
``scene``
    once per scene, with automatic fan-out and a shared concurrency limit

``combine`` is the only node that crosses from scene to media: it collects every
scene's value into one block.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

from . import media as media_mod
from . import nudenet as nudenet_mod
from .config import Settings
from .db import Database
from .llamacpp import ChatResult, LlamaClient, build_messages, image_to_data_url
from .schemas import (
    CombineNode,
    GraphNode,
    ImageNode,
    LiteralNode,
    MediaItem,
    MediaKind,
    MediaStatus,
    NodeLevel,
    NudenetNode,
    Output,
    OutputKind,
    Pipeline,
    PromptNode,
    Scene,
    SceneDetection,
    SceneStatus,
    StoreFieldNode,
    StoreTagsNode,
    TagsNode,
    TemplateNode,
    VideoNode,
    node_cache_key,
)

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any]], None]

_PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


class PipelineError(RuntimeError):
    """Raised for configuration or pipeline problems."""


class ChatClient(Protocol):
    async def chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> ChatResult: ...  # pragma: no cover


@dataclass(slots=True)
class RunOptions:
    """Knobs for a single run."""

    force: bool = False
    #: Restrict the run to these nodes (a sink and its dependencies, typically).
    node_ids: list[str] | None = None
    limit: int | None = None
    concurrency: int | None = None


@dataclass(slots=True)
class RunStats:
    media: int = 0
    scenes: int = 0
    nodes: int = 0
    cached: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Value:
    """What flows along an edge."""

    node_id: str
    level: NodeLevel
    hash: str
    text: str = ""
    kind: OutputKind = OutputKind.VALUE
    tags: list[tuple[str, float | None]] | None = None
    output: Output | None = None


def render_prompt(template: str, values: dict[str, Any]) -> str:
    """Replace ``{placeholders}`` without touching other braces.

    Prompts frequently contain JSON examples, so plain ``str.format`` would be a
    footgun. Only known keys are substituted; anything else is left alone.
    """

    def substitute(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            return match.group(0)
        value = values[key]
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value)
        return str(value)

    return _PLACEHOLDER_RE.sub(substitute, template)


def format_label(template: str, **values: Any) -> str:
    """``str.format`` for the tiny label templates (``{start:.1f}s`` etc.).

    Missing keys are left untouched instead of raising, so a label written for
    one node type does not explode on another.
    """

    class _Safe(dict[str, Any]):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    try:
        return template.format_map(_Safe(values))
    except (ValueError, IndexError):
        return template


def _extract_json(text: str) -> Any:
    """Parse JSON from a model response, tolerating prose and code fences."""

    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise PipelineError(f"model did not return valid JSON: {text[:300]!r}")


def _apply_prefix(messages: list[dict[str, Any]], prefix: str | None) -> None:
    """Append an assistant prefill so the reply must start with ``prefix``.

    llama.cpp pre-fills the last assistant message instead of treating it as a
    finished turn, so the model continues from there. That pins the output
    format, and it stops models that would otherwise open with "I cannot
    fulfill this request" from ever sampling those tokens. Note that the server
    echoes the prefill back inside ``message.content``.
    """

    if prefix:
        messages.append({"role": "assistant", "content": prefix})


def _normalise_tag_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def parse_tags(
    text: str,
    *,
    allowed: set[str] | None,
    allow_new: bool,
    min_confidence: float,
    limit: int,
) -> list[tuple[str, float | None]]:
    """Turn a tag response into ``(name, confidence)`` pairs."""

    payload = _extract_json(text)
    if isinstance(payload, dict):
        if "tags" not in payload and "results" not in payload:
            raise PipelineError("tag response must be a JSON array or {'tags': [...]}")
        raw = payload.get("tags", payload.get("results", []))
    else:
        raw = payload
    if not isinstance(raw, list):
        raise PipelineError("tag response must be a JSON array or {'tags': [...]}")

    out: list[tuple[str, float | None]] = []
    seen: set[str] = set()
    for item in raw:
        confidence: float | None = None
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = str(item.get("tag") or item.get("name") or "")
            value = item.get("confidence", item.get("score"))
            if isinstance(value, (int, float)):
                confidence = float(value)
        else:
            continue
        name = _normalise_tag_name(name)
        if not name or name in seen:
            continue
        if allowed is not None and name not in allowed and not allow_new:
            continue
        if confidence is not None and confidence < min_confidence:
            continue
        seen.add(name)
        out.append((name, confidence))
        if len(out) >= limit:
            break
    return out


def plan_units(
    pipeline: Pipeline,
    scenes: Sequence[Scene],
    options: RunOptions | None = None,
    *,
    scene_only: bool = False,
) -> int:
    """How many node evaluations a run over ``scenes`` will attempt.

    Used to set a job's ``total`` before a step runs, so progress bars move from
    the first request instead of jumping at the end. The total follows what the
    executor actually does: the selected nodes *and* everything they read (a
    targeted refresh still evaluates its inputs, cached or not); ``scene_only``
    mirrors a single-scene run, which leaves the media-level branch alone.
    """

    options = options or RunOptions()
    levels = pipeline.levels()
    selected = {
        node.id
        for node in pipeline.enabled_nodes
        if options.node_ids is None or node.id in options.node_ids
    }
    if scene_only:
        # Start from the scene-level nodes only: their media-level siblings are
        # not part of a single-scene run, and neither are their inputs.
        selected = {node_id for node_id in selected if levels[node_id] is NodeLevel.scene}
    # Inputs are evaluated too, so they belong in the total.
    closure = set(selected)
    pending = list(selected)
    while pending:
        for edge in pipeline.edges_to(pending.pop()):
            if edge.source not in closure:
                closure.add(edge.source)
                pending.append(edge.source)

    total = 0
    for node in pipeline.enabled_nodes:
        if node.id not in closure:
            continue
        total += len(scenes) if levels[node.id] is NodeLevel.scene else 1
    return total


class GraphRunner:
    """Executes a pipeline graph over media items."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        client: ChatClient | None = None,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.client: ChatClient = client or LlamaClient(
            base_url=settings.llama_base_url,
            api_key=settings.llama_api_key,
            timeout=settings.request_timeout,
        )
        self.on_progress = on_progress
        self._cancel_event = asyncio.Event()
        # Files that could not be ingested (unreadable, vanished, broken):
        # reported by the caller instead of aborting the whole batch.
        self.ingest_errors: list[str] = []

    # -- control -----------------------------------------------------------
    def cancel(self) -> None:
        self._cancel_event.set()

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_progress is not None:
            # Observers must never break a run.
            with contextlib.suppress(Exception):
                self.on_progress(event)

    # -- ingest ------------------------------------------------------------
    def collect_paths(
        self,
        paths: Iterable[str | Path],
        *,
        recursive: bool = False,
        extensions: Sequence[str] | None = None,
    ) -> list[Path]:
        """Expand input paths into a de-duplicated list of media files."""

        allowed = (
            {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
            if extensions
            else media_mod.SUPPORTED_EXTENSIONS
        )
        found: list[Path] = []
        seen: set[Path] = set()
        for raw in paths:
            path = Path(raw).expanduser()
            if not path.exists():
                raise PipelineError(f"path does not exist: {path}")
            if path.is_dir():
                iterator = path.rglob("*") if recursive else path.glob("*")
                for child in iterator:
                    if child.is_file() and child.suffix.lower() in allowed:
                        resolved = child.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            found.append(resolved)
            else:
                if path.suffix.lower() not in allowed:
                    raise PipelineError(
                        f"unsupported extension for {path} (allowed: {sorted(allowed)})"
                    )
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        return sorted(found)

    def ingest(
        self,
        paths: Iterable[str | Path],
        *,
        recursive: bool = False,
        extensions: Sequence[str] | None = None,
        probe: bool = True,
    ) -> list[MediaItem]:
        """Add files to the database. Media is never copied."""

        files = self.collect_paths(paths, recursive=recursive, extensions=extensions)
        items: list[MediaItem] = []
        self.ingest_errors = []
        for path in files:
            try:
                item = self._ingest_file(path, probe=probe)
            except Exception as exc:
                # One unreadable or vanishing file must not lose the rest.
                message = f"{path}: {exc}"
                self.ingest_errors.append(message)
                log.warning("skipping %s", message)
                continue
            if item is not None:
                items.append(item)
        return items

    def _ingest_file(self, path: Path, *, probe: bool) -> MediaItem | None:
        kind = media_mod.kind_from_extension(path)
        if kind is None:
            return None
        stat = path.stat()
        duration = width = height = None
        codec = None
        if probe:
            try:
                info = media_mod.probe(path)
                kind = info.kind
                duration = info.duration
                width = info.width
                height = info.height
                codec = info.codec
            except media_mod.MediaError:
                duration = width = height = codec = None
        item, _ = self.db.upsert_media(
            str(path),
            kind,
            size=stat.st_size,
            mtime=stat.st_mtime,
            duration=duration,
            width=width,
            height=height,
            codec=codec,
        )
        return item

    # -- preparation -------------------------------------------------------
    def _scene_spans(self, item: MediaItem, detection: SceneDetection) -> list[tuple[float, float]]:
        path = Path(item.path)
        if item.kind is MediaKind.IMAGE:
            return [(0.0, 0.0)]
        duration = item.duration
        if duration is None:
            info = media_mod.probe(path)
            duration = info.duration
            self.db.update_media_probe(
                item.id,
                duration=duration,
                width=info.width,
                height=info.height,
                codec=info.codec,
            )
        if not duration:
            return [(0.0, 0.0)]
        return media_mod.detect_scenes(path, duration, detection)

    def prepare_media(self, media_id: int, *, force: bool = False) -> MediaItem:
        """Probe the file, detect scenes and store keyframes."""

        item = self.db.get_media(media_id)
        if item is None:
            raise PipelineError(f"media {media_id} not found")
        path = Path(item.path)
        if not path.exists():
            self.db.set_media_status(media_id, MediaStatus.ERROR, "file not found")
            raise PipelineError(f"file not found: {path}")

        if (
            not force
            and item.scene_count > 0
            and item.status in (MediaStatus.READY, MediaStatus.DONE)
        ):
            return item

        self.db.set_media_status(media_id, MediaStatus.RUNNING)
        try:
            info = media_mod.probe(path)
            self.db.update_media_probe(
                media_id,
                kind=info.kind,
                duration=info.duration,
                width=info.width,
                height=info.height,
                codec=info.codec,
            )
            item = self.db.get_media(media_id)
            assert item is not None
            pipeline = self.db.get_pipeline()
            spans = self._scene_spans(item, pipeline.scene_detection)
            scenes = self.db.replace_scenes(media_id, spans)
            self._write_keyframes(item, scenes)
            self.db.set_media_status(media_id, MediaStatus.READY)
        except Exception as exc:
            self.db.set_media_status(media_id, MediaStatus.ERROR, str(exc))
            raise
        prepared = self.db.get_media(media_id)
        assert prepared is not None
        return prepared

    def _write_keyframes(self, item: MediaItem, scenes: Sequence[Scene]) -> None:
        if item.kind is MediaKind.IMAGE:
            for scene in scenes:
                self.db.update_scene(scene.id, keyframe=item.path)
            return
        keyframe_dir = self.settings.artifacts_dir / "keyframes" / str(item.id)
        keyframe_dir.mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            midpoint = (scene.start + scene.end) / 2
            dest = keyframe_dir / f"{scene.idx:04d}.jpg"
            try:
                media_mod.extract_frame(item.path, midpoint, dest)
            except media_mod.MediaError:
                continue
            self.db.update_scene(scene.id, keyframe=str(dest))

    # -- frames ------------------------------------------------------------
    def _image_limits(
        self, node: ImageNode | VideoNode | NudenetNode
    ) -> tuple[int | None, int | None]:
        """Effective ``(max_side, max_pixels)`` for a node.

        Per-node values win; unset ones fall back to the settings, and 0 means
        "no cap" in both places.
        """

        max_side = node.max_side if node.max_side is not None else self.settings.max_side
        max_pixels = (
            node.max_pixels if node.max_pixels is not None else self.settings.image_max_pixels
        )
        return (max_side or None), (max_pixels or None)

    def frame_for_position(
        self,
        item: MediaItem,
        scene: Scene,
        position: float,
        max_side: int | None,
        max_pixels: int | None = None,
    ) -> Path:
        if item.kind is MediaKind.IMAGE:
            return self._image_frame(item, max_side, max_pixels)
        cache_dir = self.settings.artifacts_dir / "frames" / str(item.id)
        cache_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{scene.idx:04d}_{position:.3f}"
        tag = media_mod.scale_tag(max_side, max_pixels)
        dest = cache_dir / (f"{stamp}_{tag}.jpg" if tag else f"{stamp}.jpg")
        if dest.exists():
            return dest
        timestamp = scene.start + (scene.end - scene.start) * position
        return media_mod.extract_frame(
            item.path, timestamp, dest, max_side=max_side, max_pixels=max_pixels
        )

    def frames_for_video(self, item: MediaItem, scene: Scene, node: VideoNode) -> list[Path]:
        if item.kind is MediaKind.IMAGE:
            return [self._image_frame(item, node.max_side, node.max_pixels)]
        tag = media_mod.scale_tag(node.max_side, node.max_pixels)
        clip_end = min(scene.end, scene.start + node.max_clip_seconds)
        name = f"{scene.idx:04d}_{node.max_clip_seconds:g}_{node.max_frames}"
        folder = f"{name}_{tag}" if tag else name
        cache_dir = self.settings.artifacts_dir / "frames" / str(item.id) / folder
        existing = sorted(cache_dir.glob("frame_*.jpg")) if cache_dir.exists() else []
        if len(existing) == node.max_frames:
            return existing
        return media_mod.extract_frames(
            item.path,
            scene.start,
            clip_end,
            node.max_frames,
            cache_dir,
            max_side=node.max_side,
            max_pixels=node.max_pixels,
        )

    def scan_frames(
        self,
        item: MediaItem,
        scene: Scene,
        count: int,
        max_side: int | None,
        max_pixels: int | None,
    ) -> list[Path]:
        """Evenly spaced keyframes covering a scene (for detectors).

        The middle of ``count`` equal slices, so a three-frame scan looks at the
        start, middle and end of the scene. A still image is one frame however
        many were asked for.
        """

        if item.kind is MediaKind.IMAGE:
            return [self._image_frame(item, max_side, max_pixels)]
        positions = [(index + 0.5) / count for index in range(count)]
        return [
            self.frame_for_position(item, scene, position, max_side, max_pixels)
            for position in positions
        ]

    def _image_frame(self, item: MediaItem, max_side: int | None, max_pixels: int | None) -> Path:
        """A still image, downscaled into the artifacts cache when needed."""

        if not max_side and not max_pixels:
            return Path(item.path)
        tag = media_mod.scale_tag(max_side, max_pixels)
        dest = (
            self.settings.artifacts_dir
            / "images"
            / str(item.id)
            / f"{tag}_{int(item.mtime or 0)}.jpg"
        )
        if dest.exists():
            return dest
        return media_mod.resize_image(item.path, dest, max_side=max_side, max_pixels=max_pixels)

    # -- models / request shape -------------------------------------------
    def resolve_model(self, pipeline: Pipeline, node: GraphNode) -> str:
        if getattr(node, "model", None):
            return str(node.model)
        if node.type == "video":
            return (
                pipeline.default_video_model
                or pipeline.default_image_model
                or self.settings.video_model
            )
        if node.type in ("tags", "prompt"):
            return (
                pipeline.default_text_model
                or pipeline.default_image_model
                or self.settings.text_model
            )
        return pipeline.default_image_model or self.settings.image_model

    def reply_prefix(self, pipeline: Pipeline, node: GraphNode) -> str | None:
        """The assistant prefill for a node.

        Nodes that run under a JSON-schema grammar never get one: llama.cpp
        rejects a prefill together with a grammar with HTTP 400.
        """

        if node.type not in ("image", "video", "prompt"):
            return None
        if getattr(node, "use_reply_prefix", True) is False:
            return None
        if getattr(node, "json_schema", None) is not None:
            return None
        return pipeline.reply_prefix or None

    def _extra_body(self, pipeline: Pipeline, node: GraphNode) -> dict[str, Any] | None:
        """Build the extra request fields for llama.cpp.

        Thinking-capable models (Gemma 4, Qwen3, ...) otherwise spend the whole
        ``max_tokens`` budget on their chain of thought and the output is cut
        off. llama.cpp ignores ``enable_thinking`` for templates that do not
        support it, so it is safe to send by default.
        """

        extra: dict[str, Any] = {}
        if self.settings.disable_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        if getattr(node, "json_schema", None) is not None:
            # A JSON-schema grammar constrains every generated token, so a model
            # cannot think first and answer after.
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        node_extra = getattr(node, "extra_body", None)
        if node_extra:
            for key, value in node_extra.items():
                if isinstance(value, dict) and isinstance(extra.get(key), dict):
                    extra[key] = {**extra[key], **value}
                else:
                    extra[key] = value
        return extra or None

    def system_prompt(self, pipeline: Pipeline, node: GraphNode) -> str | None:
        return getattr(node, "system_prompt", None) or pipeline.system_prompt

    def _tag_vocabulary(self) -> list[str]:
        return [tag.name for tag in self.db.list_tags(enabled_only=True, limit=5000)]

    # -- prompt values -----------------------------------------------------
    def prompt_values(
        self,
        item: MediaItem,
        scene: Scene | None,
        *,
        scene_count: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Subject metadata available as ``{placeholders}`` in any template."""

        values: dict[str, Any] = {
            "media_path": item.path,
            "media_name": Path(item.path).name,
            "media_kind": item.kind.value,
            "media_title": item.title or "",
            "duration": round(item.duration or 0.0, 3),
            "width": item.width or 0,
            "height": item.height or 0,
            "count": scene_count if scene_count is not None else item.scene_count,
        }
        if scene is not None:
            values.update(
                {
                    "scene_index": scene.idx,
                    "scene_start": round(scene.start, 3),
                    "scene_end": round(scene.end, 3),
                    "scene_duration": round(scene.end - scene.start, 3),
                }
            )
        if extra:
            values.update(extra)
        return values

    # -- graph execution ---------------------------------------------------
    async def run_scene(
        self,
        item: MediaItem,
        scene: Scene,
        pipeline: Pipeline | None = None,
        *,
        options: RunOptions | None = None,
    ) -> RunStats:
        """Re-run the scene-level part of the graph for one scene."""

        pipeline = pipeline or self.db.get_pipeline()
        run = _MediaRun(self, pipeline, item, options or RunOptions(), scenes=[scene])
        return await run.execute(scene_filter=[scene])

    async def run_media(
        self,
        media_id: int,
        *,
        options: RunOptions | None = None,
        pipeline: Pipeline | None = None,
        prepare: bool = True,
    ) -> RunStats:
        options = options or RunOptions()
        pipeline = pipeline or self.db.get_pipeline()
        item = self.db.get_media(media_id)
        if item is None:
            raise PipelineError(f"media {media_id} not found")
        needs_prepare = (
            options.force
            or item.scene_count == 0
            or item.status is MediaStatus.PENDING
        )
        if prepare and needs_prepare:
            item = await asyncio.to_thread(self.prepare_media, media_id, force=options.force)
        scenes = self.db.list_scenes(media_id)
        self.db.set_media_status(media_id, MediaStatus.RUNNING)
        run = _MediaRun(self, pipeline, item, options, scenes=scenes)
        stats = await run.execute()
        if self.cancelled:
            final = MediaStatus.READY
        elif stats.failed:
            final = MediaStatus.ERROR
        else:
            final = MediaStatus.DONE
        self.db.set_media_status(media_id, final, run.first_error)
        return stats

    async def run(
        self,
        media_ids: Sequence[int] | None = None,
        *,
        options: RunOptions | None = None,
    ) -> RunStats:
        """Run the graph over many media items, one item at a time."""

        options = options or RunOptions()
        pipeline = self.db.get_pipeline()
        if media_ids:
            ids: Iterable[int] = list(media_ids)
        else:
            ids = self.db.iter_media_ids()
        if options.limit:
            ids = islice(ids, options.limit)
        total = RunStats()
        for index, media_id in enumerate(ids):
            if self.cancelled:
                break
            try:
                stats = await self.run_media(media_id, options=options, pipeline=pipeline)
                total.media += 1
                total.scenes += stats.scenes
                total.nodes += stats.nodes
                total.cached += stats.cached
                total.failed += stats.failed
                total.errors.extend(stats.errors)
            except Exception as exc:
                total.failed += 1
                total.errors.append(f"media {media_id}: {exc}")
            self._emit({"type": "media_done", "index": index + 1, "media_id": media_id})
        return total


class _MediaRun:
    """One media item's evaluation of the graph (memoised per subject)."""

    def __init__(
        self,
        runner: GraphRunner,
        pipeline: Pipeline,
        item: MediaItem,
        options: RunOptions,
        *,
        scenes: Sequence[Scene],
    ) -> None:
        self.runner = runner
        self.db = runner.db
        self.pipeline = pipeline
        self.item = item
        self.options = options
        self.scenes = list(scenes)
        self.levels = pipeline.levels()
        #: every output port of a node, per subject (one evaluation fills them all)
        self.memo: dict[tuple[str, int], dict[str, Value]] = {}
        self.failures: dict[tuple[str, int], str] = {}
        self._locks: dict[tuple[str, int], asyncio.Lock] = {}
        self.stats = RunStats(media=1, scenes=len(self.scenes))
        self.first_error: str | None = None
        #: per-scene failure reasons, applied when the run finishes
        self.scene_errors: dict[int, list[str]] = {}
        self._semaphore = asyncio.Semaphore(options.concurrency or runner.settings.concurrency)
        self._wanted = set(options.node_ids) if options.node_ids else None

    # -- helpers -----------------------------------------------------------
    def _subject_key(self, node_id: str, scene: Scene | None) -> tuple[str, int]:
        return (node_id, scene.id if scene is not None else 0)

    def _level(self, node: GraphNode) -> NodeLevel:
        return self.levels[node.id]

    def _wanted_node(self, node: GraphNode) -> bool:
        return self._wanted is None or node.id in self._wanted

    def _forced(self, node: GraphNode) -> bool:
        """Re-run this node even if it is cached.

        ``--force`` re-runs everything, but when the run targets specific nodes
        it only applies to those: refreshing a title must not pay for the four
        captions it reads (they come from the cache unless one is missing).
        """

        return self.options.force and self._wanted_node(node)

    def _record_error(self, node: GraphNode, scene: Scene | None, message: str) -> None:
        text = f"{node.id}: {message}"
        self.stats.failed += 1
        if len(self.stats.errors) < 40:
            self.stats.errors.append(text)
        if self.first_error is None:
            self.first_error = text
        if scene is not None:
            self.scene_errors.setdefault(scene.id, []).append(message)
        self.runner._emit(
            {
                "type": "node_failed",
                "node_id": node.id,
                "level": self._level(node).value,
                "media_id": self.item.id,
                "scene_id": scene.id if scene else None,
                "error": message,
            }
        )

    def _record_done(self, node: GraphNode, scene: Scene | None, *, cached: bool) -> None:
        self.stats.nodes += 1
        if cached:
            self.stats.cached += 1
        self.runner._emit(
            {
                "type": "node_done",
                "node_id": node.id,
                "level": self._level(node).value,
                "media_id": self.item.id,
                "scene_id": scene.id if scene else None,
                "cached": cached,
            }
        )

    def units(self) -> int:
        """How many node evaluations this run will attempt (for progress bars)."""

        total = 0
        for node in self.pipeline.enabled_nodes:
            if not self._wanted_node(node):
                continue
            level = self._level(node)
            if level is NodeLevel.scene:
                total += len(self.scenes)
            else:
                total += 1
        return total

    def _cache_key(self, node: GraphNode, inputs: list[str], rendered: str | None) -> str:
        defaults: dict[str, Any] = {"system_prompt": self.runner.system_prompt(self.pipeline, node)}
        if isinstance(node, (ImageNode, VideoNode)):
            max_side, max_pixels = self.runner._image_limits(node)
            defaults["image"] = [max_side, max_pixels]
        return node_cache_key(
            node,
            self.runner.resolve_model(self.pipeline, node),
            prefix=self.runner.reply_prefix(self.pipeline, node),
            inputs=inputs,
            defaults=defaults,
            rendered=rendered,
        )

    # -- evaluation --------------------------------------------------------
    async def value(self, node_id: str, scene: Scene | None, port: str | None = None) -> Value:
        """One output port of a node for one subject (the first port by default)."""

        values = await self.values(node_id, scene)
        name = port or self.pipeline.node(node_id).spec.outputs[0].name
        value = values.get(name)
        if value is None:
            raise PipelineError(f"{node_id} has no output port {name!r}")
        return value

    async def values(self, node_id: str, scene: Scene | None) -> dict[str, Value]:
        """Resolve every output port of a node for one subject (memoised, in-flight-safe).

        A per-key lock means concurrent consumers of the same value (one
        caption feeding both the tag call and the media block) wait for a single
        model call instead of firing two. A node that has several ports (a
        detector exposes its tags *and* a readable text) computes them together.
        """

        key = self._subject_key(node_id, scene)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        if key in self.failures:
            raise PipelineError(self.failures[key])
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            cached = self.memo.get(key)
            if cached is not None:
                return cached
            if key in self.failures:
                raise PipelineError(self.failures[key])
            node = self.pipeline.node(node_id)
            try:
                values = await self._compute(node, scene)
            except Exception as exc:
                # Remember the failure so a fan-out of dependants does not
                # retry the same broken call; the reason is reported per node.
                self.failures[key] = str(exc)
                raise
            self.memo[key] = values
            return values

    async def _input_value(
        self, node: GraphNode, port_name: str, scene: Scene | None
    ) -> Value | None:
        """Fetch one input, honouring the port's level.

        A port at a lower level than the node is broadcast: the same value is
        used for every subject. Aggregator ports (``combine.items``) are handled
        by the node itself because it needs them per scene, in order.
        """

        edge = self.pipeline.input_for(node.id, port_name)
        if edge is None:
            return None
        port = next(p for p in node.spec.inputs if p.name == port_name)
        if port.level is NodeLevel.scene:
            raise PipelineError(f"{node.id}.{port_name} is a collected port")
        source_level = self._level(self.pipeline.node(edge.source))
        if source_level is NodeLevel.scene:
            if scene is None:
                raise PipelineError(f"{node.id}.{port_name} needs a scene")
            return await self.value(edge.source, scene, edge.source_port)
        return await self.value(edge.source, None, edge.source_port)

    async def _compute(self, node: GraphNode, scene: Scene | None) -> dict[str, Value]:
        if isinstance(node, LiteralNode):
            self._record_done(node, None, cached=False)
            return {"text": Value(node.id, NodeLevel.run, node_cache_key(node, None), node.text)}

        if isinstance(node, NudenetNode):
            return await self._compute_nudenet(node, scene)

        if isinstance(node, TemplateNode):
            value = await self._compute_template(node, scene)
        elif isinstance(node, CombineNode):
            value = await self._compute_combine(node)
        elif isinstance(node, (PromptNode, ImageNode, VideoNode)):
            value = await self._compute_caption(node, scene)
        elif isinstance(node, TagsNode):
            value = await self._compute_tags(node, scene)
        else:
            raise PipelineError(f"node {node.id} cannot be evaluated ({node.type})")
        return {node.spec.outputs[0].name: value}

    async def _compute_template(self, node: TemplateNode, scene: Scene | None) -> Value:
        parts: dict[str, str] = {}
        hashes: list[str] = []
        for port in node.spec.inputs:
            value = await self._input_value(node, port.name, scene)
            parts[port.name] = value.text if value else ""
            if value is not None:
                hashes.append(f"{port.name}:{value.hash}")
        text = render_prompt(node.template, parts)
        text = render_prompt(
            text,
            self.runner.prompt_values(self.item, scene, scene_count=len(self.scenes)),
        )
        key = node_cache_key(node, None, inputs=hashes, rendered=text)
        self._record_done(node, scene, cached=False)
        return Value(node.id, self._level(node), key, text)

    async def _compute_combine(self, node: CombineNode) -> Value:
        edge = self.pipeline.input_for(node.id, "items")
        if edge is None:
            raise PipelineError(f"{node.id}: the items input is not connected")
        blocks: list[str] = []
        hashes: list[str] = []
        for scene in self.scenes:
            value = await self.value(edge.source, scene, edge.source_port)
            if not value.text:
                continue
            hashes.append(f"item:{value.hash}")
            label = format_label(
                node.label,
                index=scene.idx + 1,
                start=scene.start,
                end=scene.end,
                duration=scene.end - scene.start,
                count=len(self.scenes),
            )
            blocks.append(f"{label}\n{value.text}" if label else value.text)
        text = node.separator.join(blocks)
        if node.max_chars and len(text) > node.max_chars:
            share = max(1, node.max_chars // max(1, len(blocks)))
            log.warning(
                "combined block is %d chars; trimming each scene to %d", len(text), share
            )
            text = node.separator.join(
                block if len(block) <= share else block[: share - 1].rstrip() + "…"
                for block in blocks
            )
            text = text[: node.max_chars]
        key = node_cache_key(node, None, inputs=hashes, rendered=text)
        self._record_done(node, None, cached=False)
        return Value(node.id, NodeLevel.media, key, text)

    # -- model calls -------------------------------------------------------
    def _tag_schema(self, node: TagsNode) -> dict[str, Any]:
        if node.json_schema is not None:
            return node.json_schema
        return {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": node.max_tags,
                }
            },
            "required": ["tags"],
            "additionalProperties": False,
        }

    def _cached_row(self, node: GraphNode, scene: Scene | None, key: str) -> Output | None:
        return self.db.get_output(
            scope=self._level(node),
            media_id=self.item.id,
            scene_id=scene.id if scene else None,
            node_id=node.id,
            node_hash=key,
        )

    def _cached(self, node: GraphNode, scene: Scene | None, key: str) -> Value | None:
        row = self._cached_row(node, scene, key)
        if row is None:
            return None
        tags = None
        if row.kind is OutputKind.TAGS and isinstance(row.data, dict):
            confidence = row.data.get("confidence") or {}
            tags = [
                (str(name), confidence.get(str(name)) if isinstance(confidence, dict) else None)
                for name in row.data.get("tags", [])
            ]
        return Value(node.id, row.scope, row.node_hash, row.text, row.kind, tags=tags, output=row)

    # -- detectors ---------------------------------------------------------
    async def _compute_nudenet(
        self, node: NudenetNode, scene: Scene | None
    ) -> dict[str, Value]:
        """Scan a scene with NudeNet and expose the hits as tags *and* as text.

        No model call happens here, so the run works with llama.cpp down; the
        only cost is ONNX inference on CPU (~50 ms a frame).
        """

        if scene is None:
            raise PipelineError(f"{node.id} needs a scene to sample frames from")
        level = self._level(node)
        max_side, max_pixels = self.runner._image_limits(node)
        frames = await asyncio.to_thread(
            self.runner.scan_frames, self.item, scene, node.frames, max_side, max_pixels
        )
        model = nudenet_mod.model_name(node.model_path)
        # The frames themselves take part in the hash: a re-encoded or longer
        # media item invalidates the scan, not just an edit of the node.
        fingerprint = "|".join(
            [
                self.item.path,
                f"{self.item.mtime or 0}",
                f"{scene.start:.3f}-{scene.end:.3f}",
                *(path.name for path in frames),
            ]
        )
        key = node_cache_key(
            node,
            model,
            inputs=[f"scan:{fingerprint}"],
            defaults={"image": [max_side, max_pixels]},
        )
        row = None if self._forced(node) else self._cached_row(node, scene, key)
        if row is not None:
            self._record_done(node, scene, cached=True)
            return self._nudenet_values(node, level, key, row)

        started = time.monotonic()
        pairs = await asyncio.to_thread(
            nudenet_mod.scan,
            frames,
            labels=node.labels,
            min_confidence=node.min_confidence,
            model_path=node.model_path,
            resolution=node.inference_resolution,
        )
        row = self.db.upsert_output(
            scope=level,
            media_id=self.item.id,
            scene_id=scene.id,
            node_id=node.id,
            node_name=node.name or node.id,
            node_type=node.type,
            kind=OutputKind.TAGS,
            node_hash=key,
            text=nudenet_mod.describe(pairs),
            model=model,
            data={
                "tags": [name for name, _ in pairs],
                "confidence": {name: score for name, score in pairs},
                "frames": len(frames),
            },
            latency_ms=int((time.monotonic() - started) * 1000),
        )
        self._record_done(node, scene, cached=False)
        return self._nudenet_values(node, level, key, row)

    def _nudenet_values(
        self, node: NudenetNode, level: NodeLevel, key: str, row: Output
    ) -> dict[str, Value]:
        """The two ports of a detector node, both read from the same saved row."""

        data = row.data if isinstance(row.data, dict) else {}
        confidence = data.get("confidence") or {}
        tags = [
            (str(name), float(confidence[name]) if name in confidence else None)
            for name in data.get("tags", [])
        ]
        return {
            "tags": Value(node.id, level, key, row.text, OutputKind.TAGS, tags=tags, output=row),
            "text": Value(node.id, level, key, row.text, OutputKind.VALUE, output=row),
        }

    async def _compute_caption(
        self, node: PromptNode | ImageNode | VideoNode, scene: Scene | None
    ) -> Value:
        level = self._level(node)
        prompt_value = await self._input_value(node, "prompt", scene)
        if prompt_value is None:
            raise PipelineError(f"{node.id}: the prompt input is not connected")
        prompt = prompt_value.text
        if not prompt.strip():
            raise PipelineError(f"{node.id}: the rendered prompt is empty")

        model = self.runner.resolve_model(self.pipeline, node)
        key = self._cache_key(node, [f"prompt:{prompt_value.hash}"], prompt)
        cached = None if self._forced(node) else self._cached(node, scene, key)
        if cached is not None:
            self._record_done(node, scene, cached=True)
            return cached

        images = await self._frames(node, scene)
        result = await self._chat(
            node,
            scene,
            prompt,
            model,
            [image_to_data_url(path) for path in images],
        )
        output = self.db.upsert_output(
            scope=level,
            media_id=self.item.id,
            scene_id=scene.id if scene else None,
            node_id=node.id,
            node_name=node.name or node.id,
            node_type=node.type,
            kind=OutputKind.CAPTION,
            node_hash=key,
            prompt=prompt,
            model=result.model or model,
            text=result.text,
            usage=result.usage,
            finish_reason=result.finish_reason,
            latency_ms=result.latency_ms,
        )
        self._record_done(node, scene, cached=False)
        return Value(node.id, level, key, result.text, OutputKind.CAPTION, output=output)

    async def _frames(
        self, node: PromptNode | ImageNode | VideoNode, scene: Scene | None
    ) -> list[Path]:
        if isinstance(node, PromptNode):
            return []
        if scene is None:
            raise PipelineError(f"{node.id} needs a scene to take frames from")
        max_side, max_pixels = self.runner._image_limits(node)
        if isinstance(node, ImageNode):
            return [
                await asyncio.to_thread(
                    self.runner.frame_for_position,
                    self.item,
                    scene,
                    node.frame_position,
                    max_side,
                    max_pixels,
                )
            ]
        effective = node.model_copy(update={"max_side": max_side, "max_pixels": max_pixels})
        return await asyncio.to_thread(self.runner.frames_for_video, self.item, scene, effective)

    async def _chat(
        self,
        node: PromptNode | ImageNode | VideoNode,
        scene: Scene | None,
        prompt: str,
        model: str,
        data_urls: list[str],
    ) -> ChatResult:
        """One model call, retrying truncation with a bigger budget."""

        effective = node
        attempt = 0
        while True:
            messages = build_messages(
                prompt=prompt,
                images=data_urls,
                system_prompt=self.runner.system_prompt(self.pipeline, effective),
            )
            _apply_prefix(messages, self.runner.reply_prefix(self.pipeline, effective))
            result = await self.runner.client.chat(
                messages,
                model=model,
                temperature=effective.temperature,
                top_p=effective.top_p,
                max_tokens=effective.max_tokens,
                json_schema=effective.json_schema,
                extra_body=self.runner._extra_body(self.pipeline, effective),
            )
            if not result.text:
                raise PipelineError(f"empty response for node {node.id}")
            if result.finish_reason == "length" and attempt < 3:
                attempt += 1
                prompt_tokens = int((result.usage or {}).get("prompt_tokens", 0) or 0)
                if (
                    isinstance(effective, VideoNode)
                    and effective.max_frames > 1
                    and (prompt_tokens == 0 or prompt_tokens > 2500)
                ):
                    reduced = max(1, effective.max_frames // 2)
                    log.warning(
                        "node %s filled the context window; retrying with %d frames",
                        node.id,
                        reduced,
                    )
                    effective = effective.model_copy(update={"max_frames": reduced})
                    data_urls = [
                        image_to_data_url(path)
                        for path in await self._frames(effective, scene)  # type: ignore[arg-type]
                    ]
                    continue
                if effective.max_tokens < 2048:
                    bumped = min(2048, effective.max_tokens * 2)
                    log.warning(
                        "node %s was truncated; retrying with max_tokens=%d", node.id, bumped
                    )
                    effective = effective.model_copy(update={"max_tokens": bumped})
                    continue
            if result.finish_reason == "length":
                log.warning("node %s is still truncated after retries", node.id)
            return result

    async def _compute_tags(self, node: TagsNode, scene: Scene | None) -> Value:
        level = self._level(node)
        prompt_value = await self._input_value(node, "prompt", scene)
        if prompt_value is None:
            raise PipelineError(f"{node.id}: the prompt input is not connected")
        vocabulary = self.runner._tag_vocabulary()
        prompt = render_prompt(
            prompt_value.text,
            {
                "tag_list": "\n".join(f"- {name}" for name in vocabulary),
                "max_tags": node.max_tags,
            },
        )
        if not prompt.strip():
            raise PipelineError(f"{node.id}: the rendered prompt is empty")

        model = self.runner.resolve_model(self.pipeline, node)
        key = self._cache_key(node, [f"prompt:{prompt_value.hash}"], prompt)
        cached = None if self._forced(node) else self._cached(node, scene, key)
        if cached is not None:
            self._record_done(node, scene, cached=True)
            return cached

        schema = self._tag_schema(node)
        effective = node
        attempt = 0
        while True:
            messages = build_messages(
                prompt=prompt,
                system_prompt=self.runner.system_prompt(self.pipeline, effective),
            )
            result = await self.runner.client.chat(
                messages,
                model=model,
                temperature=effective.temperature,
                top_p=effective.top_p,
                max_tokens=effective.max_tokens,
                json_schema=schema,
                extra_body=self.runner._extra_body(self.pipeline, effective),
            )
            try:
                pairs = parse_tags(
                    result.text,
                    allowed=set(vocabulary) if not effective.allow_new_tags else None,
                    allow_new=effective.allow_new_tags,
                    min_confidence=effective.min_confidence,
                    limit=effective.max_tags,
                )
                break
            except PipelineError:
                if attempt == 0 and effective.max_tokens < 2048:
                    attempt += 1
                    bumped = min(2048, effective.max_tokens * 2)
                    log.warning(
                        "tag node %s returned unusable JSON; retrying with max_tokens=%d",
                        node.id,
                        bumped,
                    )
                    effective = effective.model_copy(update={"max_tokens": bumped})
                    continue
                raise

        output = self.db.upsert_output(
            scope=level,
            media_id=self.item.id,
            scene_id=scene.id if scene else None,
            node_id=node.id,
            node_name=node.name or node.id,
            node_type=node.type,
            kind=OutputKind.TAGS,
            node_hash=key,
            prompt=prompt,
            model=result.model or model,
            text=json.dumps([name for name, _ in pairs]),
            data={
                "tags": [name for name, _ in pairs],
                "confidence": {name: conf for name, conf in pairs if conf is not None},
            },
            usage=result.usage,
            finish_reason=result.finish_reason,
            latency_ms=result.latency_ms,
        )
        self._record_done(node, scene, cached=False)
        return Value(node.id, level, key, output.text, OutputKind.TAGS, tags=pairs, output=output)

    # -- sinks -------------------------------------------------------------
    async def _apply_sink(self, node: StoreTagsNode | StoreFieldNode, scene: Scene | None) -> None:
        if isinstance(node, StoreFieldNode):
            value = await self._input_value(node, "value", scene)
            if value is None or not value.text.strip():
                raise PipelineError(f"{node.id}: the value input is not connected")
            self.db.set_media_field(self.item.id, node.field, value.text.strip())
            self._record_done(node, scene, cached=False)
            return

        value = await self._input_value(node, "tags", scene)
        if value is None or value.tags is None:
            raise PipelineError(f"{node.id}: the tags input is not connected")
        targets = [scene] if scene is not None else self.scenes
        for target in targets:
            self.db.set_scene_tags(
                target.id,
                value.tags,
                source=node.id,
                replace_source=True,
                allow_new=node.allow_new,
                category=node.category,
            )
        self._record_done(node, scene, cached=False)

    # -- driver ------------------------------------------------------------
    async def execute(self, scene_filter: Sequence[Scene] | None = None) -> RunStats:
        """Evaluate the graph for this media item, dependencies first.

        With ``scene_filter`` only the scene-level part runs (a single-scene
        re-caption); anything else it needs is resolved on demand.
        """

        for node in self.pipeline.topological_order():
            if self.runner.cancelled:
                break
            if not node.enabled or not self._wanted_node(node):
                continue
            level = self._level(node)
            if scene_filter is not None and level is not NodeLevel.scene:
                continue
            if level is NodeLevel.scene:
                scenes = list(scene_filter) if scene_filter is not None else self.scenes
                await self._run_per_scene(node, scenes)
            else:
                await self._run_once(node)
        self._flush_scene_status()
        return self.stats

    def _flush_scene_status(self) -> None:
        """Write the final per-scene status once every node had its turn.

        Doing it at the end means a failure is never masked by a later success
        in the same scene.
        """

        for scene in self.scenes:
            errors = self.scene_errors.get(scene.id)
            if errors:
                self.db.update_scene(
                    scene.id, status=SceneStatus.ERROR, error="; ".join(errors)[:500]
                )
            elif self.stats.failed == 0:
                self.db.update_scene(scene.id, status=SceneStatus.DONE, error="")

    async def _run_once(self, node: GraphNode) -> None:
        try:
            if node.spec.sink:
                await self._apply_sink(node, None)  # type: ignore[arg-type]
            else:
                await self.value(node.id, None)
        except Exception as exc:
            self._record_error(node, None, _message(node, exc))

    async def _run_per_scene(self, node: GraphNode, scenes: Sequence[Scene]) -> None:
        async def handle(scene: Scene) -> None:
            async with self._semaphore:
                if self.runner.cancelled:
                    return
                try:
                    if node.spec.sink:
                        await self._apply_sink(node, scene)  # type: ignore[arg-type]
                    else:
                        await self.value(node.id, scene)
                except Exception as exc:
                    self._record_error(node, scene, _message(node, exc))

        await asyncio.gather(*(handle(scene) for scene in scenes))


def _message(node: GraphNode, exc: Exception) -> str:
    """Strip the node-id prefix a nested failure already carries."""

    text = str(exc)
    prefix = f"{node.id}: "
    return text[len(prefix) :] if text.startswith(prefix) else text
