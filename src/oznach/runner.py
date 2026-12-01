"""The captioning engine.

:class:`PipelineRunner` turns a media item into scenes and captions by walking
the user-editable pipeline. It is transport agnostic: the CLI and the API both
call into it, and tests inject a fake llama.cpp client.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

from . import media as media_mod
from .config import Settings
from .db import Database
from .llamacpp import ChatResult, LlamaClient, build_messages, image_to_data_url
from .schemas import (
    CaptionStep,
    ImageCaptionStep,
    MediaItem,
    MediaKind,
    MediaStatus,
    Pipeline,
    Scene,
    SceneDetection,
    SceneStatus,
    TagStep,
    VideoCaptionStep,
    step_cache_key,
)

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict[str, Any]], None]

_PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")

# A media-wide tag step puts every scene's captions in one request, so long
# videos can outgrow the model's context window. Past this many characters the
# blocks are trimmed evenly, keeping every scene represented.
MEDIA_CAPTION_BUDGET = 12_000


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
    step_ids: list[str] | None = None
    limit: int | None = None
    concurrency: int | None = None


@dataclass(slots=True)
class RunStats:
    media: int = 0
    scenes: int = 0
    captions: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


def render_prompt(template: str, values: dict[str, Any]) -> str:
    """Replace ``{placeholders}`` without touching other braces.

    Prompts frequently contain JSON examples, so plain ``str.format`` would be
    a footgun. Only known keys are substituted; anything else is left alone.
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
    """Turn a tag-step response into ``(name, confidence)`` pairs."""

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


class PipelineRunner:
    """Executes a pipeline over media items."""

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
            and item.status
            in (
                MediaStatus.READY,
                MediaStatus.DONE,
            )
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
    def _image_limits(self, step: CaptionStep) -> tuple[int | None, int | None]:
        """Effective ``(max_side, max_pixels)`` for a step.

        Per-step values win; unset ones fall back to the settings, and 0 means
        "no cap" in both places.
        """
        max_side = step.max_side if step.max_side is not None else self.settings.max_side
        max_pixels = (
            step.max_pixels if step.max_pixels is not None else self.settings.image_max_pixels
        )
        return (max_side or None), (max_pixels or None)

    def reply_prefix(self, pipeline: Pipeline, step: CaptionStep) -> str | None:
        """The assistant prefill for a step.

        Comes from the pipeline. Steps that run under a JSON-schema grammar (tag
        steps, or any step with its own ``json_schema``) never get one:
        llama.cpp rejects a prefill together with a grammar with HTTP 400.
        """
        if step.type == "tags" or step.json_schema is not None:
            return None
        return pipeline.reply_prefix or None

    def effective_step(self, pipeline: Pipeline, step: CaptionStep) -> CaptionStep:
        """Bake the pipeline-wide defaults and the resize budget into the step.

        The cache key is a hash of the step, so this also makes a change of
        ``image_max_pixels`` or the pipeline's ``system_prompt`` invalidate
        captions produced under the old values.
        """
        updates: dict[str, Any] = {}
        system_prompt = step.system_prompt or pipeline.system_prompt
        if system_prompt != step.system_prompt:
            updates["system_prompt"] = system_prompt
        if step.type in ("image", "video"):
            max_side, max_pixels = self._image_limits(step)
            updates["max_side"] = max_side
            updates["max_pixels"] = max_pixels
        return step.model_copy(update=updates) if updates else step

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

    def frames_for_video(self, item: MediaItem, scene: Scene, step: VideoCaptionStep) -> list[Path]:
        if item.kind is MediaKind.IMAGE:
            return self._image_frames(item, step)
        tag = media_mod.scale_tag(step.max_side, step.max_pixels)
        clip_end = min(scene.end, scene.start + step.max_clip_seconds)
        name = f"{scene.idx:04d}_{step.max_clip_seconds:g}_{step.max_frames}"
        folder = f"{name}_{tag}" if tag else name
        cache_dir = self.settings.artifacts_dir / "frames" / str(item.id) / folder
        existing = sorted(cache_dir.glob("frame_*.jpg")) if cache_dir.exists() else []
        if len(existing) == step.max_frames:
            return existing
        return media_mod.extract_frames(
            item.path,
            scene.start,
            clip_end,
            step.max_frames,
            cache_dir,
            max_side=step.max_side,
            max_pixels=step.max_pixels,
        )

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

    def _image_frames(self, item: MediaItem, step: VideoCaptionStep) -> list[Path]:
        """A still image feeding a video step: one frame, one sample."""

        return [self._image_frame(item, step.max_side, step.max_pixels)]

    # -- prompts -----------------------------------------------------------
    def _tag_vocabulary(self) -> list[str]:
        return [tag.name for tag in self.db.list_tags(enabled_only=True, limit=5000)]

    def _media_captions_text(self, scenes: Sequence[Scene], skip: set[str]) -> str:
        """All scenes' captions, labelled, for a media-wide tag step.

        Captions produced by media-scope steps are skipped: otherwise the tag
        step would read its own previous output and never hit the cache again.
        """

        blocks: list[str] = []
        for scene in scenes:
            text = self._scene_captions_text(scene.id, skip=skip)
            if not text:
                continue
            blocks.append(f"Scene {scene.idx + 1} ({scene.start:.1f}s-{scene.end:.1f}s):\n{text}")
        total = sum(len(block) for block in blocks)
        if total > MEDIA_CAPTION_BUDGET and blocks:
            share = MEDIA_CAPTION_BUDGET // len(blocks)
            log.warning(
                "media tag prompt is %d chars; trimming each scene to %d to stay in context",
                total,
                share,
            )
            blocks = [
                block if len(block) <= share else block[: max(0, share - 1)].rstrip() + "…"
                for block in blocks
            ]
        return "\n\n".join(blocks)

    def _scene_captions_text(self, scene_id: int, *, skip: set[str] | None = None) -> str:
        captions = [
            caption
            for caption in self.db.get_captions(scene_id)
            if not skip or caption.step_id not in skip
        ]
        if not captions:
            return ""
        lines = []
        for caption in captions:
            label = caption.step_name or caption.step_id
            lines.append(f"- {label}: {caption.text}")
        return "\n".join(lines)

    def _prompt_values(
        self,
        item: MediaItem,
        scene: Scene,
        step: CaptionStep,
        tags: list[str],
        *,
        captions: str | None = None,
    ) -> dict[str, Any]:
        if captions is not None:
            previous = captions
        else:
            previous = self._scene_captions_text(scene.id) if step.include_previous_captions else ""
        return {
            "media_path": item.path,
            "media_name": Path(item.path).name,
            "media_kind": item.kind.value,
            "scene_index": scene.idx,
            "scene_start": round(scene.start, 3),
            "scene_end": round(scene.end, 3),
            "scene_duration": round(scene.end - scene.start, 3),
            "captions": previous,
            "caption": previous,
            "tag_list": "\n".join(f"- {name}" for name in tags),
            "max_tags": getattr(step, "max_tags", 20),
        }

    def _resolve_model(self, pipeline: Pipeline, step: CaptionStep) -> str:
        if step.type == "video":
            model = (
                pipeline.default_video_model
                or pipeline.default_image_model
                or self.settings.video_model
            )
        elif step.type == "tags":
            model = (
                pipeline.default_text_model
                or pipeline.default_image_model
                or self.settings.text_model
            )
        else:
            model = pipeline.default_image_model or self.settings.image_model
        return model

    # -- captioning --------------------------------------------------------
    async def caption_scene(
        self,
        item: MediaItem,
        scene: Scene,
        pipeline: Pipeline,
        *,
        options: RunOptions | None = None,
    ) -> list[str]:
        """Run all enabled steps on one scene, returning caption step ids."""

        options = options or RunOptions()
        done: list[str] = []
        steps = [
            step
            for step in pipeline.enabled_steps
            if (options.step_ids is None or step.id in options.step_ids)
            and not self._is_media_step(step)
        ]
        total = len(steps)
        errors: list[str] = []
        for index, step in enumerate(steps, start=1):
            if self.cancelled:
                break
            model = self._resolve_model(pipeline, step)
            # ``effective`` carries the pipeline-wide system prompt and the
            # resolved resize budget, so the cache key changes with either.
            effective = self.effective_step(pipeline, step)
            prefix = self.reply_prefix(pipeline, step)
            key = step_cache_key(effective, model, prefix=prefix)
            if not options.force and self.db.get_caption(scene.id, step.id, key):
                done.append(step.id)
                self._emit_step("caption_step_done", scene, step, index, total, cached=True)
                continue
            self._emit_step("caption_step_start", scene, step, index, total)
            try:
                await self._run_step(item, scene, effective, prefix, model, key)
            except Exception as exc:
                # One broken step (bad frame, model error, ...) must not throw
                # away the captions the other steps already produced.
                message = f"{step.id}: {exc}"
                errors.append(message)
                self.db.update_scene(scene.id, status=SceneStatus.ERROR, error=message)
                self._emit_step("caption_step_failed", scene, step, index, total, error=str(exc))
                continue
            done.append(step.id)
            self._emit_step("caption_step_done", scene, step, index, total)
        if errors:
            self.db.update_scene(scene.id, status=SceneStatus.ERROR, error="; ".join(errors))
            raise PipelineError("; ".join(errors))
        if not self.cancelled and len(done) == len(steps):
            self.db.update_scene(scene.id, status=SceneStatus.DONE, error="")
        return done

    @staticmethod
    def _is_media_step(step: CaptionStep) -> bool:
        """Steps that run once per media item instead of once per scene."""

        return step.type == "tags" and getattr(step, "scope", "scene") == "media"

    def media_steps(self, pipeline: Pipeline, options: RunOptions | None = None) -> list[TagStep]:
        options = options or RunOptions()
        return [
            step
            for step in pipeline.enabled_steps
            if isinstance(step, TagStep)
            and self._is_media_step(step)
            and (options.step_ids is None or step.id in options.step_ids)
        ]

    def _emit_step(
        self,
        kind: str,
        scene: Scene,
        step: CaptionStep,
        index: int,
        total: int,
        *,
        cached: bool = False,
        error: str | None = None,
    ) -> None:
        """Report per-step progress for a single scene (used by caption jobs)."""

        self._emit(
            {
                "type": kind,
                "scene_id": scene.id,
                "media_id": scene.media_id,
                "step_id": step.id,
                "step_name": step.name,
                "index": index,
                "total": total,
                "error": error,
                "cached": cached,
            }
        )

    async def _run_step(
        self,
        item: MediaItem,
        scene: Scene,
        step: CaptionStep,
        prefix: str | None,
        model: str,
        key: str,
    ) -> None:
        if step.type == "tags":
            await self._run_tag_step(item, scene, step, model, key)
            return
        await self._run_caption_step(item, scene, step, prefix, model, key)

    def _extra_body(self, step: CaptionStep) -> dict[str, Any] | None:
        """Build the extra request fields for llama.cpp.

        Thinking-capable models (Gemma 4, Qwen3, ...) otherwise spend the whole
        ``max_tokens`` budget on their chain of thought and the caption is cut
        off. llama.cpp ignores ``enable_thinking`` for templates that do not
        support it, so it is safe to send by default.
        """

        extra: dict[str, Any] = {}
        if self.settings.disable_thinking:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        if step.json_schema is not None:
            # A JSON-schema grammar constrains every generated token, so a
            # model cannot think first and answer after: thinking models burn
            # the budget on prose that the grammar then rejects as invalid JSON.
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        if step.extra_body:
            for key, value in step.extra_body.items():
                if isinstance(value, dict) and isinstance(extra.get(key), dict):
                    extra[key] = {**extra[key], **value}
                else:
                    extra[key] = value
        return extra or None

    async def _run_caption_step(
        self,
        item: MediaItem,
        scene: Scene,
        step: ImageCaptionStep | VideoCaptionStep,
        prefix: str | None,
        model: str,
        key: str,
    ) -> None:
        effective = step
        attempt = 0
        while True:
            if effective.type == "image":
                frame = await asyncio.to_thread(
                    self.frame_for_position,
                    item,
                    scene,
                    effective.frame_position,
                    effective.max_side,
                    effective.max_pixels,
                )
                images = [frame]
            else:
                images = await asyncio.to_thread(self.frames_for_video, item, scene, effective)
            prompt = render_prompt(
                effective.prompt,
                self._prompt_values(item, scene, effective, []),
            )
            data_urls = [image_to_data_url(path) for path in images]
            messages = build_messages(
                prompt=prompt,
                images=data_urls,
                system_prompt=effective.system_prompt,
            )
            _apply_prefix(messages, prefix)
            result = await self.client.chat(
                messages,
                model=model,
                temperature=effective.temperature,
                top_p=effective.top_p,
                max_tokens=effective.max_tokens,
                json_schema=effective.json_schema,
                extra_body=self._extra_body(effective),
            )
            if not result.text:
                raise PipelineError(f"empty response for step {step.id}")
            if result.finish_reason == "length" and attempt < 3:
                attempt += 1
                prompt_tokens = int((result.usage or {}).get("prompt_tokens", 0) or 0)
                if (
                    effective.type == "video"
                    and effective.max_frames > 1
                    and (prompt_tokens == 0 or prompt_tokens > 2500)
                ):
                    reduced = max(1, effective.max_frames // 2)
                    log.warning(
                        "step %s filled the context window; retrying with %d frames",
                        step.id,
                        reduced,
                    )
                    effective = effective.model_copy(update={"max_frames": reduced})
                    continue
                if effective.max_tokens < 2048:
                    bumped = min(2048, effective.max_tokens * 2)
                    log.warning(
                        "step %s was truncated; retrying with max_tokens=%d",
                        step.id,
                        bumped,
                    )
                    effective = effective.model_copy(update={"max_tokens": bumped})
                    continue
            if result.finish_reason == "length":
                log.warning("step %s is still truncated after retries", step.id)
            break
        self.db.upsert_caption(
            scene.id,
            step_id=step.id,
            step_name=step.name or step.id,
            step_hash=key,
            method=step.type,
            prompt=prompt,
            model=result.model or model,
            text=result.text,
            usage=result.usage,
            finish_reason=result.finish_reason,
            latency_ms=result.latency_ms,
        )
        self.db.update_scene(scene.id, status=SceneStatus.DONE, error="")

    async def _tag_request(
        self,
        item: MediaItem,
        scene: Scene,
        step: TagStep,
        model: str,
        *,
        captions: str | None = None,
    ) -> tuple[list[tuple[str, float | None]], ChatResult, str]:
        """Ask the model for tags and parse them.

        Returns ``(pairs, result, prompt)``; applying them is the caller's job,
        because a scene-scoped step touches one scene and a media-scoped one
        touches all of them.
        """

        vocabulary = self._tag_vocabulary()
        effective = step
        attempt = 0
        while True:
            prompt = render_prompt(
                effective.prompt,
                self._prompt_values(item, scene, effective, vocabulary, captions=captions),
            )
            schema = effective.json_schema or {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": effective.max_tags,
                    }
                },
                "required": ["tags"],
                "additionalProperties": False,
            }
            messages = build_messages(prompt=prompt, system_prompt=effective.system_prompt)
            result = await self.client.chat(
                messages,
                model=model,
                temperature=effective.temperature,
                top_p=effective.top_p,
                max_tokens=effective.max_tokens,
                json_schema=schema,
                extra_body=self._extra_body(effective),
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
                        "tag step %s returned unusable JSON; retrying with max_tokens=%d",
                        step.id,
                        bumped,
                    )
                    effective = effective.model_copy(update={"max_tokens": bumped})
                    continue
                raise
        return pairs, result, prompt

    async def _run_tag_step(
        self,
        item: MediaItem,
        scene: Scene,
        step: TagStep,
        model: str,
        key: str,
    ) -> None:
        pairs, result, prompt = await self._tag_request(item, scene, step, model)
        self.db.set_scene_tags(
            scene.id,
            pairs,
            source=step.id,
            replace_source=True,
            allow_new=step.allow_new_tags,
        )
        self.db.upsert_caption(
            scene.id,
            step_id=step.id,
            step_name=step.name or step.id,
            step_hash=key,
            method="tags",
            prompt=prompt,
            model=result.model or model,
            text=json.dumps([name for name, _ in pairs]),
            usage=result.usage,
            finish_reason=result.finish_reason,
            latency_ms=result.latency_ms,
        )
        self.db.update_scene(scene.id, status=SceneStatus.DONE, error="")

    # -- whole media -------------------------------------------------------
    async def run_media_tags(
        self,
        item: MediaItem,
        pipeline: Pipeline,
        *,
        options: RunOptions | None = None,
    ) -> list[str]:
        """Run every media-scoped tag step once, over all of the media's captions.

        One request per step instead of one per scene. The tags are written to
        every scene (so per-scene exports and the UI keep working) and the raw
        response is stored as a caption on the first scene.
        """

        options = options or RunOptions()
        steps = self.media_steps(pipeline, options)
        if not steps:
            return []
        scenes = self.db.list_scenes(item.id)
        if not scenes:
            raise PipelineError(f"media {item.id} has no scenes to tag")
        anchor = scenes[0]
        captions = self._media_captions_text(
            scenes, skip={media_step.id for media_step in self.media_steps(pipeline)}
        )
        done: list[str] = []
        for index, step in enumerate(steps, start=1):
            if self.cancelled:
                break
            model = self._resolve_model(pipeline, step)
            effective = self.effective_step(pipeline, step)
            key = step_cache_key(effective, model, inputs=captions)
            if not options.force and self.db.get_caption(anchor.id, step.id, key):
                done.append(step.id)
                self._emit_step("caption_step_done", anchor, step, index, len(steps), cached=True)
                continue
            self._emit_step("caption_step_start", anchor, step, index, len(steps))
            try:
                pairs, result, prompt = await self._tag_request(
                    item, anchor, effective, model, captions=captions
                )
            except Exception as exc:
                self._emit_step(
                    "caption_step_failed", anchor, step, index, len(steps), error=str(exc)
                )
                raise
            for scene in scenes:
                self.db.set_scene_tags(
                    scene.id,
                    pairs,
                    source=step.id,
                    replace_source=True,
                    allow_new=step.allow_new_tags,
                )
            self.db.upsert_caption(
                anchor.id,
                step_id=step.id,
                step_name=step.name or step.id,
                step_hash=key,
                method="tags",
                prompt=prompt,
                model=result.model or model,
                text=json.dumps([name for name, _ in pairs]),
                usage=result.usage,
                finish_reason=result.finish_reason,
                latency_ms=result.latency_ms,
            )
            done.append(step.id)
            self._emit_step("caption_step_done", anchor, step, index, len(steps))
        return done

    async def run_media(
        self,
        media_id: int,
        *,
        options: RunOptions | None = None,
        pipeline: Pipeline | None = None,
    ) -> RunStats:
        options = options or RunOptions()
        pipeline = pipeline or self.db.get_pipeline()
        stats = RunStats(media=1)
        item = self.db.get_media(media_id)
        if item is None:
            raise PipelineError(f"media {media_id} not found")

        if options.force or item.scene_count == 0 or item.status is MediaStatus.PENDING:
            item = await asyncio.to_thread(self.prepare_media, media_id, force=options.force)
        scenes = self.db.list_scenes(media_id)
        stats.scenes = len(scenes)

        self.db.set_media_status(media_id, MediaStatus.RUNNING)
        semaphore = asyncio.Semaphore(options.concurrency or self.settings.concurrency)

        async def handle(scene: Scene) -> None:
            async with semaphore:
                if self.cancelled:
                    return
                try:
                    await self.caption_scene(item, scene, pipeline, options=options)
                    stats.captions += 1
                except Exception as exc:
                    stats.failed += 1
                    stats.errors.append(f"scene {scene.id}: {exc}")
                    self._emit({"type": "scene_error", "scene_id": scene.id, "error": str(exc)})

        await asyncio.gather(*(handle(scene) for scene in scenes))
        if not self.cancelled and self.media_steps(pipeline, options):
            try:
                await self.run_media_tags(item, pipeline, options=options)
            except Exception as exc:
                stats.failed += 1
                stats.errors.append(f"tags: {exc}")
                self._emit({"type": "media_tags_error", "media_id": media_id, "error": str(exc)})
        if self.cancelled:
            final = MediaStatus.READY
        elif stats.failed:
            final = MediaStatus.ERROR
        else:
            final = MediaStatus.DONE
        self.db.set_media_status(media_id, final)
        return stats

    async def run(
        self,
        media_ids: Sequence[int] | None = None,
        *,
        options: RunOptions | None = None,
    ) -> RunStats:
        """Run the pipeline over many media items."""

        options = options or RunOptions()
        pipeline = self.db.get_pipeline()
        if media_ids:
            ids: Iterable[int] = list(media_ids)
        else:
            ids = self.db.iter_media_ids()
        if options.limit:
            ids = islice(ids, options.limit)
        total = RunStats()
        seen = 0
        for index, media_id in enumerate(ids):
            if self.cancelled:
                break
            seen = index + 1
            try:
                stats = await self.run_media(media_id, options=options, pipeline=pipeline)
                total.media += stats.media
                total.scenes += stats.scenes
                total.captions += stats.captions
                total.failed += stats.failed
                total.errors.extend(stats.errors)
            except Exception as exc:
                total.failed += 1
                total.errors.append(f"media {media_id}: {exc}")
            self._emit(
                {
                    "type": "media_done",
                    "index": seen,
                    "media_id": media_id,
                }
            )
        return total
