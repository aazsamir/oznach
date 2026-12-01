"""Pydantic models that describe the domain and the captioning pipeline.

The pipeline is user-editable, so these models double as the validation layer
for everything that comes in from the CLI, the HTTP API or the web UI.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STEP_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_\-:.]{0,63}$")


def utcnow() -> datetime:
    return datetime.now(UTC)


def canonical_hash(payload: Any) -> str:
    """Stable sha256 over a JSON-serialisable payload."""

    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class MediaKind(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


class MediaStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


class SceneStatus(str, Enum):
    PENDING = "pending"
    DONE = "done"
    ERROR = "error"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobKind(str, Enum):
    RUN = "run"
    PREPARE = "prepare"
    INGEST = "ingest"
    # Caption a single scene (one or more steps) in the background.
    CAPTION = "caption"


# ---------------------------------------------------------------------------
# Pipeline definition
# ---------------------------------------------------------------------------
class StepBase(BaseModel):
    """Fields shared by every pipeline step."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="stable identifier, unique inside a pipeline")
    name: str = Field(default="", description="human readable label")
    enabled: bool = True
    prompt: str = Field(min_length=1)
    # Overrides ``Pipeline.system_prompt`` for this step only.
    system_prompt: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=1, le=32768)
    # Optional JSON schema for constrained decoding (llama.cpp response_format).
    json_schema: dict[str, Any] | None = None
    # Reuse the outputs of earlier steps as ``{captions}`` in the prompt.
    include_previous_captions: bool = False
    # Extra request fields passed to llama.cpp (e.g. chat_template_kwargs).
    extra_body: dict[str, Any] | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not STEP_ID_RE.match(value):
            raise ValueError("step id must match [a-z0-9][a-z0-9_-]* (max 64 chars)")
        return value


class ImageCaptionStep(StepBase):
    """Caption a single keyframe taken from the scene."""

    type: Literal["image"] = "image"

    # Where inside the scene the keyframe is taken (0.0 = start, 1.0 = end).
    frame_position: float = Field(default=0.5, ge=0.0, le=1.0)
    max_side: int | None = Field(default=None, ge=64, le=8192)
    # Cap on width*height of the frame sent to the model (None = use the
    # ``image_max_pixels`` setting). Roughly 512000 gives ~0.5 MP.
    max_pixels: int | None = Field(default=None, ge=4096, le=16777216)


class VideoCaptionStep(StepBase):
    """Caption a scene as a video segment.

    llama.cpp's OpenAI-compatible endpoint accepts images, so a "video" step
    samples ``max_frames`` stills spread across the segment and sends them as a
    single multi-image message. ``max_clip_seconds`` caps how much of the scene
    is sampled, which is the "max length of the video segment to caption".
    """

    type: Literal["video"] = "video"
    max_clip_seconds: float = Field(default=12.0, gt=0.0, le=600.0)
    max_frames: int = Field(default=4, ge=1, le=64)
    max_side: int | None = Field(default=None, ge=64, le=8192)
    # Per-frame pixel cap; see :class:`ImageCaptionStep`.
    max_pixels: int | None = Field(default=None, ge=4096, le=16777216)


class TagStep(StepBase):
    """Extract danbooru-style tags from a predefined vocabulary.

    ``scope="scene"`` (the default) tags each scene on its own captions.
    ``scope="media"`` runs once per media item, feeding every scene's captions
    into one request, and applies the result to all scenes of that media.
    """

    type: Literal["tags"] = "tags"
    scope: Literal["scene", "media"] = "scene"
    max_tags: int = Field(default=20, ge=1, le=200)
    allow_new_tags: bool = False
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


CaptionStep = Annotated[
    ImageCaptionStep | VideoCaptionStep | TagStep,
    Field(discriminator="type"),
]


class SceneDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # ffmpeg scene score threshold (0..1); lower = more cuts.
    threshold: float = Field(default=0.1, gt=0.0, le=1.0)
    min_scene_seconds: float = Field(default=1.0, ge=0.0)
    # Scenes longer than this are split into equal chunks (None = never).
    max_scene_seconds: float | None = Field(default=None, gt=0.0)
    skip_start_seconds: float = Field(default=0.0, ge=0.0)
    skip_end_seconds: float = Field(default=0.0, ge=0.0)


class Pipeline(BaseModel):
    """A complete, user-editable captioning pipeline."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="default", min_length=1)
    version: int = Field(default=1, ge=1)
    notes: str = ""
    scene_detection: SceneDetection = Field(default_factory=SceneDetection)
    steps: list[CaptionStep] = Field(min_length=1)
    # Applied to every step; a step's own ``system_prompt`` wins.
    system_prompt: str | None = None
    # Assistant prefill for every image/video step: the reply is forced to start
    # with this text. It pins the output format, and it stops models from
    # opening with "I cannot fulfill this request" (llama.cpp continues the
    # message instead of letting the model choose its opening tokens). Steps
    # that run under a JSON-schema grammar (tag steps) never get one, because
    # llama.cpp rejects that combination.
    reply_prefix: str | None = None
    default_image_model: str | None = None
    default_video_model: str | None = None
    default_text_model: str | None = None

    @model_validator(mode="after")
    def _validate_steps(self) -> Pipeline:
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"duplicate step id: {step.id}")
            seen.add(step.id)
        return self

    def step(self, step_id: str) -> CaptionStep:
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(step_id)

    @property
    def enabled_steps(self) -> list[CaptionStep]:
        return [step for step in self.steps if step.enabled]

    def caption_steps(self) -> list[CaptionStep]:
        return [s for s in self.steps if s.enabled and s.type != "tags"]

    def tag_steps(self) -> list[TagStep]:
        return [s for s in self.steps if s.enabled and s.type == "tags"]


# ---------------------------------------------------------------------------
# Pipeline hashing / caching
# ---------------------------------------------------------------------------
def step_cache_key(
    step: CaptionStep,
    resolved_model: str,
    *,
    prefix: str | None = None,
    inputs: str | None = None,
) -> str:
    """Hash of everything that influences the model output of a step.

    ``prefix`` is the pipeline-wide prefill; it is not part of the step, but it
    changes the reply, so it belongs in the key. ``inputs`` carries text the step
    reads from outside itself (a media-wide tag step consumes every scene's
    captions), hashed so a caption edit invalidates the result.
    """

    payload = step.model_dump(mode="json")
    # Cosmetic / bookkeeping fields do not change the output.
    for key in ("name", "enabled", "include_previous_captions"):
        payload.pop(key, None)
    payload["resolved_model"] = resolved_model
    payload["prefix"] = prefix
    payload["inputs"] = hashlib.sha256(inputs.encode()).hexdigest() if inputs else None
    return canonical_hash(payload)


# ---------------------------------------------------------------------------
# Media / scenes / captions
# ---------------------------------------------------------------------------
class MediaItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    path: str
    kind: MediaKind
    size: int | None = None
    mtime: float | None = None
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    codec: str | None = None
    status: MediaStatus = MediaStatus.PENDING
    error: str | None = None
    scene_count: int = 0
    caption_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class Scene(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    media_id: int
    idx: int
    start: float
    end: float
    keyframe: str | None = None
    status: SceneStatus = SceneStatus.PENDING
    error: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class Caption(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    scene_id: int
    step_id: str
    step_name: str | None = None
    step_hash: str
    method: str
    prompt: str
    model: str | None = None
    text: str
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    latency_ms: int | None = None
    created_at: datetime | None = None


class Tag(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    category: str | None = None
    description: str | None = None
    enabled: bool = True


class SceneTag(BaseModel):
    tag: Tag
    confidence: float | None = None
    source: str | None = None


class SceneDetail(Scene):
    captions: list[Caption] = Field(default_factory=list)
    tags: list[SceneTag] = Field(default_factory=list)


class MediaDetail(MediaItem):
    scenes: list[SceneDetail] = Field(default_factory=list)


class Job(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: JobKind
    params: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = JobStatus.QUEUED
    total: int = 0
    done: int = 0
    failed: int = 0
    error: str | None = None
    # Free-form summary written when the job ends (ids, counts, per-item errors).
    result: dict[str, Any] | None = None
    cancel_requested: bool = False
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def progress(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(1.0, (self.done + self.failed) / self.total)


class Stats(BaseModel):
    media: int = 0
    media_done: int = 0
    media_error: int = 0
    scenes: int = 0
    captions: int = 0
    tags: int = 0
    scene_tags: int = 0


# ---------------------------------------------------------------------------
# Export rows
# ---------------------------------------------------------------------------
class ExportCaption(BaseModel):
    step_id: str
    method: str
    text: str
    model: str | None = None
    finish_reason: str | None = None


class ExportScene(BaseModel):
    index: int
    start: float
    end: float
    duration: float
    captions: list[ExportCaption] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class ExportRow(BaseModel):
    """One exported media item, shaped for dataset training/analysis."""

    media_id: int
    path: str
    kind: MediaKind
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    scenes: list[ExportScene] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    """Paths to ingest; a path may be a file or a directory."""

    paths: list[str] = Field(min_length=1)
    recursive: bool = False
    extensions: list[str] | None = None


class IngestJobRequest(IngestRequest):
    """Ingest and, optionally, keep going: detect scenes, then caption."""

    prepare: bool = True
    caption: bool = False
    force: bool = False
    step_ids: list[str] | None = None


class CaptionJobRequest(BaseModel):
    """Caption one file, by path or by an already ingested media id."""

    path: str | None = None
    media_id: int | None = None
    # Only used when ingesting ``path``.
    prepare: bool = True
    force: bool = False
    step_ids: list[str] | None = None

    @model_validator(mode="after")
    def _one_target(self) -> CaptionJobRequest:
        if (self.path is None) == (self.media_id is None):
            raise ValueError("send exactly one of 'path' or 'media_id'")
        return self


class RunRequest(BaseModel):
    media_ids: list[int] | None = None
    force: bool = False
    limit: int | None = Field(default=None, ge=1)


class TagUpsert(BaseModel):
    name: str
    category: str | None = None
    description: str | None = None
    enabled: bool = True

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        value = value.strip().lower().replace(" ", "_")
        if not TAG_RE.match(value):
            raise ValueError("tag name must be lowercase snake_case")
        return value


class TagUpdate(BaseModel):
    """Partial tag update; only the fields you send are written."""

    name: str | None = None
    category: str | None = None
    description: str | None = None
    enabled: bool | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower().replace(" ", "_")
        if not TAG_RE.match(value):
            raise ValueError("tag name must be lowercase snake_case")
        return value


class TagBulkUpsert(BaseModel):
    tags: list[TagUpsert]
    replace: bool = False
