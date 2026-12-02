"""Pydantic models that describe the domain and the captioning graph.

The pipeline is a graph (nodes + typed edges), not a list, so these models
double as the validation layer for everything that comes from the CLI, the HTTP
API or the web UI: a graph that loads is a graph that runs.

Three ideas carry the whole design:

``level``
    Every value in the graph lives at one of three levels — ``run`` (constant
    for the whole run), ``media`` (one value per media item) or ``scene`` (one
    value per scene). A node's level is derived from its inputs, so a node wired
    to a scene-level caption is evaluated once per scene while the same wiring
    with run-level inputs is evaluated once. Nobody declares batching by hand.

``ports``
    Edges are typed (``text`` or ``tags``). A node may consume values from a
    *lower* level than its own (they are broadcast), never from a higher one.
    ``combine`` is the one explicit aggregator: it consumes many scene values
    and collapses them into one media value.

``hashes``
    A node's cache key is a hash of its config, the resolved model, the
    pipeline-wide prefix and the hashes of its inputs. Editing a prompt changes
    only that node and what depends on it.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .nudenet import NUDENET_DEFAULT_LABELS, NUDENET_LABELS

NODE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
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
    # Caption a single scene (or one media item) in the background.
    CAPTION = "caption"


# ---------------------------------------------------------------------------
# Graph primitives
# ---------------------------------------------------------------------------
class NodeLevel(str, Enum):
    """How many values a node produces: one per run, per media or per scene."""

    run = "run"
    media = "media"
    scene = "scene"


LEVEL_RANK: dict[NodeLevel, int] = {
    NodeLevel.run: 0,
    NodeLevel.media: 1,
    NodeLevel.scene: 2,
}
RANK_LEVEL: dict[int, str] = {rank: level.value for level, rank in LEVEL_RANK.items()}


class PortType(str, Enum):
    TEXT = "text"
    TAGS = "tags"


class OutputKind(str, Enum):
    """What a node's persisted result represents."""

    #: plumbing (literals, templates, combined blocks) — not shown as captions
    VALUE = "value"
    #: a caption: shown per scene / per media in the UI and the export
    CAPTION = "caption"
    #: a JSON list of tag names, mirrored into ``scene_tags`` by a sink
    TAGS = "tags"


class Port(BaseModel):
    """A typed input or output socket."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: PortType
    #: Overrides the level this port carries; ``combine`` uses it to collect
    #: scene values while the node itself is media-level.
    level: NodeLevel | None = None
    optional: bool = False
    description: str = ""


class Widget(BaseModel):
    """One editable field, mirrored by the web UI's side panel."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: Literal["text", "textarea", "number", "combo", "toggle", "json", "multi"]
    default: Any = None
    label: str = ""
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    #: Combo choices, or the checkboxes of a ``multi`` widget.
    options: list[str] | None = None


class NodeType(BaseModel):
    """Static description of a node kind (served at ``GET /api/pipeline/node-types``)."""

    model_config = ConfigDict(frozen=True)

    type: str
    label: str
    group: str
    description: str = ""
    inputs: list[Port] = Field(default_factory=list)
    outputs: list[Port] = Field(default_factory=list)
    #: Levels this node can live at. One entry = fixed level.
    levels: list[NodeLevel]
    #: True when the node collapses its (scene-level) input into a media value.
    aggregates: bool = False
    #: True for terminal nodes that write to the database.
    sink: bool = False
    #: What kind of record the node produces.
    output_kind: OutputKind = OutputKind.VALUE
    widgets: list[Widget] = Field(default_factory=list)

    @property
    def max_level(self) -> NodeLevel:
        return max(self.levels, key=lambda level: LEVEL_RANK[level])

    @property
    def min_level(self) -> NodeLevel:
        return min(self.levels, key=lambda level: LEVEL_RANK[level])


def _llm_widgets(*extra: Widget) -> list[Widget]:
    return [
        Widget(
            name="system_prompt",
            kind="textarea",
            default=None,
            label="System prompt",
            help="Overrides the pipeline-wide system prompt for this node.",
        ),
        Widget(name="temperature", kind="number", default=0.2, minimum=0.0, maximum=2.0, step=0.05),
        Widget(name="top_p", kind="number", default=None, minimum=0.0, maximum=1.0, step=0.05),
        Widget(name="max_tokens", kind="number", default=1024, minimum=1, maximum=32768, step=64),
        Widget(name="model", kind="text", default=None, label="Model override"),
        Widget(
            name="use_reply_prefix",
            kind="toggle",
            default=True,
            label="Reply prefix",
            help=(
                "Send the pipeline's assistant prefill. Turn it off for nodes whose "
                "answer is not prose in that voice (a title, a label)."
            ),
        ),
        *extra,
        Widget(
            name="json_schema",
            kind="json",
            default=None,
            label="JSON schema",
            help="Constrains generation (llama.cpp response_format).",
        ),
        Widget(name="extra_body", kind="json", default=None, label="Extra request fields"),
    ]


_MAX_SIDE = Widget(
    name="max_side",
    kind="number",
    default=None,
    minimum=64,
    maximum=8192,
    label="Max side (px)",
    help="Longer edge of the frame sent to the model; empty = use the setting.",
)
_MAX_PIXELS = Widget(
    name="max_pixels",
    kind="number",
    default=None,
    minimum=4096,
    maximum=16777216,
    label="Max pixels",
    help="width*height cap for each frame; empty = use the setting.",
)

NODE_TYPES: list[NodeType] = [
    NodeType(
        type="literal",
        label="Text",
        group="source",
        description="A constant piece of text: a prompt, a header, instructions.",
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.run],
        widgets=[
            Widget(name="text", kind="textarea", default="", label="Text"),
        ],
    ),
    NodeType(
        type="template",
        label="Template",
        group="source",
        description=(
            "Fills {a}, {b}, {c} and {d} from the connected inputs. Use it to "
            "compose several pieces of text, or to add a fixed prefix to a value."
        ),
        inputs=[
            Port(name="a", type=PortType.TEXT, optional=True),
            Port(name="b", type=PortType.TEXT, optional=True),
            Port(name="c", type=PortType.TEXT, optional=True),
            Port(name="d", type=PortType.TEXT, optional=True),
        ],
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.run, NodeLevel.media, NodeLevel.scene],
        widgets=[
            Widget(
                name="template",
                kind="textarea",
                default="{a}",
                label="Template",
                help="Text with {a}, {b}, {c}, {d} placeholders.",
            ),
        ],
    ),
    NodeType(
        type="prompt",
        label="Text prompt",
        group="llm",
        description="One text-only model call. Runs per media item unless wired to scene output.",
        inputs=[Port(name="prompt", type=PortType.TEXT)],
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.media, NodeLevel.scene],
        output_kind=OutputKind.CAPTION,
        widgets=_llm_widgets(),
    ),
    NodeType(
        type="image",
        label="Image caption",
        group="llm",
        description="Caption one keyframe taken from the scene.",
        inputs=[Port(name="prompt", type=PortType.TEXT)],
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.scene],
        output_kind=OutputKind.CAPTION,
        widgets=_llm_widgets(
            Widget(
                name="frame_position",
                kind="number",
                default=0.5,
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                label="Frame position",
                help="Where in the scene the keyframe is taken (0 = start).",
            ),
            _MAX_SIDE,
            _MAX_PIXELS,
        ),
    ),
    NodeType(
        type="video",
        label="Video caption",
        group="llm",
        description="Caption a scene as a video clip: several frames in one request.",
        inputs=[Port(name="prompt", type=PortType.TEXT)],
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.scene],
        output_kind=OutputKind.CAPTION,
        widgets=_llm_widgets(
            Widget(
                name="max_clip_seconds",
                kind="number",
                default=12.0,
                minimum=0.1,
                maximum=600.0,
                step=0.5,
                label="Max clip seconds",
                help="How much of the scene is sampled.",
            ),
            Widget(
                name="max_frames",
                kind="number",
                default=4,
                minimum=1,
                maximum=64,
                label="Frames",
            ),
            _MAX_SIDE,
            _MAX_PIXELS,
        ),
    ),
    NodeType(
        type="nudenet",
        label="NudeNet",
        group="detect",
        description=(
            "Runs the NudeNet detector on frames of the scene: a local ONNX model, "
            "no LLM call. Emits the labels it found, as tags you can store and "
            "filter on, and as text you can feed a prompt."
        ),
        outputs=[
            Port(name="tags", type=PortType.TAGS),
            Port(name="text", type=PortType.TEXT),
        ],
        levels=[NodeLevel.scene],
        output_kind=OutputKind.TAGS,
        widgets=[
            Widget(
                name="labels",
                kind="multi",
                default=list(NUDENET_DEFAULT_LABELS),
                options=list(NUDENET_LABELS),
                label="Labels",
                help=(
                    "Only the ticked labels are reported. Faces are off by default "
                    "because they say nothing about nudity."
                ),
            ),
            Widget(
                name="min_confidence",
                kind="number",
                default=0.35,
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                label="Min confidence",
            ),
            Widget(
                name="frames",
                kind="number",
                default=3,
                minimum=1,
                maximum=16,
                label="Frames per scene",
                help="Evenly spread over the scene; the scores of the frames are merged.",
            ),
            _MAX_SIDE,
            _MAX_PIXELS,
            Widget(
                name="model_path",
                kind="text",
                default=None,
                label="ONNX model",
                help=(
                    "Path to a NudeNet onnx file (e.g. 640m.onnx, more accurate but "
                    "slower). Empty = the 320n model bundled with the package."
                ),
            ),
            Widget(
                name="inference_resolution",
                kind="number",
                default=320,
                minimum=128,
                maximum=1280,
                step=64,
                label="Inference resolution",
                help="Must match the model: 320 for 320n, 640 for 640m.",
            ),
        ],
    ),
    NodeType(
        type="tags",
        label="Tags",
        group="llm",
        description=(
            "Pick tags from the vocabulary. {tag_list} and {max_tags} are filled "
            "in from the database at render time. Wired to scene-level text it "
            "tags each scene; wired to a combined media block it tags every "
            "scene at once, in one request."
        ),
        inputs=[Port(name="prompt", type=PortType.TEXT)],
        outputs=[Port(name="tags", type=PortType.TAGS)],
        levels=[NodeLevel.media, NodeLevel.scene],
        output_kind=OutputKind.TAGS,
        widgets=[
            Widget(name="max_tags", kind="number", default=20, minimum=1, maximum=200),
            Widget(name="allow_new_tags", kind="toggle", default=False, label="Allow new tags"),
            Widget(
                name="min_confidence",
                kind="number",
                default=0.0,
                minimum=0.0,
                maximum=1.0,
                step=0.05,
            ),
            *_llm_widgets(),
        ],
    ),
    NodeType(
        type="combine",
        label="Combine scenes",
        group="aggregate",
        description=(
            "Collapses every scene's value into one media-level block. The building "
            "block of media-wide work: a title, a summary, one tag call for the "
            "whole video."
        ),
        inputs=[Port(name="items", type=PortType.TEXT, level=NodeLevel.scene)],
        outputs=[Port(name="text", type=PortType.TEXT)],
        levels=[NodeLevel.media],
        aggregates=True,
        widgets=[
            Widget(
                name="label",
                kind="text",
                default="Scene {index} ({start:.1f}s-{end:.1f}s):",
                label="Block label",
                help="{index}, {start}, {end}, {duration}, {count}.",
            ),
            Widget(name="separator", kind="text", default="\n\n", label="Separator"),
            Widget(
                name="max_chars",
                kind="number",
                default=12000,
                minimum=0,
                maximum=200000,
                step=500,
                label="Max characters",
                help="Long videos are trimmed evenly (0 = no limit).",
            ),
        ],
    ),
    NodeType(
        type="store_tags",
        label="Store tags",
        group="sink",
        description="Writes a tags value into the database so it can be filtered on.",
        inputs=[Port(name="tags", type=PortType.TAGS)],
        levels=[NodeLevel.media, NodeLevel.scene],
        sink=True,
        output_kind=OutputKind.TAGS,
        widgets=[
            Widget(name="allow_new", kind="toggle", default=False, label="Create unknown tags"),
            Widget(name="category", kind="text", default=None, label="Category for new tags"),
        ],
    ),
    NodeType(
        type="store_field",
        label="Media field",
        group="sink",
        description="Copies a media-level text value into a media column (a title, a summary).",
        inputs=[Port(name="value", type=PortType.TEXT)],
        levels=[NodeLevel.media],
        sink=True,
        output_kind=OutputKind.VALUE,
        widgets=[
            Widget(
                name="field",
                kind="combo",
                default="title",
                options=["title", "description"],
                label="Column",
            ),
        ],
    ),
]

NODE_TYPE_MAP: dict[str, NodeType] = {spec.type: spec for spec in NODE_TYPES}


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
class NodeBase(BaseModel):
    """Fields every node shares."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="stable identifier, unique inside a graph")
    name: str = Field(default="", description="human readable label")
    enabled: bool = True
    #: Canvas position, ignored by the runner. Kept here so one JSON document
    #: is both the API payload and the saved layout.
    pos: tuple[float, float] | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not NODE_ID_RE.match(value):
            raise ValueError("node id must match [a-z0-9][a-z0-9_-]* (max 64 chars)")
        return value

    @property
    def spec(self) -> NodeType:
        return NODE_TYPE_MAP[self.type]

    def hashable(self) -> dict[str, Any]:
        """The fields that change the node's output (not its label or layout)."""

        payload = self.model_dump(mode="json")
        for key in ("name", "enabled", "pos"):
            payload.pop(key, None)
        return payload


class _LLMFields(BaseModel):
    """Sampling and request knobs shared by the model-calling nodes."""

    system_prompt: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    model: str | None = Field(default=None, description="overrides the pipeline default")
    #: Whether the pipeline-wide assistant prefill applies to this node.
    use_reply_prefix: bool = True
    json_schema: dict[str, Any] | None = None
    extra_body: dict[str, Any] | None = None


class LiteralNode(NodeBase):
    """A constant string."""

    type: Literal["literal"] = "literal"
    text: str = ""


class TemplateNode(NodeBase):
    """Composes ``{a}``, ``{b}`` and ``{c}`` from its inputs."""

    type: Literal["template"] = "template"
    template: str = "{a}"


class PromptNode(NodeBase, _LLMFields):
    """A text-only model call."""

    type: Literal["prompt"] = "prompt"


class ImageNode(NodeBase, _LLMFields):
    """Caption one keyframe of a scene."""

    type: Literal["image"] = "image"
    frame_position: float = Field(default=0.5, ge=0.0, le=1.0)
    max_side: int | None = Field(default=None, ge=64, le=8192)
    max_pixels: int | None = Field(default=None, ge=4096, le=16777216)


class VideoNode(NodeBase, _LLMFields):
    """Caption a scene as a short clip (several frames, one request)."""

    type: Literal["video"] = "video"
    max_clip_seconds: float = Field(default=12.0, gt=0.0, le=600.0)
    max_frames: int = Field(default=4, ge=1, le=64)
    max_side: int | None = Field(default=None, ge=64, le=8192)
    max_pixels: int | None = Field(default=None, ge=4096, le=16777216)


class TagsNode(NodeBase, _LLMFields):
    """Extract danbooru-style tags from the vocabulary."""

    type: Literal["tags"] = "tags"
    max_tags: int = Field(default=20, ge=1, le=200)
    allow_new_tags: bool = False
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class NudenetNode(NodeBase):
    """Detect body parts and nudity with the local NudeNet ONNX model."""

    type: Literal["nudenet"] = "nudenet"
    #: Labels to report; anything the model finds outside this set is dropped.
    labels: list[str] = Field(
        default_factory=lambda: list(NUDENET_DEFAULT_LABELS), min_length=1
    )
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    #: Frames sampled per scene, spread evenly over it and merged by best score.
    frames: int = Field(default=3, ge=1, le=16)
    max_side: int | None = Field(default=None, ge=64, le=8192)
    max_pixels: int | None = Field(default=None, ge=4096, le=16777216)
    #: A different onnx file (640m); empty = the 320n weights in the package.
    model_path: str | None = None
    inference_resolution: int = Field(default=320, ge=128, le=1280)

    @field_validator("labels")
    @classmethod
    def _validate_labels(cls, value: list[str]) -> list[str]:
        wanted = {label.strip().upper() for label in value}
        unknown = sorted(wanted - set(NUDENET_LABELS))
        if unknown:
            raise ValueError(
                f"unknown NudeNet labels: {', '.join(unknown)} "
                f"(known: {', '.join(NUDENET_LABELS)})"
            )
        return [label for label in NUDENET_LABELS if label in wanted]


class CombineNode(NodeBase):
    """Collapse every scene's text into one media-level block."""

    type: Literal["combine"] = "combine"
    label: str = "Scene {index} ({start:.1f}s-{end:.1f}s):"
    separator: str = "\n\n"
    max_chars: int = Field(default=12000, ge=0)


class StoreTagsNode(NodeBase):
    """Write a tags value into ``scene_tags``."""

    type: Literal["store_tags"] = "store_tags"
    allow_new: bool = False
    category: str | None = None


class StoreFieldNode(NodeBase):
    """Copy a media-level value into a ``media`` column."""

    type: Literal["store_field"] = "store_field"
    field: Literal["title", "description"] = "title"


GraphNode = Annotated[
    LiteralNode
    | TemplateNode
    | PromptNode
    | ImageNode
    | VideoNode
    | NudenetNode
    | TagsNode
    | CombineNode
    | StoreTagsNode
    | StoreFieldNode,
    Field(discriminator="type"),
]


class Edge(BaseModel):
    """A typed connection from one node's output to another node's input."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    source: str = Field(alias="from")
    source_port: str = Field(default="text", alias="from_port")
    target: str = Field(alias="to")
    target_port: str = Field(alias="to_port")


#: Average scene length that adaptive detection aims for, in seconds, as a
#: function of the media duration: ``BASE * (minutes ** EXPONENT)``. A 30-second
#: clip lands on ~12 s per scene, a minute on 16 s, seven minutes on ~35 s, an
#: hour on ~82 s.
ADAPTIVE_BASE_SECONDS = 16.0
ADAPTIVE_EXPONENT = 0.4
ADAPTIVE_MIN_SECONDS = 3.0
ADAPTIVE_MAX_SECONDS = 90.0


class SceneDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # ffmpeg scene score threshold (0..1); lower = more cuts.
    threshold: float = Field(default=0.1, gt=0.0, le=1.0)
    min_scene_seconds: float = Field(default=1.0, ge=0.0)
    # Scenes longer than this are split into equal chunks (None = derived).
    max_scene_seconds: float | None = Field(default=None, gt=0.0)
    skip_start_seconds: float = Field(default=0.0, ge=0.0)
    skip_end_seconds: float = Field(default=0.0, ge=0.0)
    #: Scale the target scene length with the duration instead of using one
    #: setting for a 30-second clip and a 2-hour film.
    adaptive: bool = True
    #: Explicit average scene length; empty = derived from the duration.
    target_scene_seconds: float | None = Field(default=None, gt=0.0)
    #: Multiplies the derived target: 2.0 gives half the scenes, 0.5 twice as
    #: many. Ignored when ``target_scene_seconds`` pins the length.
    adaptive_density: float = Field(default=1.0, gt=0.1, le=5.0)

    def target_seconds(self, duration: float) -> float | None:
        """Desired average scene length, or None to leave the cuts alone.

        Short clips are cheap to over-segment (a 40-second video with four
        scenes hides most of what happens in it), while a one-hour video with
        the same density would produce hundreds of scenes and hundreds of model
        calls. The curve grows sub-linearly: ``16 * minutes ** 0.4``, scaled by
        ``adaptive_density``.
        """

        if self.target_scene_seconds:
            return self.target_scene_seconds
        if not self.adaptive or duration <= 0:
            return None
        minutes = max(duration, 1.0) / 60.0
        target = ADAPTIVE_BASE_SECONDS * minutes**ADAPTIVE_EXPONENT
        return min(
            ADAPTIVE_MAX_SECONDS,
            max(ADAPTIVE_MIN_SECONDS, target * self.adaptive_density),
        )


class GraphError(ValueError):
    """A graph that loads but cannot run (bad wiring, level clash, cycle)."""


class Pipeline(BaseModel):
    """A complete, user-editable captioning graph."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="default", min_length=1)
    version: int = Field(default=1, ge=1)
    notes: str = ""
    scene_detection: SceneDetection = Field(default_factory=SceneDetection)
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    # Applied to every model call; a node's own ``system_prompt`` wins.
    system_prompt: str | None = None
    # Assistant prefill for image/video/prompt nodes: the reply is forced to
    # start with this text. Steps that run under a JSON-schema grammar never get
    # one, because llama.cpp rejects that combination.
    reply_prefix: str | None = None
    default_image_model: str | None = None
    default_video_model: str | None = None
    default_text_model: str | None = None

    # -- lookups -----------------------------------------------------------
    def node(self, node_id: str) -> GraphNode:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def find(self, node_id: str) -> GraphNode | None:
        return next((node for node in self.nodes if node.id == node_id), None)

    @property
    def enabled_nodes(self) -> list[GraphNode]:
        return [node for node in self.nodes if node.enabled]

    def edges_to(self, node_id: str) -> list[Edge]:
        return [edge for edge in self.edges if edge.target == node_id]

    def input_for(self, node_id: str, port: str) -> Edge | None:
        return next(
            (edge for edge in self.edges if edge.target == node_id and edge.target_port == port),
            None,
        )

    # -- validation --------------------------------------------------------
    @model_validator(mode="after")
    def _validate_graph(self) -> Pipeline:
        ids = [node.id for node in self.nodes]
        duplicates = {node_id for node_id in ids if ids.count(node_id) > 1}
        if duplicates:
            raise ValueError(f"duplicate node ids: {sorted(duplicates)}")
        self.levels()  # raises GraphError on bad wiring / cycles
        return self

    def levels(self) -> dict[str, NodeLevel]:
        """Resolve every node's level, validating ports and detecting cycles.

        Raises:
            GraphError: on a cycle, an unknown node/port, a type mismatch or a
                value that would have to travel *down* a level.
        """

        by_id = {node.id: node for node in self.nodes}
        memo: dict[str, NodeLevel] = {}
        visiting: set[str] = set()

        def resolve(node_id: str) -> NodeLevel:
            if node_id in memo:
                return memo[node_id]
            node = by_id.get(node_id)
            if node is None:
                raise GraphError(f"unknown node in edge: {node_id}")
            if node_id in visiting:
                raise GraphError(f"cycle through node {node_id}")
            visiting.add(node_id)
            spec = node.spec
            # Aggregators collect the *highest* level they see; everything else
            # is at least as high as its inputs.
            collected = LEVEL_RANK[spec.min_level]
            for edge in self.edges_to(node_id):
                port = _input_port(spec, node_id, edge.target_port)
                source_port = _output_port(by_id, edge.source, edge.source_port)
                if source_port.type is not port.type:
                    raise GraphError(
                        f"{edge.source}.{edge.source_port} ({source_port.type.value}) "
                        f"-> {node_id}.{edge.target_port} ({port.type.value}): type mismatch"
                    )
                source_level = resolve(edge.source)
                if port.level is not None:
                    # An aggregator port: the node collapses this level itself,
                    # so it does not raise the node's own level.
                    if source_level is not port.level:
                        raise GraphError(
                            f"{edge.source} is {source_level.value}-level but "
                            f"{node_id}.{port.name} collects {port.level.value}-level values"
                        )
                    continue
                collected = max(collected, LEVEL_RANK[source_level])
            level = _clamp_level(node_id, spec, collected)
            visiting.discard(node_id)
            memo[node_id] = level
            return level

        for node in self.nodes:
            resolve(node.id)
        return memo

    def sink_nodes(self) -> list[GraphNode]:
        return [node for node in self.enabled_nodes if node.spec.sink]

    def topological_order(self) -> list[GraphNode]:
        """Dependencies before dependants (depth-first, stable by node order)."""

        order: list[GraphNode] = []
        done: set[str] = set()
        by_id = {node.id: node for node in self.nodes}

        def visit(node: GraphNode) -> None:
            if node.id in done:
                return
            done.add(node.id)
            for edge in self.edges_to(node.id):
                source = by_id.get(edge.source)
                if source is not None:
                    visit(source)
            order.append(node)

        for node in self.nodes:
            visit(node)
        return order

    def required_ports(self, node_id: str) -> list[Port]:
        """Required input ports of a node that have no edge attached."""

        node = self.node(node_id)
        connected = {edge.target_port for edge in self.edges_to(node_id)}
        return [
            port
            for port in node.spec.inputs
            if not port.optional and port.name not in connected
        ]

    def models_for(self, node: GraphNode) -> str | None:
        """The pipeline-level default model for a node type, if any."""

        if node.type == "video":
            return self.default_video_model or self.default_image_model
        if node.type in ("tags", "prompt"):
            return self.default_text_model or self.default_image_model
        if node.type == "image":
            return self.default_image_model
        return None


def _input_port(spec: NodeType, node_id: str, port_name: str) -> Port:
    for port in spec.inputs:
        if port.name == port_name:
            return port
    raise GraphError(f"{node_id} has no input port {port_name!r}")


def _output_port(
    by_id: dict[str, GraphNode], node_id: str, port_name: str
) -> Port:
    node = by_id.get(node_id)
    if node is None:
        raise GraphError(f"edge refers to unknown node {node_id!r}")
    for port in node.spec.outputs:
        if port.name == port_name:
            return port
    raise GraphError(f"{node_id} has no output port {port_name!r}")


def _clamp_level(node_id: str, spec: NodeType, collected: int) -> NodeLevel:
    """Pick the smallest allowed level that can carry all the inputs."""

    allowed = sorted(spec.levels, key=lambda level: LEVEL_RANK[level])
    for level in allowed:
        if LEVEL_RANK[level] >= collected:
            return level
    names = ", ".join(level.value for level in allowed)
    needed = RANK_LEVEL.get(collected, str(collected))
    raise GraphError(
        f"{node_id} ({spec.type}) cannot run at that level: inputs need "
        f"{needed}-level values, allowed levels: {names}"
    )


# ---------------------------------------------------------------------------
# Outputs (the persisted result of a node for one subject)
# ---------------------------------------------------------------------------
class Output(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    scope: NodeLevel
    media_id: int
    scene_id: int | None = None
    node_id: str
    node_name: str | None = None
    node_type: str
    kind: OutputKind = OutputKind.CAPTION
    node_hash: str
    prompt: str | None = None
    model: str | None = None
    text: str
    data: Any | None = None
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    latency_ms: int | None = None
    created_at: datetime | None = None


def node_cache_key(
    node: GraphNode,
    resolved_model: str | None,
    *,
    prefix: str | None = None,
    inputs: list[str] | None = None,
    defaults: dict[str, Any] | None = None,
    rendered: str | None = None,
) -> str:
    """Hash of everything that influences this node's output.

    ``inputs`` are the hashes of the values this node consumes; ``prefix`` and
    ``defaults`` are pipeline-wide settings (reply prefix, system prompt, resize
    budget) that are not part of the node but change its result. ``rendered`` is
    the text after placeholder substitution, which is how subject metadata
    (``{media_name}``, ``{scene_index}``, the tag vocabulary) gets into the key.
    """

    payload = {
        "node": node.hashable(),
        "model": resolved_model,
        "prefix": prefix,
        "inputs": sorted(inputs or []),
        "defaults": defaults or {},
        "rendered": hashlib.sha256((rendered or "").encode()).hexdigest(),
    }
    return canonical_hash(payload)


# ---------------------------------------------------------------------------
# Media / scenes / tags / jobs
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
    title: str | None = None
    description: str | None = None
    status: MediaStatus = MediaStatus.PENDING
    error: str | None = None
    scene_count: int = 0
    caption_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def name(self) -> str:
        from pathlib import Path

        return Path(self.path).name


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
    outputs: list[Output] = Field(default_factory=list)
    tags: list[SceneTag] = Field(default_factory=list)


class MediaDetail(MediaItem):
    scenes: list[SceneDetail] = Field(default_factory=list)
    #: Media-level values (a title, a summary, a whole-video tag block).
    outputs: list[Output] = Field(default_factory=list)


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
class ExportOutput(BaseModel):
    node_id: str
    node_type: str
    kind: str
    text: str
    model: str | None = None
    finish_reason: str | None = None


class ExportScene(BaseModel):
    index: int
    start: float
    end: float
    duration: float
    outputs: list[ExportOutput] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class ExportRow(BaseModel):
    """One exported media item, shaped for dataset training/analysis."""

    media_id: int
    path: str
    kind: MediaKind
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    title: str | None = None
    outputs: list[ExportOutput] = Field(default_factory=list)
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
    node_ids: list[str] | None = None


class CaptionJobRequest(BaseModel):
    """Caption one file, by path or by an already ingested media id."""

    path: str | None = None
    media_id: int | None = None
    # Only used when ingesting ``path``.
    prepare: bool = True
    force: bool = False
    node_ids: list[str] | None = None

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
