"""Convert a pre-graph (linear) pipeline into a graph.

The pipeline used to be a list of steps that ran per scene in order. That is
still expressible as a graph, so a stored pipeline from an older version is
translated instead of thrown away:

* each caption step becomes a ``literal`` holding its prompt, wired into an
  ``image``/``video`` node with the same sampling knobs;
* a tag step becomes a ``template`` that receives the previous captions (joined
  directly for scene scope, through a ``combine`` node for media scope), wired
  into a ``tags`` node, plus a ``store_tags`` sink.
"""

from __future__ import annotations

import logging
from typing import Any

from .schemas import (
    CombineNode,
    Edge,
    GraphNode,
    ImageNode,
    LiteralNode,
    Pipeline,
    StoreTagsNode,
    TagsNode,
    TemplateNode,
    VideoNode,
)

log = logging.getLogger(__name__)

CAPTION_TYPES = ("image", "video")
SLOTS = ("a", "b", "c", "d")
JOIN_TEMPLATE = "\n\n".join("{" + slot + "}" for slot in SLOTS)


def is_legacy(data: Any) -> bool:
    """True for a stored pipeline from before the graph."""

    return isinstance(data, dict) and "steps" in data and "nodes" not in data


def edge(source: str, target: str, to_port: str = "prompt", from_port: str = "text") -> Edge:
    return Edge(**{"from": source, "from_port": from_port, "to": target, "to_port": to_port})


def graph_from_legacy_pipeline(data: dict[str, Any]) -> Pipeline:
    """Build an equivalent graph for a stored list-of-steps pipeline."""

    steps: list[dict[str, Any]] = [
        step for step in data.get("steps") or [] if isinstance(step, dict)
    ]
    nodes: list[GraphNode] = []
    edges: list[Edge] = []
    captions: list[str] = []

    for index, step in enumerate(steps):
        step_id = str(step.get("id") or f"step{index + 1}")
        kind = str(step.get("type", "image"))
        enabled = bool(step.get("enabled", True))
        y = index * 180
        common: dict[str, Any] = {
            "id": step_id,
            "name": step.get("name") or "",
            "enabled": enabled,
            "temperature": step.get("temperature", 0.2),
            "top_p": step.get("top_p"),
            "max_tokens": step.get("max_tokens", 1024),
            "system_prompt": step.get("system_prompt"),
            "json_schema": step.get("json_schema"),
            "extra_body": step.get("extra_body"),
            "pos": (320, y),
        }
        prompt = str(step.get("prompt") or "")
        prompt_id = f"prompt_{step_id}"

        if kind in CAPTION_TYPES:
            nodes.append(
                LiteralNode(id=prompt_id, name=f"{step_id} prompt", pos=(0, y), text=prompt)
            )
            extra: dict[str, Any] = {}
            if kind == "video":
                extra["max_clip_seconds"] = step.get("max_clip_seconds", 12.0)
                extra["max_frames"] = step.get("max_frames", 4)
            else:
                extra["frame_position"] = step.get("frame_position", 0.5)
            if step.get("max_side") is not None:
                extra["max_side"] = step["max_side"]
            if step.get("max_pixels") is not None:
                extra["max_pixels"] = step["max_pixels"]
            node = (VideoNode if kind == "video" else ImageNode)(**{**common, **extra})
            nodes.append(node)
            edges.append(edge(prompt_id, step_id))
            captions.append(step_id)
            continue

        # -- tag step ----------------------------------------------------
        media_scope = str(step.get("scope", "scene")) == "media"
        has_captions = "{captions}" in prompt or "{caption}" in prompt
        if has_captions and captions and media_scope:
            join_id = f"join_{step_id}"
            block_id = f"block_{step_id}"
            nodes.append(
                TemplateNode(
                    id=join_id,
                    name=f"{step_id} needs the captions",
                    pos=(0, y + 80),
                    template=JOIN_TEMPLATE,
                )
            )
            nodes.append(
                CombineNode(id=block_id, name=f"{step_id} block", pos=(0, y), max_chars=12000)
            )
            for position, caption_id in enumerate(captions[: len(SLOTS)]):
                edges.append(edge(caption_id, join_id, SLOTS[position]))
            edges.append(edge(join_id, block_id, "items"))
            template = prompt.replace("{captions}", "{a}").replace("{caption}", "{a}")
            nodes.append(
                TemplateNode(id=prompt_id, name=f"{step_id} prompt", pos=(0, y), template=template)
            )
            edges.append(edge(block_id, prompt_id, "a"))
        elif has_captions and captions:
            template = prompt.replace("{captions}", JOIN_TEMPLATE)
            template = template.replace("{caption}", JOIN_TEMPLATE)
            nodes.append(
                TemplateNode(id=prompt_id, name=f"{step_id} prompt", pos=(0, y), template=template)
            )
            for position, caption_id in enumerate(captions[: len(SLOTS)]):
                edges.append(edge(caption_id, prompt_id, SLOTS[position]))
        else:
            nodes.append(
                LiteralNode(id=prompt_id, name=f"{step_id} prompt", pos=(0, y), text=prompt)
            )

        nodes.append(
            TagsNode(
                **{
                    **common,
                    "max_tags": step.get("max_tags", 20),
                    "allow_new_tags": step.get("allow_new_tags", False),
                    "min_confidence": step.get("min_confidence", 0.0),
                }
            )
        )
        edges.append(edge(prompt_id, step_id))
        if enabled and not any(
            other.get("type") == "tags" and other.get("enabled", True)
            for other in steps[index + 1 :]
        ):
            sink_id = f"store_{step_id}"
            nodes.append(
                StoreTagsNode(
                    id=sink_id,
                    name=f"Store {step.get('name') or step_id}",
                    pos=(640, y),
                    allow_new=step.get("allow_new_tags", False),
                )
            )
            edges.append(edge(step_id, sink_id, "tags", from_port="tags"))

    pipeline = Pipeline(
        name=str(data.get("name") or "default"),
        version=max(1, int(data.get("version") or 1)),
        notes=str(data.get("notes") or ""),
        scene_detection=data.get("scene_detection") or {},
        nodes=nodes,
        edges=edges,
        system_prompt=data.get("system_prompt"),
        reply_prefix=data.get("reply_prefix"),
        default_image_model=data.get("default_image_model"),
        default_video_model=data.get("default_video_model"),
        default_text_model=data.get("default_text_model"),
    )
    log.info("migrated a %d-step pipeline to %d nodes", len(steps), len(pipeline.nodes))
    return pipeline


__all__ = ["graph_from_legacy_pipeline", "is_legacy"]
