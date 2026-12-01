from __future__ import annotations

from oznach.migrate import graph_from_legacy_pipeline, is_legacy
from oznach.schemas import NodeLevel, OutputKind


def legacy_pipeline() -> dict:
    return {
        "name": "old",
        "version": 3,
        "system_prompt": "be nice",
        "reply_prefix": "The scene shows",
        "scene_detection": {"enabled": True, "threshold": 0.2},
        "default_image_model": "img",
        "steps": [
            {
                "id": "describe",
                "type": "image",
                "prompt": "describe it",
                "max_tokens": 700,
                "frame_position": 0.25,
                "max_pixels": 512000,
            },
            {
                "id": "action",
                "type": "video",
                "prompt": "what happens",
                "max_frames": 3,
                "max_clip_seconds": 8.0,
            },
            {
                "id": "tags",
                "type": "tags",
                "prompt": "pick tags\n{tag_list}\n{captions}",
                "max_tags": 7,
                "include_previous_captions": True,
            },
        ],
    }


def test_is_legacy():
    assert is_legacy({"steps": []})
    assert not is_legacy({"nodes": [], "edges": []})
    assert not is_legacy(None)


def test_caption_steps_become_literal_plus_node():
    pipeline = graph_from_legacy_pipeline(legacy_pipeline())
    describe = pipeline.node("describe")
    assert describe.type == "image"
    assert describe.max_tokens == 700
    assert describe.frame_position == 0.25
    assert describe.max_pixels == 512000
    assert pipeline.node("prompt_describe").text == "describe it"
    assert pipeline.node("action").type == "video"
    assert pipeline.node("action").max_frames == 3
    assert pipeline.input_for("describe", "prompt").source == "prompt_describe"


def test_tag_step_gets_the_captions_and_a_sink():
    pipeline = graph_from_legacy_pipeline(legacy_pipeline())
    assert pipeline.node("tags").type == "tags"
    # {captions} became the template's inputs, so the tag call reads both steps.
    prompt_edges = [
        edge for edge in pipeline.edges if edge.target == "prompt_tags"
    ]
    assert {edge.source for edge in prompt_edges} == {"describe", "action"}
    assert "{a}" in pipeline.node("prompt_tags").template
    sinks = [node.id for node in pipeline.sink_nodes()]
    assert sinks == ["store_tags"]
    assert pipeline.levels()["store_tags"] is NodeLevel.scene


def test_media_scoped_tag_step_uses_a_combine_node():
    data = legacy_pipeline()
    data["steps"][2]["scope"] = "media"
    pipeline = graph_from_legacy_pipeline(data)
    assert pipeline.node("block_tags").type == "combine"
    assert pipeline.levels()["tags"] is NodeLevel.media
    assert pipeline.levels()["store_tags"] is NodeLevel.media
    assert pipeline.node("tags").spec.output_kind is OutputKind.TAGS


def test_pipeline_level_settings_survive():
    pipeline = graph_from_legacy_pipeline(legacy_pipeline())
    assert pipeline.name == "old"
    assert pipeline.system_prompt == "be nice"
    assert pipeline.reply_prefix == "The scene shows"
    assert pipeline.default_image_model == "img"
    assert pipeline.scene_detection.threshold == 0.2
