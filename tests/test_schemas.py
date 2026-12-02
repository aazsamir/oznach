from __future__ import annotations

import pytest
from pydantic import ValidationError

from oznach.defaults import default_pipeline
from oznach.schemas import (
    CombineNode,
    Edge,
    ImageNode,
    LiteralNode,
    NodeLevel,
    NudenetNode,
    Pipeline,
    PromptNode,
    SceneDetection,
    TagsNode,
    TagUpsert,
    TemplateNode,
    VideoNode,
    canonical_hash,
    node_cache_key,
)


def edge(source: str, target: str, *, to_port: str = "prompt", from_port: str = "text") -> Edge:
    return Edge(**{"from": source, "from_port": from_port, "to": target, "to_port": to_port})


def test_default_pipeline_is_valid():
    pipeline = default_pipeline()
    assert pipeline.name == "default"
    assert pipeline.nodes and pipeline.edges
    levels = pipeline.levels()
    assert levels["describe"] is NodeLevel.scene
    assert levels["prompt_describe"] is NodeLevel.run
    assert levels["media_captions"] is NodeLevel.media
    assert [node.id for node in pipeline.sink_nodes()] == ["store_tags"]


def test_duplicate_node_ids_rejected():
    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[
                LiteralNode(id="a", text="x"),
                LiteralNode(id="a", text="y"),
            ]
        )


def test_invalid_node_id_rejected():
    with pytest.raises(ValidationError):
        LiteralNode(id="Bad Id", text="x")


def test_node_lookup():
    pipeline = Pipeline(nodes=[LiteralNode(id="a", text="x")])
    assert pipeline.node("a").id == "a"
    assert pipeline.find("missing") is None
    with pytest.raises(KeyError):
        pipeline.node("missing")


def test_disabled_nodes_are_not_enabled():
    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="a", text="x"),
            LiteralNode(id="b", text="y", enabled=False),
        ]
    )
    assert [node.id for node in pipeline.enabled_nodes] == ["a"]


def test_levels_come_from_the_inputs():
    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="text", text="describe this"),
            ImageNode(id="cap"),
            PromptNode(id="summary"),
            TemplateNode(id="tpl", template="{a}"),
            CombineNode(id="block"),
            TemplateNode(id="block_prompt", template="summarise {a}"),
        ],
        edges=[
            edge("text", "cap"),
            edge("cap", "tpl", to_port="a"),
            edge("tpl", "block", to_port="items"),
            edge("block", "block_prompt", to_port="a"),
            edge("block_prompt", "summary"),
        ],
    )
    levels = pipeline.levels()
    assert levels["text"] is NodeLevel.run
    assert levels["cap"] is NodeLevel.scene
    assert levels["tpl"] is NodeLevel.scene
    assert levels["block"] is NodeLevel.media
    assert levels["block_prompt"] is NodeLevel.media
    assert levels["summary"] is NodeLevel.media


def test_a_scene_value_cannot_drive_a_media_node():
    pipeline = Pipeline(
        nodes=[ImageNode(id="cap"), TemplateNode(id="tpl", template="{a}")],
        edges=[edge("cap", "tpl", to_port="a")],
    )
    # template tolerates every level, so it is scene-level rather than an error
    assert pipeline.levels()["tpl"] is NodeLevel.scene

    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[
                ImageNode(id="cap"),
                CombineNode(id="block2"),
                TemplateNode(id="tpl2", template="{a}"),
            ],
            edges=[
                edge("cap", "tpl2", to_port="a"),
                # combine is media-only, so a scene-level input is fine...
                edge("tpl2", "block2", to_port="items"),
                # ...but an image node cannot run per media item
                edge("block2", "cap"),
            ],
        )


def test_aggregator_port_requires_scene_input():
    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[LiteralNode(id="text", text="x"), CombineNode(id="block")],
            edges=[edge("text", "block", to_port="items")],
        )


def test_cycles_are_rejected():
    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[TemplateNode(id="a", template="{a}"), TemplateNode(id="b", template="{b}")],
            edges=[edge("a", "b", to_port="a"), edge("b", "a", to_port="a")],
        )


def test_type_mismatch_is_rejected():
    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[TagsNode(id="tags"), TemplateNode(id="tpl", template="{a}")],
            edges=[edge("tags", "tpl", to_port="a", from_port="tags")],
        )


def test_unknown_port_is_rejected():
    with pytest.raises(ValidationError):
        Pipeline(
            nodes=[LiteralNode(id="text", text="x"), ImageNode(id="cap")],
            edges=[edge("text", "cap", to_port="nope")],
        )


def test_node_cache_key_ignores_cosmetic_fields():
    base = ImageNode(id="a")
    renamed = base.model_copy(update={"name": "renamed", "enabled": False, "pos": (10.0, 10.0)})
    assert node_cache_key(base, "m") == node_cache_key(renamed, "m")
    warmer = base.model_copy(update={"temperature": 1.0})
    assert node_cache_key(base, "m") != node_cache_key(warmer, "m")
    assert node_cache_key(base, "m") != node_cache_key(base, "other-model")
    assert node_cache_key(base, "m", rendered="hi") != node_cache_key(base, "m", rendered="bye")
    assert node_cache_key(base, "m", inputs=["a:1"]) != node_cache_key(base, "m", inputs=["a:2"])


def test_canonical_hash_is_stable():
    assert canonical_hash({"b": 1, "a": 2}) == canonical_hash({"a": 2, "b": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})


def test_tag_upsert_normalises_names():
    tag = TagUpsert(name="  Red Hair  ")
    assert tag.name == "red_hair"


def test_tag_upsert_rejects_invalid_names():
    with pytest.raises(ValidationError):
        TagUpsert(name="NOT VALID!")


def test_scene_detection_bounds():
    with pytest.raises(ValidationError):
        SceneDetection(threshold=0.0)
    with pytest.raises(ValidationError):
        SceneDetection(threshold=1.5)


def test_node_defaults():
    video = VideoNode(id="v")
    assert video.max_clip_seconds > 0
    assert video.max_frames == 4
    assert video.extra_body is None
    assert TagsNode(id="t", max_tags=5).max_tags == 5
    assert ImageNode(id="i").frame_position == 0.5


def test_pipeline_roundtrip_json():
    pipeline = default_pipeline()
    restored = Pipeline.model_validate_json(pipeline.model_dump_json())
    assert restored.model_dump() == pipeline.model_dump()


def test_pipeline_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Pipeline.model_validate({"nodes": [{"id": "a", "type": "literal", "text": "x"}], "nope": 1})


def test_widget_defaults_match_model_defaults():
    """The editor's palette and the models must agree, or the UI lies."""

    from oznach.schemas import NODE_TYPE_MAP, StoreFieldNode, StoreTagsNode

    classes = {
        "literal": LiteralNode,
        "template": TemplateNode,
        "prompt": PromptNode,
        "image": ImageNode,
        "video": VideoNode,
        "nudenet": NudenetNode,
        "tags": TagsNode,
        "combine": CombineNode,
        "store_tags": StoreTagsNode,
        "store_field": StoreFieldNode,
    }
    assert set(classes) == set(NODE_TYPE_MAP)
    for type_name, cls in classes.items():
        spec = NODE_TYPE_MAP[type_name]
        instance = cls(id="x")
        for widget in spec.widgets:
            if widget.default is None:
                continue
            assert getattr(instance, widget.name) == widget.default, (
                f"{type_name}.{widget.name}"
            )
        # every field except the graph bookkeeping is editable in the panel
        widget_names = {widget.name for widget in spec.widgets}
        model_fields = set(cls.model_fields) - {"id", "name", "enabled", "pos", "type"}
        assert model_fields <= widget_names, f"{type_name} has hidden fields"
