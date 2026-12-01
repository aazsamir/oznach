from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from oznach import media as media_mod
from oznach.db import Database
from oznach.llamacpp import ChatResult
from oznach.runner import (
    GraphRunner,
    PipelineError,
    RunOptions,
    _extract_json,
    parse_tags,
    plan_units,
    render_prompt,
)
from oznach.schemas import (
    CombineNode,
    Edge,
    ImageNode,
    LiteralNode,
    MediaKind,
    MediaStatus,
    NodeLevel,
    OutputKind,
    Pipeline,
    PromptNode,
    SceneDetection,
    SceneStatus,
    StoreFieldNode,
    StoreTagsNode,
    TagsNode,
    TemplateNode,
    VideoNode,
)
from tests.conftest import FakeClient, RouterClient, requires_ffmpeg, user_text


# ------------------------------------------------------------------ helpers
def E(
    source: str, target: str, *, to_port: str = "prompt", from_port: str = "text"
) -> Edge:
    return Edge(**{"from": source, "from_port": from_port, "to": target, "to_port": to_port})


def one_node_graph(node_type: type, **fields) -> Pipeline:
    """A literal -> <node> graph, the smallest useful pipeline."""

    prompt_text = fields.pop("prompt_text", "describe this")
    node = node_type(id="node", **fields)
    return Pipeline(
        nodes=[LiteralNode(id="prompt", text=prompt_text), node],
        edges=[E("prompt", "node")],
    )


def test_render_prompt_known_placeholders():
    assert render_prompt("hi {name}", {"name": "samir"}) == "hi samir"


def test_render_prompt_leaves_unknown_braces():
    assert render_prompt('{"a": 1} {nope}', {}) == '{"a": 1} {nope}'


def test_render_prompt_joins_lists():
    assert render_prompt("{items}", {"items": ["a", "b"]}) == "a\nb"


def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    assert _extract_json('```json\n{"a": 2}\n```') == {"a": 2}


def test_extract_json_with_prose():
    assert _extract_json('Sure! {"a": 3} hope that helps') == {"a": 3}


def test_extract_json_array():
    assert _extract_json("[1, 2]") == [1, 2]


def test_extract_json_invalid():
    with pytest.raises(PipelineError):
        _extract_json("not json at all")


def test_parse_tags_strings():
    pairs = parse_tags('["A", "b"]', allowed=None, allow_new=True, min_confidence=0, limit=10)
    assert pairs == [("a", None), ("b", None)]


def test_parse_tags_objects_and_confidence():
    text = '{"tags": [{"tag": "red_hair", "confidence": 0.9}, {"name": "night", "score": 0.4}]}'
    pairs = parse_tags(text, allowed=None, allow_new=True, min_confidence=0, limit=10)
    assert pairs == [("red_hair", 0.9), ("night", 0.4)]


def test_parse_tags_filters_unknown():
    pairs = parse_tags(
        '["known", "other"]', allowed={"known"}, allow_new=False, min_confidence=0, limit=10
    )
    assert pairs == [("known", None)]


def test_parse_tags_allows_new():
    pairs = parse_tags(
        '["brand_new"]', allowed={"known"}, allow_new=True, min_confidence=0, limit=10
    )
    assert pairs == [("brand_new", None)]


def test_parse_tags_respects_limit():
    pairs = parse_tags('["a", "b", "c"]', allowed=None, allow_new=True, min_confidence=0, limit=2)
    assert len(pairs) == 2


def test_parse_tags_rejects_bad_shape():
    with pytest.raises(PipelineError):
        parse_tags('{"nope": 1}', allowed=None, allow_new=True, min_confidence=0, limit=5)


def test_collect_paths(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    a = tmp_path / "a.jpg"
    b = tmp_path / "sub" / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    assert runner.collect_paths([tmp_path]) == [a.resolve()]
    assert runner.collect_paths([tmp_path], recursive=True) == [a.resolve(), b.resolve()]


def test_collect_paths_extension_filter(tmp_path: Path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    assert runner.collect_paths([tmp_path], extensions=["mp4"]) == [b.resolve()]


def test_collect_paths_rejects_unsupported(tmp_path: Path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    with pytest.raises(PipelineError):
        runner.collect_paths([bad])


# ------------------------------------------------------------------- runner
def _settings(tmp_path: Path, **overrides):
    from tests.conftest import make_settings

    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    return replace(settings, **overrides) if overrides else settings


def _db(settings):
    return Database(settings.resolved_db_path)


@requires_ffmpeg
async def test_prepare_and_run_image(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="prompt", text="Describe {media_name}"),
                ImageNode(id="describe"),
            ],
            edges=[E("prompt", "describe")],
        )
    )
    item = runner.ingest([image_file])[0]
    assert item.kind is MediaKind.IMAGE

    prepared = runner.prepare_media(item.id)
    assert prepared.scene_count == 1
    scene = db.list_scenes(item.id)[0]
    assert scene.keyframe == str(image_file.resolve())

    stats = await runner.run_media(item.id)
    assert stats.failed == 0
    outputs = db.list_outputs(scene_id=scene.id)
    assert [(o.node_id, o.kind) for o in outputs] == [("describe", OutputKind.CAPTION)]
    assert outputs[0].text == "a detailed caption"
    assert user_text(client.calls[0]["messages"]).startswith("Describe ")
    assert db.get_media(item.id).status is MediaStatus.DONE
    db.close()


@requires_ffmpeg
async def test_second_run_uses_cache(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x"))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    first_calls = len(client.calls)
    stats = await runner.run_media(item.id)
    assert len(client.calls) == first_calls
    assert stats.cached == 1
    await runner.run_media(item.id, options=RunOptions(force=True))
    assert len(client.calls) == first_calls + 1
    db.close()


@requires_ffmpeg
async def test_run_only_selected_nodes(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="pa", text="a"),
                LiteralNode(id="pb", text="b"),
                ImageNode(id="a"),
                ImageNode(id="b"),
            ],
            edges=[E("pa", "a"), E("pb", "b")],
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id, options=RunOptions(node_ids=["b"]))
    scene = db.list_scenes(item.id)[0]
    assert {output.node_id for output in db.list_outputs(scene_id=scene.id)} == {"b"}
    db.close()


@requires_ffmpeg
async def test_reply_prefix_is_sent_as_assistant_prefill(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(responses=[ChatResult(text="People: one woman", model="fake")])
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[LiteralNode(id="prompt", text="x"), ImageNode(id="describe")],
            edges=[E("prompt", "describe")],
            reply_prefix="The scene shows",
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    messages = client.calls[0]["messages"]
    assert messages[-1] == {"role": "assistant", "content": "The scene shows"}
    assert db.list_outputs(scene_id=db.list_scenes(item.id)[0].id)[0].text == "People: one woman"
    db.close()


def test_grammar_nodes_disable_thinking(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    tag = TagsNode(id="tags", json_schema={"type": "object"})
    caption = ImageNode(id="describe")
    pipeline = Pipeline(nodes=[LiteralNode(id="a", text="x"), tag, caption])
    assert runner._extra_body(pipeline, tag) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    # Caption nodes are untouched unless the setting asks for it.
    assert runner._extra_body(pipeline, caption) is None


def test_reply_prefix_comes_from_the_pipeline(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    node = ImageNode(id="describe")
    with_prefix = Pipeline(reply_prefix="A photo of", nodes=[node])
    assert runner.reply_prefix(with_prefix, node) == "A photo of"
    assert runner.reply_prefix(Pipeline(nodes=[node]), node) is None


def test_reply_prefix_skips_grammar_nodes(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    tag = TagsNode(id="tags")
    schema_node = ImageNode(id="other", json_schema={"type": "object"})
    pipeline = Pipeline(reply_prefix="The scene shows", nodes=[tag, schema_node])
    # Tag nodes always run under a JSON-schema grammar, which forbids a prefill.
    assert runner.reply_prefix(pipeline, tag) is None
    assert runner.reply_prefix(pipeline, schema_node) is None


def test_system_prompt_applies_with_per_node_override(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    plain = ImageNode(id="a")
    custom = ImageNode(id="b", system_prompt="custom")
    pipeline = Pipeline(system_prompt="pipeline-wide", nodes=[plain, custom])
    assert runner.system_prompt(pipeline, plain) == "pipeline-wide"
    assert runner.system_prompt(pipeline, custom) == "custom"
    assert runner.system_prompt(Pipeline(nodes=[plain]), plain) is None


def _user_content(call) -> list[dict]:
    """The user message (a trailing assistant prefill may follow it)."""

    return next(m for m in reversed(call["messages"]) if m["role"] == "user")["content"]


def _decode_image_part(call) -> bytes:
    parts = [p for p in _user_content(call) if p["type"] == "image_url"]
    url = parts[0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    return base64.b64decode(url.split(",", 1)[1])


@requires_ffmpeg
async def test_image_node_sends_downscaled_frame(tmp_path: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x", max_pixels=128_000))
    big = tmp_path / "big.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1600x900:rate=1:duration=1",
            "-frames:v",
            "1",
            "-y",
            str(big),
        ],
        check=True,
    )
    item = runner.ingest([big])[0]
    await runner.run_media(item.id)
    sent = tmp_path / "sent.jpg"
    sent.write_bytes(_decode_image_part(client.calls[0]))
    info = media_mod.probe(sent)
    assert info.width and info.height
    assert info.width * info.height <= 128_000 + 64 * 64
    assert abs(info.width / info.height - 1600 / 900) < 0.02
    db.close()


@requires_ffmpeg
async def test_resize_budget_is_part_of_the_cache_key(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x"))
    runner = GraphRunner(db, replace(settings, image_max_pixels=512_000), client=client)
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 1
    # Same graph, different frame size: the old caption must not be reused.
    runner = GraphRunner(db, settings, client=client)
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    db.close()


class _FailsOnFirstCall(FakeClient):
    """Raises for the first call, then behaves like FakeClient."""

    async def chat(self, messages, **kwargs):
        if not self.calls:
            self.calls.append({"messages": messages, **kwargs})
            raise RuntimeError("model exploded")
        return await super().chat(messages, **kwargs)


@requires_ffmpeg
async def test_failing_node_keeps_the_others(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = GraphRunner(db, settings, client=_FailsOnFirstCall())
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="pa", text="first"),
                LiteralNode(id="pb", text="second"),
                ImageNode(id="a"),
                ImageNode(id="b"),
            ],
            edges=[E("pa", "a"), E("pb", "b")],
        )
    )
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 1
    scene = db.list_scenes(item.id)[0]
    assert len(db.list_outputs(scene_id=scene.id)) == 1
    assert db.get_scene(scene.id).status is SceneStatus.ERROR
    assert db.get_media(item.id).status is MediaStatus.ERROR
    db.close()


@requires_ffmpeg
async def test_tag_node_and_sink(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient([("Pick the tags", '{"tags": ["bedroom", "night"]}')])
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                TemplateNode(id="tag_prompt", template="Pick the tags.\n{tag_list}\n{a}"),
                TagsNode(id="tags", max_tags=5),
                StoreTagsNode(id="store", allow_new=False),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "tag_prompt", to_port="a"),
                E("tag_prompt", "tags"),
                E("tags", "store", to_port="tags", from_port="tags"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 0
    scene = db.list_scenes(item.id)[0]
    assert [tag.tag.name for tag in db.get_scene_tags(scene.id)] == ["bedroom", "night"]
    tags_output = next(
        o for o in db.list_outputs(scene_id=scene.id) if o.kind is OutputKind.TAGS
    )
    assert json.loads(tags_output.text) == ["bedroom", "night"]
    # The vocabulary is filled in at render time.
    assert "- bedroom" in client.calls[1]["prompt"]
    db.close()


@requires_ffmpeg
async def test_media_level_tags_apply_to_every_scene(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient([("Pick the tags", '{"tags": ["night"]}')])
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            # several scenes out of a 3s clip: adaptive merging would fold them
            scene_detection=SceneDetection(threshold=0.1, min_scene_seconds=0.2, adaptive=False),
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                CombineNode(id="block", max_chars=0),
                TemplateNode(
                    id="tag_prompt", template="Pick the tags for this video.\n{tag_list}\n{a}"
                ),
                TagsNode(id="tags", max_tags=5),
                StoreTagsNode(id="store"),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "block", to_port="items"),
                E("block", "tag_prompt", to_port="a"),
                E("tag_prompt", "tags"),
                E("tags", "store", to_port="tags", from_port="tags"),
            ],
        )
    )
    item = runner.ingest([video_file])[0]
    scenes = runner.prepare_media(item.id).scene_count
    assert scenes >= 2
    stats = await runner.run_media(item.id)
    assert stats.failed == 0
    all_scenes = db.list_scenes(item.id)
    for scene in all_scenes:
        assert [tag.tag.name for tag in db.get_scene_tags(scene.id)] == ["night"]
    # One tag request for the whole media item, not one per scene.
    assert len([call for call in client.calls if "Pick the tags" in call["prompt"]]) == 1
    db.close()


@requires_ffmpeg
async def test_combine_trims_to_the_budget(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient(default="x" * 400)
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                CombineNode(id="block", max_chars=300),
                TemplateNode(id="tag_prompt", template="tags\n{tag_list}\n{a}"),
                TagsNode(id="tags"),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "block", to_port="items"),
                E("block", "tag_prompt", to_port="a"),
                E("tag_prompt", "tags"),
            ],
        )
    )
    item = runner.ingest([video_file])[0]
    await runner.run_media(item.id)
    # The combined block is an in-memory value, so read it back through the
    # tag prompt that consumed it.
    tag_call = next(call for call in client.calls if call["prompt"].startswith("tags\n"))
    # The vocabulary comes first; the combined block is everything after it.
    block = tag_call["prompt"].split("\n- ", 1)[1].rsplit("\n", 1)[-1]
    assert "…" in tag_call["prompt"]
    assert len(block) <= 300
    db.close()


@requires_ffmpeg
async def test_video_node_extracts_frames(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(VideoNode, prompt_text="x", max_frames=3))
    item = runner.ingest([video_file])[0]
    await runner.run_media(item.id)
    images = [p for p in _user_content(client.calls[0]) if p["type"] == "image_url"]
    assert len(images) == 3
    db.close()


@requires_ffmpeg
async def test_failed_node_marks_scene_error(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = GraphRunner(db, settings, client=_FailsOnFirstCall())
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x"))
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 1
    assert "model exploded" in stats.errors[0]
    scene = db.list_scenes(item.id)[0]
    assert db.get_scene(scene.id).status is SceneStatus.ERROR
    db.close()


@requires_ffmpeg
async def test_cancel_stops_run(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x"))
    item = runner.ingest([video_file])[0]
    runner.prepare_media(item.id)
    runner.cancel()
    stats = await runner.run_media(item.id)
    assert client.calls == []
    assert stats.failed == 0
    assert db.get_media(item.id).status is MediaStatus.READY
    db.close()


@requires_ffmpeg
async def test_run_over_all_media(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = GraphRunner(db, settings, client=FakeClient())
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x"))
    runner.ingest([image_file])
    runner.ingest([image_file])  # same path: one media item
    stats = await runner.run()
    assert stats.media == 1
    assert stats.failed == 0
    db.close()


@requires_ffmpeg
async def test_run_scene_touches_one_scene(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    pipeline = one_node_graph(ImageNode, prompt_text="x")
    pipeline.scene_detection = SceneDetection(
        threshold=0.1, min_scene_seconds=0.2, adaptive=False
    )
    db.set_pipeline(pipeline)
    item = runner.ingest([video_file])[0]
    runner.prepare_media(item.id)
    scenes = db.list_scenes(item.id)
    await runner.run_scene(item, scenes[1], db.get_pipeline())
    assert len(client.calls) == 1
    assert db.list_outputs(scene_id=scenes[0].id) == []
    assert len(db.list_outputs(scene_id=scenes[1].id)) == 1
    db.close()


# ------------------------------------------------------- graph-level behaviour
@requires_ffmpeg
async def test_fan_out_runs_the_model_once(tmp_path: Path, image_file: Path):
    """One caption feeding two consumers must be one model call, not two."""

    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                TemplateNode(id="tpl", template="Pick the tags.\n{tag_list}\n{a}"),
                TagsNode(id="tags", max_tags=3),
                CombineNode(id="block"),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "tpl", to_port="a"),
                E("describe", "block", to_port="items"),
                E("tpl", "tags"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    caption_calls = [call for call in client.calls if call["prompt"] == "describe"]
    assert len(caption_calls) == 1
    db.close()


@requires_ffmpeg
async def test_media_title_from_filename_and_captions(tmp_path: Path, image_file: Path):
    """The acceptance example: a media-level node fed by an aggregate block."""

    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient(
        [
            ("Write a title", "Red Room Opening"),
            ("describe", "a red frame"),
        ]
    )
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                CombineNode(id="block"),
                TemplateNode(
                    id="title_prompt", template="Write a title.\nFile: {media_name}\n\n{a}"
                ),
                PromptNode(id="title"),
                StoreFieldNode(id="store_title", field="title"),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "block", to_port="items"),
                E("block", "title_prompt", to_port="a"),
                E("title_prompt", "title"),
                E("title", "store_title", to_port="value"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 0
    detail = db.get_media_detail(item.id)
    assert detail.title == "Red Room Opening"
    assert [o.node_id for o in detail.outputs] == ["title"]
    title_call = next(call for call in client.calls if "Write a title" in call["prompt"])
    assert f"File: {image_file.name}" in title_call["prompt"]
    assert "a red frame" in title_call["prompt"]
    db.close()


@requires_ffmpeg
async def test_editing_a_media_node_only_reruns_that_node(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient()
    runner = GraphRunner(db, settings, client=client)
    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="caption_prompt", text="describe"),
            ImageNode(id="describe"),
            CombineNode(id="block"),
            TemplateNode(id="title_prompt", template="Title it:\n{a}"),
            PromptNode(id="title"),
        ],
        edges=[
            E("caption_prompt", "describe"),
            E("describe", "block", to_port="items"),
            E("block", "title_prompt", to_port="a"),
            E("title_prompt", "title"),
        ],
    )
    db.set_pipeline(pipeline)
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 2

    # Rewriting the title prompt invalidates the title and nothing upstream.
    edited = pipeline.model_copy(deep=True)
    for node in edited.nodes:
        if node.id == "title_prompt":
            node.template = "Give me a title:\n{a}"
    db.set_pipeline(edited)
    client.calls.clear()
    await runner.run_media(item.id)
    assert len(client.calls) == 1
    assert client.calls[0]["prompt"].startswith("Give me a title:")
    db.close()


@requires_ffmpeg
async def test_changing_a_caption_prompt_reruns_the_chain(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient()
    runner = GraphRunner(db, settings, client=client)
    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="caption_prompt", text="describe"),
            ImageNode(id="describe"),
            CombineNode(id="block"),
            TemplateNode(id="title_prompt", template="Title:\n{a}"),
            PromptNode(id="title"),
        ],
        edges=[
            E("caption_prompt", "describe"),
            E("describe", "block", to_port="items"),
            E("block", "title_prompt", to_port="a"),
            E("title_prompt", "title"),
        ],
    )
    db.set_pipeline(pipeline)
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    client.calls.clear()

    edited = pipeline.model_copy(deep=True)
    for node in edited.nodes:
        if node.id == "caption_prompt":
            node.text = "describe it differently"
    db.set_pipeline(edited)
    await runner.run_media(item.id)
    assert [call["prompt"] for call in client.calls] == [
        "describe it differently",
        "Title:\nScene 1 (0.0s-0.0s):\na detailed caption",
    ]
    db.close()


# --------------------------------------------------------------- truncation
@requires_ffmpeg
async def test_truncated_image_caption_retries_with_more_tokens(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(text="cut", model="fake", finish_reason="length"),
            ChatResult(text="complete", model="fake", finish_reason="stop"),
        ]
    )
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(ImageNode, prompt_text="x", max_tokens=64))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    assert client.calls[1]["max_tokens"] == 128
    assert db.list_outputs(scene_id=db.list_scenes(item.id)[0].id)[0].text == "complete"
    db.close()


@requires_ffmpeg
async def test_truncated_video_caption_retries_with_fewer_frames(tmp_path: Path, video_file: Path):
    # One scene at a time: the response queue is shared, so a second scene
    # would interleave its calls with the retry under test.
    settings = _settings(tmp_path, concurrency=1)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(
                text="cut", model="fake", finish_reason="length", usage={"prompt_tokens": 3000}
            ),
            ChatResult(text="complete", model="fake", finish_reason="stop"),
        ]
    )
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(one_node_graph(VideoNode, prompt_text="x", max_frames=4))
    item = runner.ingest([video_file])[0]
    await runner.run_media(item.id)
    first_images = [p for p in _user_content(client.calls[0]) if p["type"] == "image_url"]
    second_images = [p for p in _user_content(client.calls[1]) if p["type"] == "image_url"]
    assert len(first_images) == 4
    assert len(second_images) == 2
    db.close()


class _TruncatedTagsClient(RouterClient):
    """Answers captions normally, but needs a bigger budget for tags."""

    def __init__(self) -> None:
        super().__init__([("Pick the tags", '{"tags": ["night"]}')])

    async def chat(self, messages, **kwargs):
        text = user_text(messages)
        if "Pick the tags" in text and kwargs.get("max_tokens", 0) < 128:
            self.calls.append({"messages": messages, "prompt": text, **kwargs})
            return ChatResult(text="not json", model="fake", finish_reason="length")
        return await super().chat(messages, **kwargs)


@requires_ffmpeg
async def test_truncated_tags_retry(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = _TruncatedTagsClient()
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                TemplateNode(id="tag_prompt", template="Pick the tags.\n{tag_list}\n{a}"),
                TagsNode(id="tags", max_tokens=64),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "tag_prompt", to_port="a"),
                E("tag_prompt", "tags"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 3
    assert client.calls[2]["max_tokens"] == 128
    scene_outputs = db.list_outputs(scene_id=db.list_scenes(item.id)[0].id)
    tagged = next(o for o in scene_outputs if o.kind is OutputKind.TAGS)
    assert json.loads(tagged.text) == ["night"]
    db.close()


def test_plan_units_counts_scene_fan_out():
    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="prompt", text="x"),
            ImageNode(id="describe"),
            CombineNode(id="block"),
            PromptNode(id="title"),
            TemplateNode(id="tpl", template="{a}"),
        ],
        edges=[
            E("prompt", "describe"),
            E("describe", "block", to_port="items"),
            E("block", "tpl", to_port="a"),
            E("tpl", "title"),
        ],
    )
    scenes = [
        type("S", (), {"id": index})()  # plan_units only needs len()
        for index in range(3)
    ]
    # 4 nodes at scene level (prompt, describe, block? no: block is media) ...
    levels = pipeline.levels()
    assert levels["block"] is NodeLevel.media
    expected = sum(
        3 if levels[node.id] is NodeLevel.scene else 1 for node in pipeline.enabled_nodes
    )
    assert plan_units(pipeline, scenes) == expected  # type: ignore[arg-type]
    # the targeted node plus every input it reads: title, tpl, block,
    # 3 scenes * describe, prompt
    assert plan_units(pipeline, scenes, RunOptions(node_ids=["title"])) == 7  # type: ignore[arg-type]


def test_reply_prefix_can_be_disabled_per_node(tmp_path: Path):
    """A media-level label (a title) must not inherit the caption prefill."""

    settings = _settings(tmp_path)
    runner = GraphRunner(_db(settings), settings, client=FakeClient())
    keeps = ImageNode(id="a")
    drops = PromptNode(id="b", use_reply_prefix=False)
    pipeline = Pipeline(reply_prefix="Result:", nodes=[keeps, drops])
    assert runner.reply_prefix(pipeline, keeps) == "Result:"
    assert runner.reply_prefix(pipeline, drops) is None


def test_plan_units_can_ignore_the_media_branch():
    """A single-scene run never touches media-level nodes, so it must not count them."""

    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="prompt", text="x"),
            ImageNode(id="describe"),
            CombineNode(id="block"),
            PromptNode(id="title"),
        ],
        edges=[
            E("prompt", "describe"),
            E("describe", "block", to_port="items"),
            E("block", "title", to_port="prompt"),
        ],
    )
    scenes = [type("S", (), {"id": index})() for index in range(2)]  # type: ignore[misc]
    everything = plan_units(pipeline, scenes)  # type: ignore[arg-type]
    single = plan_units(pipeline, scenes[:1], scene_only=True)  # type: ignore[arg-type]
    # whole graph: prompt + 2 scenes * describe + block + title
    assert everything == 1 + 2 + 1 + 1
    # one scene: `describe` plus the literal it reads, nothing media-level
    assert single == 2


@requires_ffmpeg
async def test_targeted_force_reruns_only_the_named_node(tmp_path: Path, image_file: Path):
    """Refreshing a title must not re-caption the scenes it reads."""

    settings = _settings(tmp_path)
    db = _db(settings)
    client = RouterClient([("Write a title", "first title")])
    runner = GraphRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            nodes=[
                LiteralNode(id="caption_prompt", text="describe"),
                ImageNode(id="describe"),
                CombineNode(id="block"),
                TemplateNode(id="title_prompt", template="Write a title:\n{a}"),
                PromptNode(id="title"),
            ],
            edges=[
                E("caption_prompt", "describe"),
                E("describe", "block", to_port="items"),
                E("block", "title_prompt", to_port="a"),
                E("title_prompt", "title"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert [call["prompt"] for call in client.calls] == [
        "describe",
        "Write a title:\nScene 1 (0.0s-0.0s):\na detailed caption",
    ]

    # Only the title is asked for: the caption comes from the cache, the title
    # from the model again.
    client.rules = [("Write a title", "second title")]
    client.calls.clear()
    await runner.run_media(
        item.id, options=RunOptions(node_ids=["title"], force=True), prepare=False
    )
    assert len(client.calls) == 1
    assert client.calls[0]["prompt"].startswith("Write a title:")
    outputs = db.list_outputs(media_id=item.id, scope=NodeLevel.media)
    assert [o.text for o in outputs if o.node_id == "title"] == ["second title"]


def test_plan_units_counts_inputs_of_a_targeted_run():
    """A targeted refresh still evaluates its inputs, so they are part of `total`."""

    pipeline = Pipeline(
        nodes=[
            LiteralNode(id="prompt", text="x"),
            ImageNode(id="describe"),
            CombineNode(id="block"),
            PromptNode(id="title"),
            PromptNode(id="unrelated"),
        ],
        edges=[
            E("prompt", "describe"),
            E("describe", "block", to_port="items"),
            E("block", "title", to_port="prompt"),
        ],
    )
    scenes = [type("S", (), {"id": 1})()]  # type: ignore[misc]
    # title + title_prompt? none here: title <- block <- describe <- prompt
    total = plan_units(pipeline, scenes, RunOptions(node_ids=["title"]))  # type: ignore[arg-type]
    assert total == 4  # title, block, describe, prompt — not `unrelated`
