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
    PipelineError,
    PipelineRunner,
    RunOptions,
    _extract_json,
    parse_tags,
    render_prompt,
)
from oznach.schemas import (
    ImageCaptionStep,
    MediaKind,
    MediaStatus,
    Pipeline,
    SceneDetection,
    TagStep,
    VideoCaptionStep,
    step_cache_key,
)
from tests.conftest import FakeClient, requires_ffmpeg


# ------------------------------------------------------------------ helpers
def test_render_prompt_known_placeholders():
    text = render_prompt(
        "Path {media_path} scene {scene_index} of {scene_duration}s",
        {"media_path": "/x.mp4", "scene_index": 2, "scene_duration": 1.5},
    )
    assert text == "Path /x.mp4 scene 2 of 1.5s"


def test_render_prompt_leaves_unknown_braces():
    text = render_prompt('Return {"tags": []} for {captions}', {"captions": "a"})
    assert text == 'Return {"tags": []} for a'


def test_render_prompt_joins_lists():
    assert render_prompt("{tag_list}", {"tag_list": ["a", "b"]}) == "a\nb"


def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_with_prose():
    assert _extract_json('Sure! {"tags": ["x"]} hope that helps') == {"tags": ["x"]}


def test_extract_json_array():
    assert _extract_json("here: [1, 2]") == [1, 2]


def test_extract_json_invalid():
    with pytest.raises(PipelineError):
        _extract_json("not json at all")


def test_parse_tags_strings():
    pairs = parse_tags(
        '{"tags": ["Red Hair", "night"]}',
        allowed={"red_hair", "night"},
        allow_new=False,
        min_confidence=0.0,
        limit=10,
    )
    assert pairs == [("red_hair", None), ("night", None)]


def test_parse_tags_objects_and_confidence():
    payload = json.dumps(
        {
            "tags": [
                {"tag": "night", "confidence": 0.9},
                {"tag": "day", "confidence": 0.1},
                {"name": "bed"},
            ]
        }
    )
    pairs = parse_tags(
        payload,
        allowed={"night", "day", "bed"},
        allow_new=False,
        min_confidence=0.5,
        limit=10,
    )
    assert pairs == [("night", 0.9), ("bed", None)]


def test_parse_tags_filters_unknown():
    pairs = parse_tags(
        '["night", "unknown"]',
        allowed={"night"},
        allow_new=False,
        min_confidence=0.0,
        limit=10,
    )
    assert pairs == [("night", None)]


def test_parse_tags_allows_new():
    pairs = parse_tags(
        '["brand_new"]',
        allowed={"night"},
        allow_new=True,
        min_confidence=0.0,
        limit=10,
    )
    assert pairs == [("brand_new", None)]


def test_parse_tags_respects_limit():
    pairs = parse_tags(
        '["a", "b", "c"]',
        allowed=None,
        allow_new=True,
        min_confidence=0.0,
        limit=2,
    )
    assert len(pairs) == 2


def test_parse_tags_rejects_bad_shape():
    with pytest.raises(PipelineError):
        parse_tags(
            '{"nope": 1}',
            allowed=None,
            allow_new=True,
            min_confidence=0.0,
            limit=10,
        )


# ------------------------------------------------------------------- ingest
def test_collect_paths(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.mp4").write_bytes(b"x")
    (tmp_path / "note.txt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.png").write_bytes(b"x")

    flat = runner.collect_paths([tmp_path])
    assert {path.name for path in flat} == {"a.jpg", "b.mp4"}

    recursive = runner.collect_paths([tmp_path], recursive=True)
    assert {path.name for path in recursive} == {"a.jpg", "b.mp4", "c.png"}

    with pytest.raises(PipelineError):
        runner.collect_paths([tmp_path / "missing"])


def test_collect_paths_extension_filter(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.mp4").write_bytes(b"x")
    found = runner.collect_paths([tmp_path], extensions=["mp4"])
    assert [path.name for path in found] == ["b.mp4"]


def test_collect_paths_rejects_unsupported(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    bad = tmp_path / "note.txt"
    bad.write_bytes(b"x")
    with pytest.raises(PipelineError):
        runner.collect_paths([bad])


# ------------------------------------------------------------------- runner
def _settings(tmp_path: Path):
    from tests.conftest import make_settings

    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    return settings


def _db(settings):
    return Database(settings.resolved_db_path)


@requires_ffmpeg
async def test_prepare_and_run_image(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    pipeline = Pipeline(steps=[ImageCaptionStep(id="describe", prompt="Describe {media_name}")])
    db.set_pipeline(pipeline)
    item = runner.ingest([image_file])[0]
    assert item.kind is MediaKind.IMAGE

    prepared = runner.prepare_media(item.id)
    assert prepared.scene_count == 1
    scene = db.list_scenes(item.id)[0]
    assert scene.keyframe == str(image_file.resolve())

    stats = await runner.run_media(item.id)
    assert stats.failed == 0
    captions = db.get_captions(scene.id)
    assert len(captions) == 1
    assert captions[0].text == "a detailed caption"
    assert _user_content(client.calls[0])[-1]["text"].startswith("Describe ")
    assert db.get_media(item.id).status is MediaStatus.DONE
    db.close()


@requires_ffmpeg
async def test_second_run_uses_cache(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    first_calls = len(client.calls)
    await runner.run_media(item.id)
    assert len(client.calls) == first_calls
    await runner.run_media(item.id, options=RunOptions(force=True))
    assert len(client.calls) == first_calls + 1
    db.close()


@requires_ffmpeg
async def test_run_only_selected_steps(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            steps=[
                ImageCaptionStep(id="a", prompt="a"),
                ImageCaptionStep(id="b", prompt="b"),
            ]
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id, options=RunOptions(step_ids=["b"]))
    scene = db.list_scenes(item.id)[0]
    assert [caption.step_id for caption in db.get_captions(scene.id)] == ["b"]
    db.close()


@requires_ffmpeg
async def test_reply_prefix_is_sent_as_assistant_prefill(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(responses=[ChatResult(text="People: one woman", model="fake")])
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            reply_prefix="People:",
            steps=[ImageCaptionStep(id="describe", prompt="x")],
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    messages = client.calls[0]["messages"]
    assert messages[-1] == {"role": "assistant", "content": "People:"}
    assert messages[-2]["role"] == "user"
    scene = db.list_scenes(item.id)[0]
    assert db.get_captions(scene.id)[0].text == "People: one woman"
    db.close()


def test_grammar_steps_disable_thinking(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    tag = TagStep(id="tags", prompt="x", json_schema={"type": "object"})
    caption = ImageCaptionStep(id="describe", prompt="x")
    assert runner._extra_body(tag) == {"chat_template_kwargs": {"enable_thinking": False}}
    # Caption steps are untouched unless the setting asks for it.
    assert runner._extra_body(caption) is None


def test_prefix_changes_the_cache_key():
    step = ImageCaptionStep(id="describe", prompt="x")
    assert step_cache_key(step, "m") != step_cache_key(step, "m", prefix="The scene shows")


def test_reply_prefix_comes_from_the_pipeline(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    step = ImageCaptionStep(id="describe", prompt="x")
    on = Pipeline(reply_prefix="A photo of", steps=[step])
    assert runner.reply_prefix(on, step) == "A photo of"
    assert runner.reply_prefix(Pipeline(steps=[step]), step) is None


def test_reply_prefix_skips_grammar_steps(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    tag = TagStep(id="tags", prompt="x")
    schema_step = ImageCaptionStep(id="other", prompt="x", json_schema={"type": "object"})
    pipeline = Pipeline(reply_prefix="The scene shows", steps=[tag, schema_step])
    # Tag steps always run under a JSON-schema grammar, which forbids a prefill.
    assert runner.reply_prefix(pipeline, tag) is None
    assert runner.reply_prefix(pipeline, schema_step) is None


def test_pipeline_system_prompt_applies_with_per_step_override(tmp_path: Path):
    settings = _settings(tmp_path)
    runner = PipelineRunner(_db(settings), settings, client=FakeClient())
    plain = ImageCaptionStep(id="a", prompt="x")
    custom = ImageCaptionStep(id="b", prompt="x", system_prompt="custom")
    pipeline = Pipeline(system_prompt="pipeline-wide", steps=[plain, custom])
    assert runner.effective_step(pipeline, plain).system_prompt == "pipeline-wide"
    assert runner.effective_step(pipeline, custom).system_prompt == "custom"
    assert runner.effective_step(Pipeline(steps=[plain]), plain).system_prompt is None


def _user_text(call) -> str:
    """Concatenated text parts of the user message (tags steps carry no images)."""

    content = _user_content(call)
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")


def _user_content(call) -> list[dict]:
    """The user message (a trailing assistant prefill may follow it)."""
    return next(m for m in reversed(call["messages"]) if m["role"] == "user")["content"]


def _decode_image_part(call) -> bytes:
    parts = [p for p in _user_content(call) if p["type"] == "image_url"]
    url = parts[0]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    return base64.b64decode(url.split(",", 1)[1])


@requires_ffmpeg
async def test_image_step_sends_downscaled_frame(tmp_path: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x", max_pixels=128_000)])
    )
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
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    runner = PipelineRunner(db, replace(settings, image_max_pixels=512_000), client=client)
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 1
    # Same pipeline, different frame size: the old caption must not be reused.
    runner = PipelineRunner(db, settings, client=client)
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    db.close()


class _FailsOnFirstStep(FakeClient):
    """Raises for the first caption call, then behaves like FakeClient."""

    async def chat(self, messages, **kwargs):
        if not self.calls:
            self.calls.append({"messages": messages, **kwargs})
            raise RuntimeError("model exploded")
        return await super().chat(messages, **kwargs)


@requires_ffmpeg
async def test_failing_step_keeps_other_steps(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=_FailsOnFirstStep())
    db.set_pipeline(
        Pipeline(
            steps=[
                ImageCaptionStep(id="boom", prompt="x"),
                ImageCaptionStep(id="fine", prompt="y"),
            ]
        )
    )
    item = runner.ingest([image_file])[0]
    runner.prepare_media(item.id)
    scene = db.list_scenes(item.id)[0]

    with pytest.raises(PipelineError, match="boom: model exploded"):
        await runner.caption_scene(item, scene, db.get_pipeline())

    # The healthy step still landed, and the scene records what broke.
    assert [caption.step_id for caption in db.get_captions(scene.id)] == ["fine"]
    refreshed = db.get_scene(scene.id)
    assert refreshed is not None and "boom: model exploded" in (refreshed.error or "")
    db.close()


@requires_ffmpeg
async def test_tag_step(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    db.upsert_tags([], replace=True)
    from oznach.schemas import TagUpsert

    db.upsert_tags([TagUpsert(name="night"), TagUpsert(name="bed")])
    client = FakeClient(responses=[ChatResult(text='{"tags": ["night", "bed", "unknown"]}')])
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            steps=[
                TagStep(
                    id="tags",
                    prompt="Allowed: {tag_list}",
                    include_previous_captions=True,
                )
            ]
        )
    )
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    scene = db.list_scenes(item.id)[0]
    tags = [tag.tag.name for tag in db.get_scene_tags(scene.id)]
    assert tags == ["bed", "night"]
    prompt = _user_content(client.calls[0])
    assert "- night" in prompt
    assert client.calls[0]["json_schema"]["type"] == "object"
    db.close()


@requires_ffmpeg
async def test_media_scoped_tag_step_runs_once(tmp_path: Path, video_file: Path):
    """One request for the whole media, fed every scene's captions."""

    settings = _settings(tmp_path)
    db = _db(settings)
    from oznach.schemas import TagUpsert

    db.upsert_tags([TagUpsert(name="night"), TagUpsert(name="bed")])
    pipeline = Pipeline(
        scene_detection=SceneDetection(
            enabled=True, threshold=0.1, min_scene_seconds=0.5, max_scene_seconds=1.0
        ),
        steps=[
            ImageCaptionStep(id="describe", prompt="x"),
            TagStep(
                id="tags",
                prompt="Captions:\n{captions}",
                scope="media",
                include_previous_captions=True,
            ),
        ],
    )
    db.set_pipeline(pipeline)
    # Detect the scenes first so the scripted replies can line up with them.
    planner = PipelineRunner(db, settings, client=FakeClient())
    item = planner.ingest([video_file])[0]
    planner.prepare_media(item.id)
    scene_count = len(db.list_scenes(item.id))
    client = FakeClient(
        responses=[ChatResult(text=f"caption {index}") for index in range(scene_count)]
        + [ChatResult(text='{"tags": ["night"]}')]
    )
    runner = PipelineRunner(db, settings, client=client)
    await runner.run_media(item.id)

    scenes = db.list_scenes(item.id)
    assert len(scenes) > 1
    tag_calls = [call for call in client.calls if "Scene " in _user_text(call)]
    assert len(tag_calls) == 1, "the tag step must run once for the whole media"
    prompt = _user_text(tag_calls[0])
    assert prompt.count("Scene ") == len(scenes)
    # Tags land on every scene, so per-scene views and exports still work.
    for scene in scenes:
        assert [tag.tag.name for tag in db.get_scene_tags(scene.id)] == ["night"]

    # A second run is free: the caption hash is part of the media tag cache key.
    calls_before = len(client.calls)
    await runner.run_media(item.id)
    assert len(client.calls) == calls_before
    db.close()


@requires_ffmpeg
async def test_media_tag_prompt_is_trimmed_to_a_budget(tmp_path: Path, video_file: Path):
    from oznach import runner as runner_mod

    settings = _settings(tmp_path)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=FakeClient())
    item = runner.ingest([video_file])[0]
    runner.prepare_media(item.id)
    scenes = db.list_scenes(item.id)
    for scene in scenes:
        db.upsert_caption(
            scene.id,
            step_id="describe",
            step_name="describe",
            step_hash="h",
            method="image",
            prompt="p",
            model="m",
            text="x" * 4_000,
        )
    text = runner._media_captions_text(scenes, skip=set())
    assert len(text) <= runner_mod.MEDIA_CAPTION_BUDGET + len(scenes) * 4
    # Every scene still appears, so the model sees the whole clip's shape.
    for scene in scenes:
        assert f"Scene {scene.idx + 1} " in text
    db.close()


@requires_ffmpeg
async def test_scene_caption_ignores_media_tag_steps(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    pipeline = Pipeline(
        steps=[
            ImageCaptionStep(id="describe", prompt="x"),
            TagStep(id="tags", prompt="x", scope="media"),
        ]
    )
    db.set_pipeline(pipeline)
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    scene = db.list_scenes(item.id)[0]

    # Re-captioning the scene alone must not fire the media-wide tag step.
    calls_before = len(client.calls)
    await runner.caption_scene(item, scene, pipeline, options=RunOptions(force=True))
    assert len(client.calls) == calls_before + 1
    assert runner.media_steps(pipeline)[0].id == "tags"
    db.close()


@requires_ffmpeg
async def test_video_step_extracts_frames(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            steps=[
                VideoCaptionStep(id="video", prompt="describe", max_frames=3, max_clip_seconds=1.0)
            ],
            scene_detection=SceneDetection(enabled=False),
        )
    )
    item = runner.ingest([video_file])[0]
    assert item.kind is MediaKind.VIDEO
    await runner.run_media(item.id)
    scene = db.list_scenes(item.id)[0]
    captions = db.get_captions(scene.id)
    assert len(captions) == 1
    images = [part for part in _user_content(client.calls[0]) if part["type"] == "image_url"]
    assert len(images) == 3
    db.close()


@requires_ffmpeg
async def test_failed_step_marks_scene_error(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(responses=[ChatResult(text="")])
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 1
    scene = db.list_scenes(item.id)[0]
    assert scene.status.value == "error"
    assert db.get_media(item.id).status is MediaStatus.ERROR
    db.close()


@requires_ffmpeg
async def test_cancel_stops_run(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    item = runner.ingest([image_file])[0]
    runner.cancel()
    stats = await runner.run_media(item.id)
    assert stats.captions == 0
    db.close()


@requires_ffmpeg
async def test_run_over_all_media(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=FakeClient())
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")]))
    runner.ingest([image_file])
    stats = await runner.run()
    assert stats.media == 1
    assert stats.captions == 1
    db.close()


# ------------------------------------------------------ truncation handling
def test_extra_body_empty_by_default(tmp_path: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=FakeClient())
    assert runner._extra_body(ImageCaptionStep(id="a", prompt="x")) is None
    db.close()


def test_extra_body_disables_thinking_when_enabled(tmp_path: Path):
    from dataclasses import replace

    settings = replace(_settings(tmp_path), disable_thinking=True)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=FakeClient())
    step = ImageCaptionStep(id="a", prompt="x")
    assert runner._extra_body(step) == {"chat_template_kwargs": {"enable_thinking": False}}
    db.close()


def test_extra_body_step_override(tmp_path: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = PipelineRunner(db, settings, client=FakeClient())
    step = ImageCaptionStep(
        id="a",
        prompt="x",
        extra_body={
            "chat_template_kwargs": {"enable_thinking": True, "foo": "bar"},
            "custom": 1,
        },
    )
    assert runner._extra_body(step) == {
        "chat_template_kwargs": {"enable_thinking": True, "foo": "bar"},
        "custom": 1,
    }
    db.close()


@requires_ffmpeg
async def test_truncated_image_caption_retries_with_more_tokens(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(text="cut", finish_reason="length"),
            ChatResult(text="complete", finish_reason="stop"),
        ]
    )
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x", max_tokens=100)]))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    assert client.calls[0]["max_tokens"] == 100
    assert client.calls[1]["max_tokens"] == 200
    caption = db.get_captions(db.list_scenes(item.id)[0].id)[0]
    assert caption.text == "complete"
    assert caption.finish_reason == "stop"
    db.close()


@requires_ffmpeg
async def test_truncated_video_caption_retries_with_fewer_frames(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(text="cut", finish_reason="length"),
            ChatResult(text="complete", finish_reason="stop"),
        ]
    )
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            steps=[
                VideoCaptionStep(
                    id="video",
                    prompt="x",
                    max_frames=4,
                    max_clip_seconds=1.0,
                )
            ],
            scene_detection=SceneDetection(enabled=False),
        )
    )
    item = runner.ingest([video_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    first = [p for p in _user_content(client.calls[0]) if p["type"] == "image_url"]
    second = [p for p in _user_content(client.calls[1]) if p["type"] == "image_url"]
    assert len(first) == 4
    assert len(second) == 2
    caption = db.get_captions(db.list_scenes(item.id)[0].id)[0]
    assert caption.text == "complete"
    db.close()


@requires_ffmpeg
async def test_truncated_tags_retry(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    db.upsert_tags([], replace=True)
    from oznach.schemas import TagUpsert

    db.upsert_tags([TagUpsert(name="night")])
    client = FakeClient(
        responses=[
            ChatResult(text='{"tags": ["night"', finish_reason="length"),
            ChatResult(text='{"tags": ["night"]}', finish_reason="stop"),
        ]
    )
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[TagStep(id="tags", prompt="x", max_tokens=50)]))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert len(client.calls) == 2
    assert client.calls[1]["max_tokens"] == 100
    scene = db.list_scenes(item.id)[0]
    assert [tag.tag.name for tag in db.get_scene_tags(scene.id)] == ["night"]
    db.close()


@requires_ffmpeg
async def test_truncated_image_caption_retries_until_complete(tmp_path: Path, image_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(text="cut1", finish_reason="length"),
            ChatResult(text="cut2", finish_reason="length"),
            ChatResult(text="complete", finish_reason="stop"),
        ]
    )
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x", max_tokens=512)]))
    item = runner.ingest([image_file])[0]
    await runner.run_media(item.id)
    assert [call["max_tokens"] for call in client.calls] == [512, 1024, 2048]
    caption = db.get_captions(db.list_scenes(item.id)[0].id)[0]
    assert caption.text == "complete"
    assert caption.finish_reason == "stop"
    db.close()


@requires_ffmpeg
async def test_video_truncation_reduces_frames_then_tokens(tmp_path: Path, video_file: Path):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient(
        responses=[
            ChatResult(
                text="cut",
                finish_reason="length",
                usage={"prompt_tokens": 3900},
            ),
            ChatResult(
                text="cut",
                finish_reason="length",
                usage={"prompt_tokens": 2000},
            ),
            ChatResult(text="complete", finish_reason="stop"),
        ]
    )
    runner = PipelineRunner(db, settings, client=client)
    db.set_pipeline(
        Pipeline(
            steps=[
                VideoCaptionStep(
                    id="video",
                    prompt="x",
                    max_frames=8,
                    max_tokens=512,
                    max_clip_seconds=1.0,
                )
            ],
            scene_detection=SceneDetection(enabled=False),
        )
    )
    item = runner.ingest([video_file])[0]
    await runner.run_media(item.id)
    frame_counts = [
        len([part for part in _user_content(call) if part["type"] == "image_url"])
        for call in client.calls
    ]
    assert frame_counts == [8, 4, 4]
    assert [call["max_tokens"] for call in client.calls] == [512, 512, 1024]
    db.close()
