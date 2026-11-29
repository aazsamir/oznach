from __future__ import annotations

import pytest
from pydantic import ValidationError

from oznach.defaults import default_pipeline
from oznach.schemas import (
    ImageCaptionStep,
    Pipeline,
    SceneDetection,
    TagStep,
    TagUpsert,
    VideoCaptionStep,
    canonical_hash,
    step_cache_key,
)


def test_default_pipeline_is_valid():
    pipeline = default_pipeline()
    assert pipeline.name == "default"
    assert pipeline.steps
    assert pipeline.caption_steps()
    assert pipeline.tag_steps()


def test_duplicate_step_ids_rejected():
    with pytest.raises(ValidationError):
        Pipeline(
            steps=[
                ImageCaptionStep(id="a", prompt="x"),
                ImageCaptionStep(id="a", prompt="y"),
            ]
        )


def test_invalid_step_id_rejected():
    with pytest.raises(ValidationError):
        ImageCaptionStep(id="Bad Id", prompt="x")


def test_step_lookup():
    pipeline = Pipeline(steps=[ImageCaptionStep(id="describe", prompt="x")])
    assert pipeline.step("describe").id == "describe"
    with pytest.raises(KeyError):
        pipeline.step("missing")


def test_enabled_and_disabled_steps():
    pipeline = Pipeline(
        steps=[
            ImageCaptionStep(id="a", prompt="x"),
            ImageCaptionStep(id="b", prompt="y", enabled=False),
        ]
    )
    assert [step.id for step in pipeline.enabled_steps] == ["a"]


def test_step_cache_key_ignores_cosmetic_fields():
    base = ImageCaptionStep(id="a", prompt="x")
    renamed = base.model_copy(update={"name": "renamed", "enabled": False})
    assert step_cache_key(base, "m") == step_cache_key(renamed, "m")
    changed = base.model_copy(update={"prompt": "different"})
    assert step_cache_key(base, "m") != step_cache_key(changed, "m")
    assert step_cache_key(base, "m") != step_cache_key(base, "other-model")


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


def test_video_step_defaults():
    step = VideoCaptionStep(id="v", prompt="x")
    assert step.max_clip_seconds > 0
    assert step.max_frames >= 1


def test_tag_step_limits():
    step = TagStep(id="t", prompt="x", max_tags=5)
    assert step.max_tags == 5


def test_pipeline_roundtrip_json():
    pipeline = default_pipeline()
    restored = Pipeline.model_validate_json(pipeline.model_dump_json())
    assert restored.model_dump() == pipeline.model_dump()


def test_pipeline_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Pipeline.model_validate({"steps": [{"id": "a", "prompt": "x", "type": "image"}], "nope": 1})


def test_extra_body_defaults_to_none():
    step = ImageCaptionStep(id="a", prompt="x")
    assert step.extra_body is None


def test_video_step_default_frame_count():
    assert VideoCaptionStep(id="v", prompt="x").max_frames == 4
