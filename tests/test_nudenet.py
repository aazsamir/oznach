"""NudeNet: the pure detection logic, and the node wired into a real graph."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from oznach import nudenet as nudenet_mod
from oznach.db import Database
from oznach.runner import GraphRunner, RunOptions
from oznach.schemas import (
    NODE_TYPE_MAP,
    Edge,
    NodeLevel,
    NudenetNode,
    OutputKind,
    Pipeline,
    PromptNode,
    StoreTagsNode,
    TemplateNode,
)
from tests.conftest import FakeClient, make_settings, requires_ffmpeg, user_text


def detection(label: str, score: float) -> dict:
    return {"class": label, "score": score, "box": [0, 0, 10, 10]}


# ------------------------------------------------------------------ summary
def test_summarise_keeps_the_best_score_per_label():
    per_frame = [
        [detection("FEMALE_BREAST_EXPOSED", 0.51), detection("BELLY_EXPOSED", 0.30)],
        [detection("FEMALE_BREAST_EXPOSED", 0.88)],
    ]
    pairs = nudenet_mod.summarise(
        per_frame,
        labels=["FEMALE_BREAST_EXPOSED", "BELLY_EXPOSED"],
        min_confidence=0.35,
    )
    assert pairs == [("female_breast_exposed", 0.88)]


def test_summarise_drops_unrequested_labels():
    pairs = nudenet_mod.summarise(
        [[detection("FACE_MALE", 0.99), detection("BELLY_EXPOSED", 0.7)]],
        labels=["BELLY_EXPOSED"],
        min_confidence=0.0,
    )
    assert pairs == [("belly_exposed", 0.7)]


def test_summarise_sorts_strongest_first():
    pairs = nudenet_mod.summarise(
        [[detection("BELLY_EXPOSED", 0.5), detection("ANUS_EXPOSED", 0.9)]],
        labels=nudenet_mod.NUDENET_LABELS,
        min_confidence=0.0,
    )
    assert [name for name, _ in pairs] == ["anus_exposed", "belly_exposed"]


def test_summarise_is_empty_without_detections():
    assert nudenet_mod.summarise([[]], labels=nudenet_mod.NUDENET_LABELS, min_confidence=0) == []


def test_describe_is_human_readable():
    assert nudenet_mod.describe([("female_breast_exposed", 0.9123)]) == (
        "female breast exposed (0.91)"
    )
    assert nudenet_mod.describe([]) == ""


def test_model_name():
    assert nudenet_mod.model_name() == "nudenet/320n"
    assert nudenet_mod.model_name("/models/640m.onnx") == "640m.onnx"


def test_default_labels_leave_faces_out():
    assert "FACE_MALE" in nudenet_mod.NUDENET_LABELS
    assert "FACE_MALE" not in nudenet_mod.NUDENET_DEFAULT_LABELS
    assert "FACE_FEMALE" not in nudenet_mod.NUDENET_DEFAULT_LABELS


# -------------------------------------------------------------- detector run
class _FakeSession:
    """Stands in for ``nudenet.NudeDetector`` (no ONNX, no weights)."""

    def __init__(self, *, unreadable: frozenset[str] = frozenset()) -> None:
        self.unreadable = unreadable
        self.calls: list[str] = []

    def detect(self, path: str) -> list[dict]:
        self.calls.append(path)
        if Path(path).name in self.unreadable:
            raise OSError("not an image")
        return [detection("BELLY_EXPOSED", 0.81)]


def test_detect_skips_a_frame_it_cannot_read(monkeypatch):
    session = _FakeSession(unreadable=frozenset({"b.jpg"}))
    monkeypatch.setattr(nudenet_mod, "detector", lambda *a, **k: session)
    per_frame = nudenet_mod.detect(["a.jpg", "b.jpg"])
    assert per_frame == [[detection("BELLY_EXPOSED", 0.81)], []]


def test_detect_fails_when_no_frame_can_be_read(monkeypatch):
    session = _FakeSession(unreadable=frozenset({"a.jpg"}))
    monkeypatch.setattr(nudenet_mod, "detector", lambda *a, **k: session)
    with pytest.raises(nudenet_mod.NudenetError):
        nudenet_mod.detect(["a.jpg"])


def test_scan_forwards_model_options(monkeypatch):
    seen: dict = {}

    def fake_detect(paths, **kwargs):
        seen["paths"] = list(paths)
        seen.update(kwargs)
        return [[detection("BELLY_EXPOSED", 0.9)]]

    monkeypatch.setattr(nudenet_mod, "detect", fake_detect)
    pairs = nudenet_mod.scan(
        ["x.jpg"],
        labels=["BELLY_EXPOSED"],
        min_confidence=0.5,
        model_path="640m.onnx",
        resolution=640,
    )
    assert pairs == [("belly_exposed", 0.9)]
    assert seen == {
        "paths": ["x.jpg"],
        "model_path": "640m.onnx",
        "resolution": 640,
    }


# ------------------------------------------------------------------ schemas
def test_labels_are_normalised_to_model_order():
    node = NudenetNode(id="scan", labels=["belly_exposed", "FACE_MALE"])
    assert node.labels == ["FACE_MALE", "BELLY_EXPOSED"]


def test_unknown_label_is_rejected():
    with pytest.raises(ValidationError):
        NudenetNode(id="scan", labels=["NIPPLES"])


def test_a_detector_without_labels_is_rejected():
    with pytest.raises(ValidationError):
        NudenetNode(id="scan", labels=[])


def test_node_spec_has_both_ports_and_runs_per_scene():
    spec = NODE_TYPE_MAP["nudenet"]
    assert [port.name for port in spec.outputs] == ["tags", "text"]
    assert spec.levels == [NodeLevel.scene]
    pipeline = Pipeline(nodes=[NudenetNode(id="scan")])
    assert pipeline.levels()["scan"] is NodeLevel.scene


# ------------------------------------------------------------------- runner
def _settings(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_dirs()
    return settings


def _db(settings) -> Database:
    return Database(settings.resolved_db_path)


def edge(source: str, target: str, *, to_port: str, from_port: str = "text") -> Edge:
    return Edge(**{"from": source, "from_port": from_port, "to": target, "to_port": to_port})


@requires_ffmpeg
async def test_detector_node_stores_tags_and_caches_the_scan(
    tmp_path: Path, image_file: Path, monkeypatch
):
    settings = _settings(tmp_path)
    db = _db(settings)
    runner = GraphRunner(db, settings, client=FakeClient())
    calls: list[list[str]] = []

    def fake_scan(paths, **kwargs):
        calls.append(list(paths))
        return [("female_breast_exposed", 0.91), ("belly_exposed", 0.5)]

    monkeypatch.setattr("oznach.runner.nudenet_mod.scan", fake_scan)
    db.set_pipeline(
        Pipeline(
            nodes=[
                NudenetNode(
                    id="scan",
                    labels=["FEMALE_BREAST_EXPOSED", "BELLY_EXPOSED"],
                    min_confidence=0.4,
                ),
                StoreTagsNode(id="store", allow_new=True, category="nsfw"),
            ],
            edges=[edge("scan", "store", to_port="tags", from_port="tags")],
        )
    )
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 0, stats.errors

    scene = db.list_scenes(item.id)[0]
    tags = {tag.tag.name: tag for tag in db.get_scene_tags(scene.id)}
    assert set(tags) == {"female_breast_exposed", "belly_exposed"}
    assert tags["female_breast_exposed"].confidence == pytest.approx(0.91)
    assert tags["female_breast_exposed"].tag.category == "nsfw"

    row = next(row for row in db.list_outputs(scene_id=scene.id) if row.node_id == "scan")
    assert row.kind is OutputKind.TAGS
    assert row.model == "nudenet/320n"
    assert row.text == "female breast exposed (0.91)\nbelly exposed (0.50)"
    assert row.data["tags"] == ["female_breast_exposed", "belly_exposed"]
    assert row.data["frames"] == 1

    # A second run reuses the row instead of rescanning the frame.
    await runner.run_media(item.id)
    assert len(calls) == 1
    # ...and --force is the way to actually redo it (1 frame for a still).
    await runner.run_media(item.id, options=RunOptions(force=True))
    assert len(calls) == 2
    db.close()


@requires_ffmpeg
async def test_detector_text_port_feeds_a_prompt(
    tmp_path: Path, image_file: Path, monkeypatch
):
    settings = _settings(tmp_path)
    db = _db(settings)
    client = FakeClient()
    runner = GraphRunner(db, settings, client=client)
    monkeypatch.setattr(
        "oznach.runner.nudenet_mod.scan",
        lambda paths, **kwargs: [("belly_exposed", 0.8)],
    )
    db.set_pipeline(
        Pipeline(
            nodes=[
                NudenetNode(id="scan", frames=2),
                TemplateNode(id="nude_prompt", template="Detected nudity: {a}"),
                PromptNode(id="describe"),
            ],
            edges=[
                edge("scan", "nude_prompt", to_port="a"),
                edge("nude_prompt", "describe", to_port="prompt"),
            ],
        )
    )
    item = runner.ingest([image_file])[0]
    stats = await runner.run_media(item.id)
    assert stats.failed == 0, stats.errors
    assert user_text(client.calls[0]["messages"]) == "Detected nudity: belly exposed (0.80)"
    db.close()
