from __future__ import annotations

import json

from oznach.db import Database
from oznach.schemas import (
    JobKind,
    JobStatus,
    LiteralNode,
    MediaKind,
    MediaStatus,
    NodeLevel,
    OutputKind,
    Pipeline,
    SceneStatus,
    TagUpsert,
)


def add_output(db: Database, media_id: int, scene_id: int | None, **kwargs):
    """Shorthand for ``upsert_output`` with the boring fields filled in."""

    payload = {
        "scope": NodeLevel.scene if scene_id is not None else NodeLevel.media,
        "media_id": media_id,
        "scene_id": scene_id,
        "node_id": "describe",
        "node_name": "Describe",
        "node_type": "image",
        "kind": OutputKind.CAPTION,
        "node_hash": "h",
        "text": "hello",
        **kwargs,
    }
    return db.upsert_output(**payload)


def test_seed_installs_pipeline_and_tags(db: Database):
    assert db.get_pipeline().nodes
    assert len(db.list_tags()) > 20
    assert db.get_meta("tags_seeded") == "1"


def test_pipeline_roundtrip(db: Database):
    pipeline = Pipeline(nodes=[LiteralNode(id="only", text="describe")])
    db.set_pipeline(pipeline)
    assert db.get_pipeline().nodes[0].id == "only"
    reset = db.reset_pipeline()
    assert reset.nodes[0].id != "only"


def test_media_upsert_and_lookup(db: Database):
    item, created = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO, size=10, mtime=1.0)
    assert created is True
    assert item.id > 0
    again, created = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO, size=20, mtime=2.0)
    assert created is False
    assert again.id == item.id
    assert again.size == 20
    assert db.get_media_by_path("/tmp/a.mp4").id == item.id


def test_media_listing_and_counts(db: Database):
    first, _ = db.upsert_media("/tmp/one.jpg", MediaKind.IMAGE)
    second, _ = db.upsert_media("/tmp/two.mp4", MediaKind.VIDEO)
    db.set_media_status(first.id, MediaStatus.DONE)
    assert [item.id for item in db.list_media(kind=MediaKind.IMAGE)] == [first.id]
    assert [item.id for item in db.list_media(status=MediaStatus.DONE)] == [first.id]
    assert len(db.list_media(query="two")) == 1
    assert db.count_media() == 2
    assert db.count_media(MediaStatus.DONE) == 1


def test_scenes_replace_and_output_counts(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scenes = db.replace_scenes(item.id, [(0.0, 1.0), (1.0, 2.5)])
    assert len(scenes) == 2
    assert scenes[1].start == 1.0
    add_output(db, item.id, scenes[0].id, usage={"total_tokens": 3}, latency_ms=12)
    scene_outputs = db.list_outputs(scene_id=scenes[0].id)
    assert len(scene_outputs) == 1
    assert scene_outputs[0].usage == {"total_tokens": 3}
    assert (
        db.get_output(
            scope=NodeLevel.scene,
            media_id=item.id,
            scene_id=scenes[0].id,
            node_id="describe",
            node_hash="h",
        )
        is not None
    )
    assert db.count_captions(item.id) == 1
    detail = db.get_media_detail(item.id)
    assert detail.scene_count == 2
    assert detail.caption_count == 1
    assert detail.scenes[0].outputs[0].text == "hello"


def test_media_scope_outputs_do_not_leak_into_scenes(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scenes = db.replace_scenes(item.id, [(0.0, 1.0)])
    add_output(db, item.id, None, node_id="title", text="A title")
    detail = db.get_media_detail(item.id)
    assert [output.text for output in detail.outputs] == ["A title"]
    assert detail.scenes[0].outputs == []
    assert db.count_captions(item.id) == 1
    assert (
        db.get_output(
            scope=NodeLevel.scene,
            media_id=item.id,
            scene_id=scenes[0].id,
            node_id="title",
            node_hash="h",
        )
        is None
    )


def test_output_upsert_is_idempotent(db: Database):
    item, _ = db.upsert_media("/tmp/a.jpg", MediaKind.IMAGE)
    scene = db.replace_scenes(item.id, [(0.0, 0.0)])[0]
    add_output(db, item.id, scene.id, text="first")
    add_output(db, item.id, scene.id, text="second")
    outputs = db.list_outputs(scene_id=scene.id)
    assert len(outputs) == 1
    assert outputs[0].text == "second"


def test_tags_crud(db: Database):
    tag = db.upsert_tag(TagUpsert(name="red_hair", category="appearance"))
    assert tag.id > 0
    assert db.get_tag(tag.id).name == "red_hair"
    assert db.get_tags_by_names(["red_hair"])["red_hair"].id == tag.id
    assert len(db.list_tags(query="red")) >= 1
    assert db.delete_tag(tag.id) is True
    assert db.delete_tag(tag.id) is False


def test_upsert_tags_replace(db: Database):
    db.upsert_tags([TagUpsert(name="only_one")], replace=True)
    names = [tag.name for tag in db.list_tags()]
    assert names == ["only_one"]


def test_scene_tags(db: Database):
    db.upsert_tags([TagUpsert(name="night")])
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scene = db.replace_scenes(item.id, [(0.0, 1.0)])[0]
    count = db.set_scene_tags(scene.id, [("night", 0.9)], source="tags")
    assert count == 1
    tags = db.get_scene_tags(scene.id)
    assert tags[0].tag.name == "night"
    assert tags[0].confidence == 0.9
    # Replacing the same source removes the old rows first.
    db.set_scene_tags(scene.id, [("night", 0.5)], source="tags")
    assert len(db.get_scene_tags(scene.id)) == 1


def test_scene_tags_allow_new(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scene = db.replace_scenes(item.id, [(0.0, 1.0)])[0]
    db.set_scene_tags(scene.id, [("brand_new", None)], source="tags", allow_new=True)
    assert [t.tag.name for t in db.get_scene_tags(scene.id)] == ["brand_new"]
    # Unknown tags are skipped when allow_new is False.
    db.set_scene_tags(scene.id, [("unknown_tag", None)], source="other")
    assert "unknown_tag" not in [t.tag.name for t in db.get_scene_tags(scene.id)]


def test_media_fields(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    db.set_media_field(item.id, "title", "A title")
    db.set_media_field(item.id, "description", "A description")
    refreshed = db.get_media(item.id)
    assert refreshed.title == "A title"
    assert refreshed.description == "A description"


def test_media_filtering_by_captions(db: Database):
    with_caption, _ = db.upsert_media("/tmp/one.jpg", MediaKind.IMAGE)
    without_caption, _ = db.upsert_media("/tmp/two.jpg", MediaKind.IMAGE)
    scene = db.replace_scenes(with_caption.id, [(0.0, 0.0)])[0]
    add_output(db, with_caption.id, scene.id, text="a blonde woman")
    assert [item.id for item in db.list_media(has_captions=True)] == [with_caption.id]
    assert [item.id for item in db.list_media(has_captions=False)] == [without_caption.id]
    assert [item.id for item in db.list_media(caption_query="blonde")] == [with_caption.id]
    assert db.list_media(caption_query="nothing here") == []


def test_jobs_lifecycle(db: Database):
    job = db.create_job(JobKind.RUN, {"force": False})
    assert job.status is JobStatus.QUEUED
    db.update_job(job.id, status=JobStatus.RUNNING, started=True, total=3)
    db.increment_job(job.id, done=2, failed=1)
    running = db.get_job(job.id)
    assert running.done == 2
    assert running.failed == 1
    assert running.progress == 1.0
    assert db.request_cancel(job.id) is True
    assert db.is_cancel_requested(job.id) is True
    db.update_job(job.id, status=JobStatus.DONE, finished=True)
    assert db.list_jobs()[0].id == job.id
    assert db.list_jobs(status=JobStatus.DONE)[0].id == job.id


def test_recover_interrupted_jobs(db: Database):
    job = db.create_job(JobKind.RUN, {})
    db.update_job(job.id, status=JobStatus.RUNNING, started=True)
    recovered = db.recover_interrupted_jobs()
    assert [item.id for item in recovered] == [job.id]
    assert db.get_job(job.id).status is JobStatus.FAILED


def test_stats_and_export(db: Database):
    db.upsert_tags([TagUpsert(name="night")])
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO, duration=4.0)
    scene = db.replace_scenes(item.id, [(0.0, 2.0), (2.0, 4.0)])[0]
    add_output(db, item.id, scene.id, text="a caption")
    add_output(db, item.id, None, node_id="title", node_type="prompt", text="a title")
    db.set_media_field(item.id, "title", "a title")
    db.set_scene_tags(scene.id, [("night", 0.8)], source="tags")
    stats = db.stats()
    assert stats.media == 1
    assert stats.scenes == 2
    assert stats.captions == 2
    assert stats.scene_tags == 1
    rows = list(db.iter_export_rows())
    assert len(rows) == 1
    assert rows[0]["scenes"][0]["outputs"][0]["text"] == "a caption"
    assert rows[0]["outputs"][0]["text"] == "a title"
    assert rows[0]["title"] == "a title"
    assert rows[0]["scenes"][0]["tags"] == ["night"]
    json.dumps(rows)


def test_scene_status_and_keyframe(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scene = db.replace_scenes(item.id, [(0.0, 1.0)])[0]
    db.update_scene(scene.id, keyframe="/tmp/k.jpg", status=SceneStatus.DONE)
    updated = db.get_scene(scene.id)
    assert updated.keyframe == "/tmp/k.jpg"
    assert updated.status is SceneStatus.DONE


def test_delete_media_cascades(db: Database):
    item, _ = db.upsert_media("/tmp/a.mp4", MediaKind.VIDEO)
    scene = db.replace_scenes(item.id, [(0.0, 1.0)])[0]
    add_output(db, item.id, scene.id)
    assert db.delete_media(item.id) is True
    assert db.count_scenes() == 0
    assert db.list_outputs(media_id=item.id) == []


def test_open_database_helper(tmp_path):
    from oznach.db import open_database

    db = open_database(tmp_path / "custom.db")
    try:
        assert db.get_pipeline().nodes
    finally:
        db.close()


def test_iter_media_ids_batches(db: Database):
    for index in range(5):
        db.upsert_media(f"/tmp/file{index}.jpg", MediaKind.IMAGE)
    assert list(db.iter_media_ids(batch_size=2)) == [1, 2, 3, 4, 5]
    from oznach.schemas import MediaStatus

    db.set_media_status(2, MediaStatus.DONE)
    assert list(db.iter_media_ids(status=MediaStatus.DONE)) == [2]


def test_new_hash_supersedes_old_output(db: Database):
    item, _ = db.upsert_media("/tmp/a.jpg", MediaKind.IMAGE)
    scene = db.replace_scenes(item.id, [(0.0, 0.0)])[0]
    add_output(db, item.id, scene.id, node_hash="old", text="old text")
    add_output(db, item.id, scene.id, node_hash="new", text="new text")
    outputs = db.list_outputs(scene_id=scene.id)
    assert len(outputs) == 1
    assert outputs[0].node_hash == "new"
    assert outputs[0].text == "new text"
    # The old hash is no longer cached, but the new one is.
    assert (
        db.get_output(
            scope=NodeLevel.scene,
            media_id=item.id,
            scene_id=scene.id,
            node_id="describe",
            node_hash="old",
        )
        is None
    )
    assert (
        db.get_output(
            scope=NodeLevel.scene,
            media_id=item.id,
            scene_id=scene.id,
            node_id="describe",
            node_hash="new",
        )
        is not None
    )


def test_migration_moves_legacy_captions(db: Database):
    item, _ = db.upsert_media("/tmp/a.jpg", MediaKind.IMAGE)
    scene = db.replace_scenes(item.id, [(0.0, 0.0)])[0]
    # Recreate the pre-graph table the way an old database has it.
    db._execute("DROP TABLE IF EXISTS outputs")
    db._execute(
        "CREATE TABLE captions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "scene_id INTEGER NOT NULL, step_id TEXT NOT NULL, step_name TEXT, "
        "step_hash TEXT NOT NULL, method TEXT NOT NULL, prompt TEXT NOT NULL, "
        "model TEXT, text TEXT NOT NULL, usage TEXT, finish_reason TEXT, "
        "latency_ms INTEGER, created_at TEXT NOT NULL)"
    )
    db._execute(
        "INSERT INTO captions(scene_id, step_id, step_name, step_hash, method, "
        "prompt, model, text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (scene.id, "describe", "Describe", "h", "image", "p", "m", "legacy", "now"),
    )
    db._init_schema()
    db.set_meta("outputs_migrated", "")
    db._migrate()
    outputs = db.list_outputs(scene_id=scene.id)
    assert [(o.node_id, o.text) for o in outputs] == [("describe", "legacy")]
    assert db.get_meta("outputs_migrated") == "1"


def test_output_finish_reason_roundtrip(db: Database):
    item, _ = db.upsert_media("/tmp/a.jpg", MediaKind.IMAGE)
    scene = db.replace_scenes(item.id, [(0.0, 0.0)])[0]
    output = add_output(db, item.id, scene.id, text="cut off", finish_reason="length")
    assert output.finish_reason == "length"
    assert db.list_outputs(scene_id=scene.id)[0].finish_reason == "length"
    rows = list(db.iter_export_rows())
    assert rows[0]["scenes"][0]["outputs"][0]["finish_reason"] == "length"
