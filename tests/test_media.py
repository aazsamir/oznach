from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from oznach import media as media_mod
from oznach.schemas import MediaKind, SceneDetection
from tests.conftest import requires_ffmpeg


def test_kind_from_extension():
    assert media_mod.kind_from_extension("a.JPG") is MediaKind.IMAGE
    assert media_mod.kind_from_extension("a.mp4") is MediaKind.VIDEO
    assert media_mod.kind_from_extension("a.txt") is None


@requires_ffmpeg
def test_probe_image(image_file: Path):
    info = media_mod.probe(image_file)
    assert info.kind is MediaKind.IMAGE
    assert info.width == 64
    assert info.height == 64


@requires_ffmpeg
def test_probe_video(video_file: Path):
    info = media_mod.probe(video_file)
    assert info.kind is MediaKind.VIDEO
    assert info.duration and info.duration > 2.0
    assert info.has_video


def test_probe_missing_file(tmp_path: Path):
    with pytest.raises(media_mod.MediaError):
        media_mod.probe(tmp_path / "nope.mp4")


def test_merge_short():
    spans = [(0.0, 0.4), (0.4, 3.0), (3.0, 3.2), (3.2, 6.0)]
    merged = media_mod._merge_short(spans, 1.0)
    assert merged[0][0] == 0.0
    assert merged[-1][1] == 6.0
    assert all(end - start >= 1.0 for start, end in merged)


def test_split_long():
    spans = [(0.0, 10.0)]
    split = media_mod._split_long(spans, 4.0)
    assert len(split) == 3
    assert split[0][0] == 0.0
    assert split[-1][1] == 10.0


def test_split_long_none():
    spans = [(0.0, 10.0)]
    assert media_mod._split_long(spans, None) == spans


@requires_ffmpeg
def test_detect_scenes_disabled(video_file: Path):
    spans = media_mod.detect_scenes(video_file, 3.0, SceneDetection(enabled=False))
    assert spans == [(0.0, 3.0)]


@requires_ffmpeg
def test_detect_scenes_finds_cut(video_file: Path):
    # adaptive off: this test is about finding the cut, not about scene budget
    spans = media_mod.detect_scenes(
        video_file,
        3.0,
        SceneDetection(
            enabled=True, threshold=0.1, min_scene_seconds=0.2, adaptive=False
        ),
    )
    assert len(spans) >= 2
    assert spans[0][0] == 0.0
    assert spans[-1][1] == pytest.approx(3.0, abs=0.2)


@requires_ffmpeg
def test_extract_frame(video_file: Path, tmp_path: Path):
    dest = tmp_path / "frame.jpg"
    media_mod.extract_frame(video_file, 1.0, dest)
    assert dest.exists()
    assert dest.stat().st_size > 0


@requires_ffmpeg
def test_extract_frames(video_file: Path, tmp_path: Path):
    frames = media_mod.extract_frames(video_file, 0.0, 2.0, 3, tmp_path / "frames")
    assert len(frames) == 3
    assert all(frame.exists() for frame in frames)


@requires_ffmpeg
def test_extract_frame_at_stream_end(video_file: Path, tmp_path: Path):
    # Seeking to the end (one frame past the last picture) used to make ffmpeg
    # write nothing at all and blame the jpeg encoder.
    duration = media_mod.probe(video_file).duration
    for index, timestamp in enumerate((duration, duration - 0.001)):
        dest = tmp_path / f"end_{index}.jpg"
        media_mod.extract_frame(video_file, timestamp, dest)
        assert dest.exists() and dest.stat().st_size > 0

    frames = media_mod.extract_frames(video_file, 0.0, duration, 3, tmp_path / "tail")
    assert [frame.exists() for frame in frames] == [True, True, True]
    assert all(frame.stat().st_size > 0 for frame in frames)


@requires_ffmpeg
def test_extract_frame_max_side(image_file: Path, tmp_path: Path):
    dest = tmp_path / "scaled.jpg"
    media_mod.extract_frame(image_file, 0.0, dest, max_side=32)
    info = media_mod.probe(dest)
    assert info.width <= 32


def test_scale_filter_never_upscales():
    assert media_mod._scale_filter(None, None) is None
    expression = media_mod._scale_filter(1280, 512000)
    assert expression is not None
    # ffmpeg's min() only takes two arguments; the expression must nest them.
    assert "min(1280," in expression
    assert "min(iw," in expression


def test_scale_tag():
    assert media_mod.scale_tag(None, None) == ""
    assert media_mod.scale_tag(1280, None) == "s1280"
    assert media_mod.scale_tag(None, 512000) == "p512000"
    assert media_mod.scale_tag(1280, 512000) == "s1280_p512000"


@requires_ffmpeg
def test_resize_image_max_pixels_keeps_aspect(tmp_path: Path):
    src = tmp_path / "wide.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=1920x1080:rate=1:duration=1",
            "-frames:v",
            "1",
            "-y",
            str(src),
        ],
        check=True,
    )
    dest = tmp_path / "scaled.jpg"
    media_mod.resize_image(src, dest, max_pixels=512_000)
    info = media_mod.probe(dest)
    assert info.width and info.height
    # Half a megapixel, within one macroblock of rounding.
    assert info.width * info.height <= 512_000 + 64 * 64
    assert info.width * info.height > 400_000
    # 16:9 stays 16:9.
    assert abs(info.width / info.height - 1920 / 1080) < 0.02


def test_unique_stem():
    assert media_mod.unique_stem("/a/b/some file!.mp4") == "some_file_"
    assert media_mod.unique_stem("simple.mp4") == "simple"


def test_require_ffmpeg():
    # ffmpeg is present in the test environment; this should not raise.
    media_mod.require_ffmpeg()


@requires_ffmpeg
def test_extract_single_frame(video_file: Path, tmp_path: Path):
    frames = media_mod.extract_frames(video_file, 0.0, 1.0, 1, tmp_path / "single")
    assert len(frames) == 1
    assert frames[0].exists()


def test_target_scene_seconds_scales_with_duration():
    detection = SceneDetection()
    assert detection.target_seconds(30) == pytest.approx(12.1, abs=0.2)
    assert detection.target_seconds(60) == pytest.approx(16.0, abs=0.1)
    assert detection.target_seconds(7 * 60) == pytest.approx(34.7, abs=0.5)
    assert detection.target_seconds(60 * 60) == pytest.approx(82.4, abs=0.5)
    # The ceiling stops a very long stream from producing multi-minute scenes,
    # and a 5 s clip does not get sub-second ones.
    assert detection.target_seconds(2 * 3600) == pytest.approx(90.0)
    # A 5 s clip is one scene; the floor keeps sub-second clips from asking for
    # scenes shorter than the detector can resolve.
    assert detection.target_seconds(5) == pytest.approx(5.9, abs=0.1)
    assert detection.target_seconds(1) >= 3.0


def test_target_scene_seconds_can_be_overridden_or_disabled():
    assert SceneDetection(target_scene_seconds=12.5).target_seconds(3600) == 12.5
    assert SceneDetection(adaptive=False).target_seconds(3600) is None
    assert SceneDetection(target_scene_seconds=12.5, adaptive=False).target_seconds(60) == 12.5


def test_coalesce_merges_the_shortest_scenes_first():
    spans = [
        (0.0, 10.0),
        (10.0, 11.0),  # runt
        (11.0, 25.0),
        (25.0, 26.0),  # runt
        (26.0, 40.0),
    ]
    merged = media_mod._coalesce(spans, 3)
    assert len(merged) == 3
    assert merged[0][0] == 0.0 and merged[-1][1] == 40.0
    # every original boundary is either kept or swallowed, never shifted
    assert merged[0] == (0.0, 11.0)
    assert merged[1] == (11.0, 26.0)
    assert merged[2] == (26.0, 40.0)


@requires_ffmpeg
def test_detect_scenes_respects_the_target_length(video_file: Path):
    """A 3 s clip with a cut is one scene when the target says so."""

    spans = media_mod.detect_scenes(
        video_file,
        3.0,
        SceneDetection(threshold=0.1, min_scene_seconds=0.2, target_scene_seconds=2.5),
    )
    assert len(spans) == 1
    assert spans[0][0] == 0.0
    assert spans[0][1] == pytest.approx(3.0, abs=0.2)


def test_adaptive_density_scales_the_target():
    default = SceneDetection()
    sparse = SceneDetection(adaptive_density=2.0)
    dense = SceneDetection(adaptive_density=0.5)
    assert sparse.target_seconds(7 * 60) == pytest.approx(default.target_seconds(420) * 2, rel=0.01)
    assert dense.target_seconds(7 * 60) == pytest.approx(default.target_seconds(420) / 2, rel=0.01)
    # density does not escape the clamp, and a pinned target ignores it
    assert SceneDetection(adaptive_density=5.0).target_seconds(3600) == pytest.approx(90.0)
    pinned = SceneDetection(adaptive_density=2.0, target_scene_seconds=20)
    assert pinned.target_seconds(420) == 20
