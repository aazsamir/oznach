"""ffmpeg / ffprobe helpers: probing, scene detection and frame extraction.

Everything here is synchronous and shells out to ffmpeg; callers that live in
an event loop should wrap these in :func:`asyncio.to_thread`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .schemas import MediaKind, SceneDetection

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".avif",
}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".mov",
    ".avi",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
    ".ts",
    ".m2ts",
}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

_CUT_TIME_RE = re.compile(r"lavfi\.scd\.time:\s*([0-9.]+)")
_PTS_RE = re.compile(r"pts_time:([0-9.]+)")


class MediaError(RuntimeError):
    """Raised when ffmpeg/ffprobe cannot process a file."""


@dataclass(slots=True)
class ProbeResult:
    kind: MediaKind
    duration: float | None
    width: int | None
    height: int | None
    codec: str | None
    has_video: bool
    has_audio: bool


def _run(args: list[str], *, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment issue
        raise MediaError(f"missing binary: {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{args[0]} timed out after {timeout}s") from exc


def require_ffmpeg() -> None:
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            raise MediaError(f"{binary} is required but was not found on PATH")


def kind_from_extension(path: str | Path) -> MediaKind | None:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return MediaKind.IMAGE
    if suffix in VIDEO_EXTENSIONS:
        return MediaKind.VIDEO
    return None


def probe(path: str | Path) -> ProbeResult:
    """Probe a media file with ffprobe."""

    path = Path(path)
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=60.0,
    )
    if result.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {result.stderr.strip()[:500]}")
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned invalid JSON for {path}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration: float | None = None
    for candidate in (fmt.get("duration"), (video or {}).get("duration")):
        if candidate not in (None, "N/A"):
            try:
                duration = float(candidate)
                break
            except (TypeError, ValueError):
                continue
    width = height = None
    if video:
        try:
            width = int(video.get("width")) if video.get("width") else None
            height = int(video.get("height")) if video.get("height") else None
        except (TypeError, ValueError):
            width = height = None
    kind = kind_from_extension(path)
    if kind is None:
        kind = MediaKind.VIDEO if duration and duration > 0 else MediaKind.IMAGE
    if kind is MediaKind.IMAGE and video is None:
        # Still fine: ffmpeg reads single images through the same demuxer.
        pass
    return ProbeResult(
        kind=kind,
        duration=duration,
        width=width,
        height=height,
        codec=(video or {}).get("codec_name"),
        has_video=video is not None,
        has_audio=audio is not None,
    )


def _split_long(
    spans: list[tuple[float, float]], max_seconds: float | None
) -> list[tuple[float, float]]:
    if not max_seconds or max_seconds <= 0:
        return spans
    out: list[tuple[float, float]] = []
    for start, end in spans:
        length = end - start
        if length <= max_seconds:
            out.append((start, end))
            continue
        pieces = int(length // max_seconds) + (1 if length % max_seconds else 0)
        step = length / pieces
        for i in range(pieces):
            piece_start = start + i * step
            piece_end = end if i == pieces - 1 else start + (i + 1) * step
            out.append((round(piece_start, 3), round(piece_end, 3)))
    return out


def _coalesce(spans: list[tuple[float, float]], budget: int) -> list[tuple[float, float]]:
    """Merge the shortest scenes into a neighbour until ``budget`` is met.

    Shortest-first keeps the cuts that matter: a 20-second establishing shot
    survives while a 1.2-second flash gets folded into its neighbour.
    """

    merged = list(spans)
    while len(merged) > max(1, budget):
        index = min(range(len(merged)), key=lambda i: merged[i][1] - merged[i][0])
        if index == 0:
            partner = 1
        elif index == len(merged) - 1:
            partner = index - 1
        else:
            left = merged[index - 1][1] - merged[index - 1][0]
            right = merged[index + 1][1] - merged[index + 1][0]
            partner = index - 1 if left <= right else index + 1
        first, second = sorted((index, partner))
        merged[first : second + 1] = [(merged[first][0], merged[second][1])]
    return merged


def _merge_short(spans: list[tuple[float, float]], min_seconds: float) -> list[tuple[float, float]]:
    if min_seconds <= 0 or not spans:
        return spans
    merged: list[tuple[float, float]] = []
    current_start, current_end = spans[0]
    for start, end in spans[1:]:
        if current_end - current_start < min_seconds:
            # Too short to stand alone: swallow the next span.
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    # A trailing runt gets folded into the previous scene.
    while len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < min_seconds:
        _, end = merged.pop()
        merged[-1] = (merged[-1][0], end)
    return merged


def detect_scenes(
    path: str | Path, duration: float, detection: SceneDetection
) -> list[tuple[float, float]]:
    """Return ``(start, end)`` spans for a video.

    Uses ffmpeg's ``scdet`` filter (scene change score) to find cuts, then
    merges short scenes and splits long ones according to the config.
    """

    if not detection.enabled or duration <= 0:
        return [(0.0, round(duration, 3))]

    start_offset = min(detection.skip_start_seconds, duration)
    end_offset = max(0.0, duration - detection.skip_end_seconds)
    if end_offset <= start_offset:
        return [(0.0, round(duration, 3))]

    args = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-ss",
        f"{start_offset:.3f}",
        "-i",
        str(path),
        "-t",
        f"{end_offset - start_offset:.3f}",
        "-an",
        "-filter:v",
        f"scdet=threshold={detection.threshold * 100:.2f}",
        "-f",
        "null",
        "-",
    ]
    result = _run(args, timeout=1800.0)
    if result.returncode != 0:
        raise MediaError(f"ffmpeg scene detection failed for {path}: {result.stderr.strip()[:500]}")

    cuts: list[float] = []
    pattern = _CUT_TIME_RE if _CUT_TIME_RE.search(result.stderr) else _PTS_RE
    for match in pattern.finditer(result.stderr):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        cuts.append(start_offset + value)

    boundaries = [start_offset]
    for cut in sorted(cuts):
        if cut - boundaries[-1] < detection.min_scene_seconds:
            continue
        boundaries.append(cut)
    boundaries.append(end_offset)

    spans = [
        (round(boundaries[i], 3), round(boundaries[i + 1], 3))
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] > boundaries[i]
    ]
    spans = _merge_short(spans, detection.min_scene_seconds)

    # Adaptive: a duration-aware target length. Too many cuts get merged
    # shortest-first; scenes far longer than the target get split (the target
    # doubles as the default maximum).
    target = detection.target_seconds(end_offset - start_offset)
    if target:
        budget = max(1, round((end_offset - start_offset) / target))
        spans = _coalesce(spans, budget)
        spans = _split_long(spans, detection.max_scene_seconds or target * 2)
    else:
        spans = _split_long(spans, detection.max_scene_seconds)
    return spans or [(0.0, round(duration, 3))]


def _scale_filter(max_side: int | None, max_pixels: int | None) -> str | None:
    """An ffmpeg ``scale`` expression that only ever downscales.

    ``max_side`` caps the longer edge. ``max_pixels`` caps ``width * height``,
    which is what multimodal models actually pay for: their image encoder
    turns the picture into a fixed number of tokens derived from its area. For
    an image of area ``iw*ih`` scaled to ``max_pixels`` the width is
    ``sqrt(max_pixels * iw / ih)``; the height follows from the aspect ratio via
    ffmpeg's ``-2`` (keep ratio, round to an even number).
    """
    if not max_side and not max_pixels:
        return None
    limits = ["iw"]
    if max_side:
        limits.append(str(int(max_side)))
    if max_pixels:
        limits.append(f"sqrt({int(max_pixels)}*iw/ih)")
    # ffmpeg's ``min()`` takes exactly two arguments, so fold right-to-left.
    width = limits[-1]
    for limit in reversed(limits[:-1]):
        width = f"min({limit},{width})"
    return f"scale='trunc(({width})/2)*2':-2"


def scale_tag(max_side: int | None, max_pixels: int | None) -> str:
    """A short, filesystem-safe identifier for a resize budget.

    Derived frames are cached on disk, so the budget has to be part of their
    name: otherwise a 0.5 MP run silently reuses the 2 MP frames of an earlier
    run.
    """
    parts: list[str] = []
    if max_side:
        parts.append(f"s{int(max_side)}")
    if max_pixels:
        parts.append(f"p{int(max_pixels)}")
    return "_".join(parts)


def _frame_args(
    path: str | Path, dest: str | Path, seek: list[str], scale: str | None
) -> list[str]:
    args = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        *seek,
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
    ]
    if scale:
        args.extend(["-vf", scale])
    args.extend(["-y", str(dest)])
    return args


def extract_frame(
    path: str | Path,
    timestamp: float,
    dest: str | Path,
    *,
    max_side: int | None = None,
    max_pixels: int | None = None,
) -> Path:
    """Extract one frame at ``timestamp`` into ``dest`` (JPEG)."""

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    scale = _scale_filter(max_side, max_pixels)
    seek = ["-ss", f"{max(0.0, timestamp):.3f}"]
    result = _run(_frame_args(path, dest, seek, scale), timeout=120.0)
    if result.returncode != 0 or not dest.exists():
        # A timestamp at (or within one frame of) the end of the stream has no
        # frame at or after it: ffmpeg decodes nothing and blames the jpeg
        # encoder ("Non full-range YUV is non-standard"). Take the tail instead.
        fallback = _run(_frame_args(path, dest, ["-sseof", "-0.5"], scale), timeout=120.0)
        if fallback.returncode != 0 or not dest.exists():
            raise MediaError(
                f"frame extraction failed for {path} at {timestamp:.3f}s: "
                f"{result.stderr.strip()[:500]}"
            )
    return dest


def resize_image(
    path: str | Path,
    dest: str | Path,
    *,
    max_side: int | None = None,
    max_pixels: int | None = None,
) -> Path:
    """Write a downscaled copy of a still image to ``dest`` (JPEG)."""

    return extract_frame(path, 0.0, dest, max_side=max_side, max_pixels=max_pixels)


def extract_frames(
    path: str | Path,
    start: float,
    end: float,
    count: int,
    dest_dir: str | Path,
    *,
    max_side: int | None = None,
    max_pixels: int | None = None,
) -> list[Path]:
    """Extract ``count`` frames spread evenly across ``[start, end]``."""

    count = max(1, count)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    length = max(0.0, end - start)
    if count == 1:
        timestamps = [start + length / 2]
    else:
        step = length / (count - 1) if length > 0 else 0.0
        timestamps = [start + i * step for i in range(count)]
    # Keep samples off the very end: the stream stops one frame past its last
    # picture, so a sample exactly at ``end`` has nothing to decode.
    if length > 0:
        last = max(start, end - min(0.1, length / 2))
        timestamps = [min(max(start, timestamp), last) for timestamp in timestamps]
    frames: list[Path] = []
    for index, timestamp in enumerate(timestamps):
        dest = dest_dir / f"frame_{index:03d}.jpg"
        frames.append(
            extract_frame(path, timestamp, dest, max_side=max_side, max_pixels=max_pixels)
        )
    return frames


def unique_stem(path: str | Path) -> str:
    """A filesystem-safe stem for derived artifacts."""

    stem = Path(path).stem
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:60]
    return safe or "media"
