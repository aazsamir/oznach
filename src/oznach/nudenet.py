"""NudeNet: nudity/body-part detection that runs locally, without an LLM call.

The ``nudenet`` package is an *optional* dependency (``pip install nudenet`` or
``pip install 'oznach[nsfw]'``), so it is imported lazily inside
:func:`detector`; a plain install keeps working and the node fails with an
install hint instead of an ``ImportError`` at module load.

The model is a small YOLOv8n ONNX file (18 body-part classes) that ships inside
the wheel, so only the first call pays for loading it — the session is cached
for the rest of the process.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Every label the bundled 320n model can emit, in the model's class-id order.
NUDENET_LABELS: tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)

#: Faces are noise when the goal is "is this dataset safe": off by default.
NUDENET_DEFAULT_LABELS: tuple[str, ...] = tuple(
    label for label in NUDENET_LABELS if not label.startswith("FACE_")
)


class NudenetError(RuntimeError):
    """NudeNet is not installed, or none of the frames could be read."""


_detectors: dict[tuple[str | None, int], Any] = {}
_detector_lock = threading.Lock()


def detector(model_path: str | None = None, resolution: int = 320) -> Any:
    """The ONNX session for one model file, built once per process.

    One :class:`nudenet.NudeDetector` is thread-safe, so scenes can be scanned
    concurrently under the run's semaphore. Building it imports onnxruntime and
    loads the weights (~1 s), hence the cache.
    """

    key = (model_path, resolution)
    with _detector_lock:
        existing = _detectors.get(key)
        if existing is not None:
            return existing
        try:
            from nudenet import NudeDetector
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise NudenetError(
                "NudeNet is not installed: run `uv pip install nudenet` "
                "(or `pip install 'oznach[nsfw]'`), then retry"
            ) from exc
        session = NudeDetector(
            model_path=str(Path(model_path).expanduser()) if model_path else None,
            inference_resolution=resolution,
        )
        _detectors[key] = session
        return session


def model_name(model_path: str | None = None) -> str:
    """Short name recorded as the output row's ``model`` and used in the hash."""

    return Path(model_path).name if model_path else "nudenet/320n"


def detect(
    paths: Sequence[str | Path],
    *,
    model_path: str | None = None,
    resolution: int = 320,
) -> list[list[dict[str, Any]]]:
    """Raw detections for every frame, ``[]`` for the frames it cannot read.

    A single unreadable frame (a corrupt JPEG from a broken keyframe) must not
    throw away the rest of the scan, but *all* of them failing means the input
    is broken and the node should report it.
    """

    session = detector(model_path, resolution)
    per_frame: list[list[dict[str, Any]]] = []
    unreadable = 0
    for path in paths:
        try:
            per_frame.append(list(session.detect(str(path))))
        except Exception as exc:
            unreadable += 1
            log.warning("NudeNet could not read %s: %s", path, exc)
            per_frame.append([])
    if per_frame and unreadable == len(per_frame):
        raise NudenetError(f"NudeNet could not read any of the {unreadable} frames")
    return per_frame


def summarise(
    per_frame: Iterable[Iterable[dict[str, Any]]],
    *,
    labels: Iterable[str],
    min_confidence: float,
) -> list[tuple[str, float]]:
    """Collapse detections into one ``(tag, best score)`` pair per label.

    The same label seen in two frames keeps its strongest score, and the name is
    lowercased so it fits the tag vocabulary (``female_breast_exposed``).
    """

    allowed = {label.upper() for label in labels}
    best: dict[str, float] = {}
    for detections in per_frame:
        for detection in detections:
            label = str(detection.get("class") or "").upper()
            score = float(detection.get("score") or 0.0)
            if label not in allowed or score < min_confidence:
                continue
            if score > best.get(label, 0.0):
                best[label] = score
    ranked = sorted(best.items(), key=lambda pair: -pair[1])
    return [(label.lower(), score) for label, score in ranked]


def describe(pairs: Iterable[tuple[str, float]]) -> str:
    """Readable lines for the ``text`` port; empty when nothing was found."""

    return "\n".join(f"{label.replace('_', ' ')} ({score:.2f})" for label, score in pairs)


def scan(
    paths: Sequence[str | Path],
    *,
    labels: Iterable[str],
    min_confidence: float,
    model_path: str | None = None,
    resolution: int = 320,
) -> list[tuple[str, float]]:
    """Detect on every frame and reduce it to the tag pairs the node stores."""

    return summarise(
        detect(paths, model_path=model_path, resolution=resolution),
        labels=labels,
        min_confidence=min_confidence,
    )
