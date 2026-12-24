"""Hide faces, codes or text in photos, folders and videos.

Detection is not perfect: frontal-face detection misses profiles, tilted and
very small faces. Review the output before relying on it for privacy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .. import AnnotationSet, BoundingBox, Imazing, ImazingError
from ._common import as_bgr_image, open_video, same_file, write_video

logger = logging.getLogger(__name__)

_FINDERS = {"faces": "find_faces", "codes": "find_codes", "text": "find_text"}
_METHODS = ("pixelate", "blur", "blackout")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _as_boxes(found) -> list[BoundingBox]:
    if isinstance(found, AnnotationSet):
        return list(found.boxes) + [p.bounding_box() for p in found.polygons if p.points]
    return [b if isinstance(b, BoundingBox) else BoundingBox(*map(float, b)) for b in found]


def _target_list(targets):
    if isinstance(targets, str) or callable(targets):
        targets = [targets]
    targets = list(targets)
    for target in targets:
        if not callable(target) and target not in _FINDERS:
            raise ValueError(f"Unknown target {target!r}. Options: {', '.join(_FINDERS)} or a function.")
    return targets


def find_sensitive(source, targets="faces", detector_options=None) -> AnnotationSet:
    """What :func:`anonymize` would hide.

    ``targets`` is ``"faces"``, ``"codes"`` (QR and barcodes), ``"text"``, a
    function taking an ``Imazing`` and returning boxes, or a list mixing these.
    ``detector_options`` maps a target name to keyword arguments for its finder,
    e.g. ``{"faces": {"min_neighbors": 6}}``.
    """
    image = source if isinstance(source, Imazing) else Imazing(source)
    options = detector_options or {}
    boxes: list[BoundingBox] = []
    for target in _target_list(targets):
        if callable(target):
            boxes += _as_boxes(target(image.clone()))
        else:
            boxes += _as_boxes(getattr(image, _FINDERS[target])(**options.get(target, {})))
    return AnnotationSet(boxes=boxes)


def _hide(image: Imazing, boxes, method, strength):
    """Apply ``method`` to ``boxes`` of ``image`` in place."""
    for box in boxes:
        face = box.label == "face"
        area = dict(region=box, shape="ellipse" if face else "rect",
                    expand=0.3 if face else 0.08, feather=0.1 if face else 0.0)
        if method == "pixelate":
            image.pixelate(strength or (8 if face else 4), **area)
        elif method == "blur":
            image.blur("gaussian", strength or max(15, int(max(box.width, box.height))), **area)
        else:
            area["feather"] = 0.0
            image.adjust_brightness_contrast(alpha=0, beta=0, **area)


def anonymize(source, targets="faces", method="pixelate", strength=None, detector_options=None) -> Imazing:
    """A copy of ``source`` with every detected target hidden.

    Args:
        targets: see :func:`find_sensitive`.
        method: ``"pixelate"``, ``"blur"`` or ``"blackout"``.
        strength: mosaic blocks across a region (fewer hides more) for
            pixelate, or kernel size (larger hides more) for blur.

        anonymize("group.jpg").save("safe.jpg")
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}.")
    image = as_bgr_image(source)
    _hide(image, find_sensitive(image, targets, detector_options).boxes, method, strength)
    return image


@dataclass
class FileResult:
    source: str
    output: str | None
    regions: int = 0
    error: str | None = None


def anonymize_folder(input_dir, output_dir, recursive: bool = False, **options) -> list[FileResult]:
    """:func:`anonymize` every image in a folder, keeping names and sub-folders.

    A file that fails is reported in the returned list and nothing is written for
    it. Saved files carry no EXIF data (so no GPS position either). ``options``
    are passed to :func:`anonymize`.
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {str(input_dir)!r}.")
    source_root, target_root = input_dir.resolve(), output_dir.resolve()
    if target_root == source_root or source_root in target_root.parents or target_root in source_root.parents:
        raise ValueError("output_dir and input_dir must be separate folders, neither inside the other.")

    targets = _target_list(options.get("targets", "faces"))  # fail now, not once per file
    method = options.get("method", "pixelate")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}.")

    results = []
    paths = input_dir.rglob("*") if recursive else input_dir.glob("*")
    for path in sorted(p for p in paths if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES):
        destination = output_dir / path.relative_to(input_dir)
        try:
            image = as_bgr_image(path)
            found = find_sensitive(image, targets, options.get("detector_options"))
            _hide(image, found.boxes, method, options.get("strength"))
            image.save(destination)
            results.append(FileResult(str(path), str(destination), len(found)))
        except ImportError:
            raise  # a missing dependency would fail every file the same way
        except Exception as exc:
            logger.warning("could not anonymize %s: %s", path, exc)
            results.append(FileResult(str(path), None, error=str(exc)))
    return results


def _fill_gaps(per_frame, hold):
    """Add to each frame the boxes seen within ``hold`` frames of it that it lacks.

    Detectors flicker; one missed frame is enough to show a face.
    """
    filled = []
    for index, own in enumerate(per_frame):
        boxes = list(own)
        for distance in range(1, hold + 1):
            for other in (index - distance, index + distance):
                if 0 <= other < len(per_frame):
                    boxes += [b for b in per_frame[other] if all(b.iou(k) < 0.2 for k in boxes)]
        filled.append(boxes)
    return filled


def anonymize_video(input_path, output_path, targets="faces", method="pixelate", strength=None,
                    hold: int = 8, detector_options=None) -> dict:
    """Write a copy of a video with every detected target hidden.

    The video is read twice: first to detect, then to write. A target missed in
    some frames is still covered if it was detected within ``hold`` frames
    before or after. Audio is not carried over.

    Returns counts: ``frames``, ``frames_with_detections`` and
    ``frames_covered`` (after filling gaps).
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}.")
    if hold < 0:
        raise ValueError(f"hold must be >= 0, got {hold}.")
    if same_file(input_path, output_path):
        raise ValueError("output_path must differ from input_path.")

    with open_video(input_path) as stream:
        detections = [find_sensitive(frame, targets, detector_options).boxes for frame in stream]
    if not detections:
        raise ImazingError(f"No frames could be read from {input_path!r}.")
    filled = _fill_gaps(detections, int(hold))

    with open_video(input_path) as stream:
        def hidden():
            for index, frame in enumerate(stream):
                # A second decode that yields more frames than the first gets
                # freshly detected rather than written through untouched.
                boxes = filled[index] if index < len(filled) else find_sensitive(
                    frame, targets, detector_options).boxes
                _hide(frame, boxes, method, strength)
                yield frame

        written = write_video(output_path, hidden(), stream.fps)

    return {
        "frames": written,
        "frames_with_detections": sum(1 for boxes in detections if boxes),
        "frames_covered": sum(1 for boxes in filled if boxes),
    }
