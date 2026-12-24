"""Annotation primitives: bounding boxes, polygons, keypoints, masks, and whole-image labels,
plus a per-image container (AnnotationSet) that groups them together."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Iterator

import numpy as np


@dataclass
class BoundingBox:
    """An axis-aligned box in absolute pixel coordinates.
    x -> x + width
    y -> y + height"""

    x: float
    y: float
    width: float
    height: float
    label: str | None = None
    score: float | None = None
    text: str | None = None  # content read from the region (an OCR word, a QR payload, a marker id)

    def __post_init__(self):
        # written as "not >= 0" so NaN is rejected too
        if not (self.width >= 0 and self.height >= 0):
            raise ValueError(
                f"BoundingBox width/height must be non-negative, got width={self.width}, height={self.height}."
            )

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        """``(x, y, width, height)``, the layout ``detect_faces()`` and ``region=`` use."""
        return (self.x, self.y, self.width, self.height)

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over union with ``other``, from 0 (disjoint) to 1 (identical)."""
        iw = min(self.x2, other.x2) - max(self.x, other.x)
        ih = min(self.y2, other.y2) - max(self.y, other.y)
        if iw <= 0 or ih <= 0:
            return 0.0
        inter = iw * ih
        union = self.area + other.area - inter
        return float(inter / union) if union > 0 else 0.0

    def corners(self) -> np.ndarray:
        """The 4 corners as an (4, 2) array: TL, TR, BR, BL."""
        return np.array([
            [self.x, self.y],
            [self.x2, self.y],
            [self.x2, self.y2],
            [self.x, self.y2],
        ], dtype=np.float64)

    def clip(self, width: float, height: float) -> BoundingBox | None:
        """Clips this box to a `width` x `height` frame.

        Returns None if the clipped box has no area (i.e. it's fully
        outside the frame), so callers can drop it from a result list.
        """
        x1, y1 = max(self.x, 0.0), max(self.y, 0.0)
        x2, y2 = min(self.x2, width), min(self.y2, height)
        if x2 <= x1 or y2 <= y1:
            return None
        return replace(self, x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def non_max_suppression(boxes: list[BoundingBox], iou_threshold: float = 0.5) -> list[BoundingBox]:
    """Keep the best-scoring box out of every group of overlapping boxes.

    Boxes are visited from the highest score down (a missing score counts as 0);
    one is kept only if it overlaps no already-kept box by more than ``iou_threshold``.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be between 0 and 1, got {iou_threshold}.")
    kept: list[BoundingBox] = []
    for box in sorted(boxes, key=lambda b: -(b.score or 0.0)):
        if all(box.iou(other) <= iou_threshold for other in kept):
            kept.append(box)
    return kept


@dataclass
class Polygon:
    """A closed polygon as a sequence of (x, y) pixel points."""

    points: list[tuple[float, float]]
    label: str | None = None
    score: float | None = None

    def as_array(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.float64).reshape(-1, 2)

    @property
    def area(self) -> float:
        """Enclosed area via the shoelace formula (0 for fewer than 3 points)."""
        arr = self.as_array()
        if len(arr) < 3:
            return 0.0
        x, y = arr[:, 0], arr[:, 1]
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)

    def bounding_box(self) -> BoundingBox:
        """The smallest axis-aligned box enclosing this polygon."""
        arr = self.as_array()
        if len(arr) == 0:
            raise ValueError("Cannot compute the bounding box of a polygon with no points.")
        x1, y1 = arr.min(axis=0)
        x2, y2 = arr.max(axis=0)
        return BoundingBox(float(x1), float(y1), float(x2 - x1), float(y2 - y1),
                           label=self.label, score=self.score)


@dataclass
class Keypoints:
    """A named or unnamed set of (x, y, visible) points -- e.g. a pose
    skeleton. `visible` follows the common COCO-style convention where 0
    means not visible / not labeled, and any nonzero value means visible.
    """

    points: list[tuple[float, float, int]]
    names: list[str] | None = None
    label: str | None = None

    def as_array(self) -> np.ndarray:
        return np.asarray([(x, y) for x, y, _ in self.points], dtype=np.float64).reshape(-1, 2)


@dataclass
class Mask:
    """A binary segmentation mask, stored as a full-image-sized array so it composes
    directly with the same geometry ops that already work on `Imazing.image`."""

    data: np.ndarray  # 2D array, same H x W as the image it annotates
    label: str | None = None

    def __eq__(self, other):
        # the dataclass-generated __eq__ compares arrays with ==, which raises
        if not isinstance(other, Mask):
            return NotImplemented
        return self.label == other.label and np.array_equal(self.data, other.data)

    __hash__ = None

    def __post_init__(self):
        self.data = np.asarray(self.data)
        if self.data.ndim != 2:
            raise ValueError(f"Mask.data must be a 2D array, got shape {self.data.shape}.")


@dataclass
class Label:
    """An image-level classification label with no associated geometry
    (e.g. 'cat' for a whole photo, as opposed to a labeled region)."""

    name: str
    score: float | None = None


Annotation = BoundingBox | Polygon | Keypoints | Mask | Label


@dataclass
class AnnotationSet:
    """All annotations belonging to a single image."""

    boxes: list[BoundingBox] = field(default_factory=list)
    polygons: list[Polygon] = field(default_factory=list)
    keypoints: list[Keypoints] = field(default_factory=list)
    masks: list[Mask] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)

    def add(self, annotation: Annotation) -> "AnnotationSet":
        """Appends an annotation to the list matching its type."""
        if isinstance(annotation, BoundingBox):
            self.boxes.append(annotation)
        elif isinstance(annotation, Polygon):
            self.polygons.append(annotation)
        elif isinstance(annotation, Keypoints):
            self.keypoints.append(annotation)
        elif isinstance(annotation, Mask):
            self.masks.append(annotation)
        elif isinstance(annotation, Label):
            self.labels.append(annotation)
        else:
            raise TypeError(f"Unsupported annotation type: {type(annotation).__name__}")
        return self

    def is_empty(self) -> bool:
        return not (self.boxes or self.polygons or self.keypoints or self.masks or self.labels)

    def __len__(self) -> int:
        """Total number of annotations of every kind (so an empty set is falsy)."""
        return sum(map(len, (self.boxes, self.polygons, self.keypoints, self.masks, self.labels)))

    def __iter__(self) -> Iterator[Annotation]:
        yield from self.boxes
        yield from self.polygons
        yield from self.keypoints
        yield from self.masks
        yield from self.labels

    def copy(self) -> "AnnotationSet":
        """An independent deep copy."""
        return copy.deepcopy(self)