"""Annotation-aware image wrapper: pairs an Imazing image with an AnnotationSet and keeps them in sync through geometry operations."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .core import Imazing
from .annotations import AnnotationSet, BoundingBox, Polygon, Keypoints, Mask
from ._validation import NEVER_FORWARD, non_negative_int
from .geometry import (
    apply_random_augmentation,
    clamp_crop_box,
    normalize_size,
    perspective_matrix,
    rotation_geometry,
)


# Two coordinate conventions are in play:
#   * "continuous"  -- annotation coordinates. A box covering the whole of a WxH
#                      image is (0, 0, W, H); pixel i spans [i, i + 1).
#   * "pixel index" -- what cv2.warpAffine / warpPerspective use: pixel i sits at i.
# Boxes/polygons/keypoints are transformed with continuous matrices, image and
# mask pixels with pixel-index matrices. Mixing them up shifts masks by up to a
# pixel relative to the image (e.g. a flipped mask landing one column off).

_SHIFT_TO_CENTRE = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], dtype=np.float64)
_SHIFT_TO_CORNER = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1]], dtype=np.float64)


def _as_3x3(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        return M
    return np.vstack([M, [0.0, 0.0, 1.0]])


def _to_pixel_matrix(M: np.ndarray) -> np.ndarray:
    """continuous-coordinate matrix -> pixel-index matrix (same shape as input)."""
    H = _SHIFT_TO_CORNER @ _as_3x3(M) @ _SHIFT_TO_CENTRE
    return H if np.asarray(M).shape == (3, 3) else H[:2]


def _to_continuous_matrix(M: np.ndarray) -> np.ndarray:
    """pixel-index matrix (what OpenCV warps use) -> continuous-coordinate matrix."""
    H = _SHIFT_TO_CENTRE @ _as_3x3(M) @ _SHIFT_TO_CORNER
    return H if np.asarray(M).shape == (3, 3) else H[:2]


def _transform_points(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Applies a 2x3 affine or 3x3 perspective matrix to an (N, 2) array of
    points, returning the transformed (N, 2) array. Uses OpenCV.
    """
    if len(points) == 0:
        return points.reshape(-1, 2)
    pts = points.reshape(-1, 1, 2).astype(np.float64)
    if M.shape[0] == 2:
        transformed = cv2.transform(pts, M)
    else:
        transformed = cv2.perspectiveTransform(pts, M)
    return transformed.reshape(-1, 2)


# dtypes cv2.warp* can handle directly; anything else is round-tripped via float64
# (exact for integers up to 2**53 with nearest-neighbour sampling).
_WARPABLE = (np.uint8, np.uint16, np.int16, np.float32, np.float64)


def _warp_mask(data: np.ndarray, warp) -> np.ndarray:
    """Warp a mask without altering its values (instance-id masks can hold > 255)."""
    dtype = data.dtype
    if dtype == np.bool_:
        work = data.astype(np.uint8)
    elif dtype.type in _WARPABLE:
        work = data
    else:
        work = data.astype(np.float64)
    return warp(np.ascontiguousarray(work)).astype(dtype)


class AnnotatedImage:
    """Couples an Imazing image with its AnnotationSet, so calling
    .resize()/.crop()/.rotate()/.flip()/.pad()/.warp_perspective()/.augment_random()
    on the pair transforms the image and updates every annotation's coordinates to
    match, instead of requiring the two to be kept in sync by hand.

    Boxes are clipped to the new frame and dropped if they end up with no area.
    Keypoints that land outside the new frame are marked not-visible (v=0) rather than dropped.
    Polygons and masks are transformed but not clipped to the frame -- masks don't need it
    a polygon whose points end up outside the frame is a known limitation:
    correctly clipping a polygon to a rectangle needs a real
    polygon-clipping algorithm (e.g. Sutherland-Hodgman), which is more
    than this needs right now.

    Rotating or applying a perspective warp turns a box into the axis-aligned
    box enclosing its transformed corners, so boxes grow slightly.

    Any other Imazing method (blur, convert_color, draw_rect, get_stats,
    ...) is available directly through this wrapper too, delegated to the
    underlying image, since those don't move annotation coordinates.
    """

    def __init__(self, image: Imazing | str | np.ndarray | bytes, annotations: AnnotationSet | None = None):
        self.image: Imazing = image if isinstance(image, Imazing) else Imazing(image)
        self.annotations: AnnotationSet = annotations if annotations is not None else AnnotationSet()
        self._validate_masks()

    def _validate_masks(self):
        h, w = self.image.shape[:2]
        for mask in self.annotations.masks:
            if mask.data.shape[:2] != (h, w):
                raise ValueError(
                    f"Mask shape {mask.data.shape[:2]} doesn't match the image's "
                    f"current dimensions {(h, w)}."
                )

    def __repr__(self):
        h, w = self.image.shape[:2] if self.image.image is not None else (None, None)
        a = self.annotations
        return (
            f"AnnotatedImage({w}x{h}, boxes={len(a.boxes)}, polygons={len(a.polygons)}, "
            f"keypoints={len(a.keypoints)}, masks={len(a.masks)}, labels={len(a.labels)})"
        )

    def clone(self) -> "AnnotatedImage":
        return AnnotatedImage(self.image.clone(), self.annotations.copy())

    def load(self, source, color_space=None) -> "AnnotatedImage":
        """Replace the pixels with a new source. The old annotations described
        a different picture, so they are cleared (only after the load succeeds)."""
        self.image.load(source, color_space=color_space)
        self.annotations = AnnotationSet()
        return self

    # --- Geometry ops kept in sync with annotations -------------------------

    def resize(self, width: int | None = None, height: int | None = None, inter=None) -> "AnnotatedImage":
        orig_h, orig_w = self.image.shape[:2]
        self.image.resize(width=width, height=height, inter=inter)
        new_h, new_w = self.image.shape[:2]
        sx, sy = new_w / orig_w, new_h / orig_h
        M = np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float64)
        self._apply_transform(M, new_w, new_h)
        return self

    def crop(self, x: int, y: int, w: int, h: int) -> "AnnotatedImage":
        img_h, img_w = self.image.shape[:2]
        # Use the rectangle as actually cropped (clamped to the image), not as
        # requested: asking for a crop that sticks out of the frame yields a
        # smaller image, and annotations must follow the real result.
        x0, y0, x1, y1 = clamp_crop_box(x, y, w, h, img_w, img_h)
        self.image.crop(x0, y0, x1 - x0, y1 - y0)
        M = np.array([[1, 0, -x0], [0, 1, -y0]], dtype=np.float64)
        self._apply_transform(M, x1 - x0, y1 - y0)
        return self

    def flip(self, horizontal: bool = True, vertical: bool = False) -> "AnnotatedImage":
        if not horizontal and not vertical:
            return self
        img_h, img_w = self.image.shape[:2]  # dimensions unchanged by flip
        self.image.flip(horizontal=horizontal, vertical=vertical)
        M = np.array([
            [-1 if horizontal else 1, 0, img_w if horizontal else 0],
            [0, -1 if vertical else 1, img_h if vertical else 0],
        ], dtype=np.float64)
        self._apply_transform(M, img_w, img_h)
        return self

    def rotate(self, angle: float, scale: float = 1.0, expand: bool = False) -> "AnnotatedImage":
        h, w = self.image.shape[:2]
        # Same helper Imazing.rotate() uses, so image and annotations can't drift apart.
        M_pixel, new_w, new_h = rotation_geometry(w, h, angle, scale, expand)
        self.image.rotate(angle, scale=scale, expand=expand)
        self._apply_transform(_to_continuous_matrix(M_pixel), new_w, new_h)
        return self

    def pad(self, top: int, bottom: int, left: int, right: int, color=None) -> "AnnotatedImage":
        top, left = non_negative_int(top, "top"), non_negative_int(left, "left")
        self.image.pad(top, bottom, left, right, color=color)
        new_h, new_w = self.image.shape[:2]
        M = np.array([[1, 0, left], [0, 1, top]], dtype=np.float64)
        self._apply_transform(M, new_w, new_h, clip=False)
        return self

    def warp_perspective(self, src_points, dst_points, size: tuple[int, int]) -> "AnnotatedImage":
        # Same helpers Imazing.warp_perspective() uses.
        M_pixel = perspective_matrix(src_points, dst_points)
        size = normalize_size(size)
        self.image.warp_perspective(src_points, dst_points, size)
        self._apply_transform(_to_continuous_matrix(M_pixel), size[0], size[1])
        return self

    def draw(self, annotations=None, **style) -> "AnnotatedImage":
        """Render this pair's annotations onto its pixels (or pass other ones).

        Draws in place, so ``clone()`` first if the clean pixels are still needed.
        See ``Imazing.draw`` for the style options.
        """
        self.image.draw(self.annotations if annotations is None else annotations, **style)
        return self

    def augment_random(self, rng=None) -> "AnnotatedImage":
        """One random augmentation. Geometric ones (flip / rotate) move the
        annotations along with the pixels. ``rng``: see ``Imazing.augment_random``."""
        return apply_random_augmentation(self, rng)

    # --- Internal: apply a transform matrix to every annotation -------------

    def _apply_transform(self, M: np.ndarray, new_w: int, new_h: int, clip: bool = True):
        """``M`` is a 2x3 affine or 3x3 perspective matrix in *continuous*
        annotation coordinates (see the note at the top of this module)."""
        is_perspective = M.shape[0] == 3
        M_pixel = _to_pixel_matrix(M)  # for the mask pixels

        new_boxes: list[BoundingBox] = []
        for box in self.annotations.boxes:
            pts = _transform_points(box.corners(), M)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            new_box = replace(box, x=float(x1), y=float(y1), width=float(x2 - x1), height=float(y2 - y1))
            if clip:
                new_box = new_box.clip(new_w, new_h)
            if new_box is not None:
                new_boxes.append(new_box)

        new_polygons: list[Polygon] = []
        for poly in self.annotations.polygons:
            pts = _transform_points(poly.as_array(), M)
            new_polygons.append(Polygon(points=[(float(px), float(py)) for px, py in pts], label=poly.label, score=poly.score))

        new_keypoints: list[Keypoints] = []
        for kp in self.annotations.keypoints:
            pts = _transform_points(kp.as_array(), M)
            new_points = []
            for (x, y), (_, _, v) in zip(pts, kp.points):
                if clip and not (0 <= x <= new_w and 0 <= y <= new_h):
                    v = 0
                new_points.append((float(x), float(y), v))
            new_keypoints.append(Keypoints(points=new_points, names=kp.names, label=kp.label))

        new_masks: list[Mask] = []
        for mask in self.annotations.masks:
            if is_perspective:
                warp = lambda d: cv2.warpPerspective(d, M_pixel, (new_w, new_h), flags=cv2.INTER_NEAREST)
            else:
                warp = lambda d: cv2.warpAffine(d, M_pixel, (new_w, new_h), flags=cv2.INTER_NEAREST)
            new_masks.append(Mask(data=_warp_mask(mask.data, warp), label=mask.label))

        self.annotations = AnnotationSet(
            boxes=new_boxes,
            polygons=new_polygons,
            keypoints=new_keypoints,
            masks=new_masks,
            labels=list(self.annotations.labels),
        )

    # --- Delegate everything else straight to the underlying image ----------

    def __getattr__(self, name):
        # copy/pickle protocol lookups (see NEVER_FORWARD) must never be
        # forwarded to the image, and reading
        # ``image`` through __dict__ stops infinite recursion on a
        # half-constructed instance.
        image = self.__dict__.get("image")
        if image is None or name in NEVER_FORWARD:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        attr = getattr(image, name)
        if callable(attr):
            def wrapper(*args, **kwargs):
                result = attr(*args, **kwargs)
                # support chaining
                # e.g. `annotated.blur().draw_rect(...)`.
                return self if result is image else result
            return wrapper
        return attr
