from __future__ import annotations

import random

import cv2
import numpy as np

from ._validation import (
    channel_count,
    non_negative_int,
    normalize_color,
    positive_int,
    requires_image,
)


# --- Helpers shared with AnnotatedImage (kept here so image and annotation
# --- geometry can never drift apart) --------------------------------------

def rotation_geometry(width, height, angle, scale=1.0, expand=False):
    """Return ``(M, new_width, new_height)`` for rotating about the image centre.

    ``M`` is the 2x3 matrix in OpenCV's pixel-index convention (what
    ``cv2.warpAffine`` consumes). The rotation centre is the true geometric
    centre ``((w - 1) / 2, (h - 1) / 2)``, so a 90 degree turn of a square
    image is an exact pixel permutation for odd *and* even sizes.
    """
    centre = ((width - 1) / 2.0, (height - 1) / 2.0)
    M = cv2.getRotationMatrix2D(centre, angle, scale)
    if not expand:
        return M, width, height
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = max(1, int(np.ceil(height * sin + width * cos - 1e-9)))
    new_h = max(1, int(np.ceil(height * cos + width * sin - 1e-9)))
    M[0, 2] += (new_w - width) / 2.0
    M[1, 2] += (new_h - height) / 2.0
    return M, new_w, new_h


def perspective_matrix(src_points, dst_points):
    """Validated ``cv2.getPerspectiveTransform`` that accepts lists, tuples or
    any numeric array of 4 (x, y) points."""
    src = np.asarray(src_points, dtype=np.float32)
    dst = np.asarray(dst_points, dtype=np.float32)
    if src.size != 8 or dst.size != 8:
        raise ValueError(
            "src_points and dst_points must each contain exactly 4 (x, y) points."
        )
    return cv2.getPerspectiveTransform(src.reshape(4, 2), dst.reshape(4, 2))


def normalize_size(size, name="size"):
    """Validate a ``(width, height)`` pair and return it as ints >= 1."""
    try:
        width, height = size
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (width, height) pair, got {size!r}.") from None
    return positive_int(width, f"{name} width"), positive_int(height, f"{name} height")


def _round_int(value, name):
    """Round a coordinate to int; negative values are allowed (they get clamped)."""
    try:
        return int(np.floor(float(value) + 0.5))
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.") from None


def clamp_crop_box(x, y, w, h, img_w, img_h):
    """Intersect the requested crop rectangle with the image.

    Returns ``(x0, y0, x1, y1)`` as slice bounds. Rectangles that stick out
    of the image are clamped (like NumPy slicing does on the high side);
    a rectangle that doesn't overlap the image at all is an error rather than
    a silent empty image.
    """
    x, y = _round_int(x, "x"), _round_int(y, "y")
    w, h = positive_int(w, "w"), positive_int(h, "h")
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img_w), min(y + h, img_h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Crop region (x={x}, y={y}, w={w}, h={h}) lies outside the "
            f"{img_w}x{img_h} image."
        )
    return x0, y0, x1, y1


def apply_random_augmentation(target, rng=None):
    """Apply ONE randomly chosen augmentation to ``target`` and return it.

    ``target`` is anything with ``flip`` / ``rotate`` /
    ``adjust_brightness_contrast`` / ``add_noise`` methods -- an ``Imazing`` or
    an ``AnnotatedImage`` (whose geometric methods keep annotations in sync).

    ``rng`` may be ``None`` (use the global :mod:`random` state, so
    ``random.seed(n)`` makes runs reproducible), an ``int`` seed, or a
    ``random.Random`` instance.
    """
    if rng is None:
        rnd = random
    elif isinstance(rng, int) and not isinstance(rng, bool):
        rnd = random.Random(rng)
    elif isinstance(rng, np.random.Generator):
        rnd = random.Random(int(rng.integers(2**63)))
    else:
        rnd = rng

    choice = rnd.choice(("flip", "rotate", "brightness", "noise"))
    if choice == "flip":
        horizontal, vertical = rnd.choice([(True, False), (False, True), (True, True)])
        target.flip(horizontal=horizontal, vertical=vertical)
    elif choice == "rotate":
        target.rotate(angle=rnd.uniform(-15, 15))
    elif choice == "brightness":
        target.adjust_brightness_contrast(alpha=1.0, beta=rnd.uniform(-30, 30))
    elif rng is None:
        target.add_noise()
    else:
        target.add_noise(seed=rnd.randrange(2**32))
    return target


class GeometryMixin:
    """Handles Shape, Size, and Orientation"""

    @requires_image
    def resize(self, width=None, height=None, inter=None):
        """Resizes while optionally preserving aspect ratio.

        Give ``width`` or ``height`` alone to keep the aspect ratio (the other
        side is rounded to the nearest pixel, never below 1), or both to force
        an exact size. Sizes may be ints or whole-valued floats.

        `inter` defaults to an automatic choice based on the resize
        direction: INTER_AREA (best for shrinking, per OpenCV's own
        guidance) when the result is smaller than the original, INTER_LINEAR
        (better quality than area-averaging for enlarging) when it's
        larger. Pass an explicit `inter=` to override the automatic choice.
        """
        h, w = self.image.shape[:2]
        width = positive_int(width, "width")
        height = positive_int(height, "height")
        if width is None and height is None:
            return self

        if width is None:
            r = height / float(h)
            dim = (max(1, int(np.floor(w * r + 0.5))), height)
        elif height is None:
            r = width / float(w)
            dim = (width, max(1, int(np.floor(h * r + 0.5))))
        else:
            dim = (width, height)

        if inter is None:
            is_upscale = (dim[0] * dim[1]) > (w * h)
            inter = cv2.INTER_LINEAR if is_upscale else cv2.INTER_AREA

        self.image = cv2.resize(self.image, dim, interpolation=inter)
        return self

    @requires_image
    def crop(self, x, y, w, h):
        """Crops a region.

        The rectangle is clamped to the image bounds (negative ``x``/``y`` no
        longer wrap around like raw NumPy indexing would); a rectangle that
        doesn't overlap the image at all raises ``ValueError``.

        Returns an independent copy rather than a view into the original
        array, so the source image's full buffer isn't kept alive in memory
        just because a small crop of it is still referenced.
        """
        img_h, img_w = self.image.shape[:2]
        x0, y0, x1, y1 = clamp_crop_box(x, y, w, h, img_w, img_h)
        self.image = self.image[y0:y1, x0:x1].copy()
        return self

    @requires_image
    def rotate(self, angle, scale=1.0, expand=False):
        """Rotates image around its centre (counter-clockwise for positive angles).

        By default the canvas keeps its size, so corners of a rotated image
        are cropped and the exposed corners are filled with 0 (transparent for
        BGRA). Pass ``expand=True`` to enlarge the canvas so nothing is cut off.
        """
        h, w = self.image.shape[:2]
        M, new_w, new_h = rotation_geometry(w, h, angle, scale, expand)
        self.image = cv2.warpAffine(self.image, M, (new_w, new_h))
        return self

    @requires_image
    def flip(self, horizontal=True, vertical=False):
        """Mirrors the image. ``flip(False, False)`` is a no-op."""
        if not horizontal and not vertical:
            return self
        flip_code = -1 if horizontal and vertical else (1 if horizontal else 0)
        self.image = cv2.flip(self.image, flip_code)
        return self

    @requires_image
    def pad(self, top, bottom, left, right, color=None):
        """Adds border/padding.

        ``color`` is BGR (a single number means a grey level). By default the
        padding is black, and *transparent* black on BGRA images; an explicit
        3-value color on a BGRA image is opaque.
        """
        top, bottom, left, right = (
            non_negative_int(top, "top"), non_negative_int(bottom, "bottom"),
            non_negative_int(left, "left"), non_negative_int(right, "right"),
        )
        if color is None:
            value = (0,) * channel_count(self.image)
        else:
            value = normalize_color(self.image, color)
        self.image = cv2.copyMakeBorder(
            self.image,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=value
        )
        return self

    @requires_image
    def warp_perspective(self, src_points, dst_points, size):
        """Applies 4-point transform.

        ``src_points`` / ``dst_points`` are four ``(x, y)`` pairs (lists,
        tuples or arrays of any numeric dtype); ``size`` is the output
        ``(width, height)``.
        """
        M = perspective_matrix(src_points, dst_points)
        self.image = cv2.warpPerspective(self.image, M, normalize_size(size))
        return self

    @requires_image
    def augment_random(self, rng=None):
        """Applies one random augmentation (flip, small rotation, brightness shift
        or noise) for ML datasets.

        ``rng``: ``None`` (global :mod:`random` state), an ``int`` seed, or a
        ``random.Random`` instance, for reproducible augmentation.
        """
        return apply_random_augmentation(self, rng)
