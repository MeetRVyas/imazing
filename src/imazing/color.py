from __future__ import annotations

import numbers
from dataclasses import dataclass

import cv2
import numpy as np

from ._regions import regional
from ._validation import (
    LIGHTNESS_CHANNEL,
    VALID_COLOR_SPACES,
    as_bgr,
    channel_count,
    convert_to,
    join_alpha,
    require_uint8,
    requires_image,
    split_alpha,
    to_uint8,
)


# OpenCV HSV ranges (hue 0-179). Red sits on both ends of the hue circle.
NAMED_COLORS = {
    "red": [((0, 100, 60), (9, 255, 255)), ((170, 100, 60), (179, 255, 255))],
    "orange": [((10, 100, 60), (22, 255, 255))],
    "yellow": [((23, 100, 60), (34, 255, 255))],
    "green": [((35, 70, 40), (85, 255, 255))],
    "cyan": [((86, 70, 40), (98, 255, 255))],
    "blue": [((99, 70, 40), (130, 255, 255))],
    "purple": [((131, 60, 40), (155, 255, 255))],
    "pink": [((156, 60, 60), (169, 255, 255))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "gray": [((0, 0, 51), (179, 40, 199))],
    "black": [((0, 0, 0), (179, 255, 50))],
}


@dataclass(frozen=True)
class DominantColor:
    """One cluster from :meth:`Imazing.dominant_colors`."""

    bgr: tuple[int, int, int]
    share: float  # fraction of the image, 0-1

    @property
    def hex(self) -> str:
        blue, green, red = self.bgr
        return f"#{red:02x}{green:02x}{blue:02x}"


def _hsv_ranges(color, tolerance):
    """``color`` (a name or a BGR triple) as a list of (lower, upper) HSV bounds."""
    if isinstance(color, str):
        name = color.lower().replace("grey", "gray")
        if name not in NAMED_COLORS:
            raise ValueError(f"Unknown color '{color}'. Options: {', '.join(NAMED_COLORS)}.")
        return NAMED_COLORS[name]
    values = tuple(color)
    if len(values) != 3 or not all(0 <= v <= 255 for v in values):
        raise ValueError(f"color must be a name or a (b, g, r) triple of 0-255 values, got {color!r}.")
    h, s, v = (int(x) for x in cv2.cvtColor(np.uint8([[values]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v < 50:  # near black: both hue and saturation are meaningless
        return [((0, 0, 0), (179, 255, v + 50))]
    if s < 40:  # near grey or white: hue is meaningless, match on brightness
        return [((0, 0, max(0, v - 50)), (179, max(60, s + 30), min(255, v + 50)))]
    low_sv = (max(s - 90, 40), max(v - 90, 40))
    lower, upper = h - tolerance, h + tolerance
    ranges = [((max(lower, 0), *low_sv), (min(upper, 179), 255, 255))]
    if lower < 0:
        ranges.append(((180 + lower, *low_sv), (179, 255, 255)))
    if upper > 179:
        ranges.append(((0, *low_sv), (upper - 180, 255, 255)))
    return ranges


def _kmeans(pixels, k, seed, iterations=25):
    """Small deterministic k-means++ (cv2.kmeans can only be seeded globally)."""
    rng = np.random.default_rng(seed)
    centres = [pixels[rng.integers(len(pixels))]]
    for _ in range(1, k):
        distance = np.min([((pixels - c) ** 2).sum(axis=1) for c in centres], axis=0)
        total = distance.sum()
        if total <= 0:
            break
        centres.append(pixels[rng.choice(len(pixels), p=distance / total)])
    centres = np.array(centres)
    for _ in range(iterations):
        labels = ((pixels[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        updated = np.array([
            pixels[labels == i].mean(axis=0) if np.any(labels == i) else centres[i]
            for i in range(len(centres))
        ])
        if np.allclose(updated, centres, atol=0.5):
            break
        centres = updated
    return centres, np.bincount(labels, minlength=len(centres))


def _scale_shift(channels, alpha, beta):
    """``alpha * x + beta`` with *saturation* (clamping) to the dtype's range.

    ``cv2.convertScaleAbs`` takes an absolute value instead of clamping, so
    a negative result (a dark pixel with a negative ``beta``) used to turn
    bright. It also always returned uint8, destroying 16-bit images.
    ``beta`` is expressed in 8-bit units and scaled for 16-bit data.
    """
    for name, value in (("alpha", alpha), ("beta", beta)):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    channels = np.ascontiguousarray(channels)
    if np.issubdtype(channels.dtype, np.floating):
        return channels * alpha + beta
    if channels.dtype == np.uint16:
        beta = beta * 257.0
    return cv2.addWeighted(channels, float(alpha), channels, 0.0, float(beta))


def _invert(channels):
    if not np.issubdtype(channels.dtype, np.integer):
        raise ValueError(f"invert() supports integer images, got {channels.dtype}.")
    return cv2.bitwise_not(np.ascontiguousarray(channels))


class ColorMixin:
    """Handles Colors, Tone, and Brightness"""

    @requires_image
    def convert_color(self, mode='GRAY'):
        """Converts color space. Options: GRAY, HSV, RGB, LAB, BGR, BGRA, YUV.

        Converts from the image's *actual current* color space.
        """
        mode = mode.upper()
        if mode not in VALID_COLOR_SPACES:
            raise ValueError(
                f"Invalid colour mode '{mode}'. "
                f"Valid modes are: {', '.join(VALID_COLOR_SPACES)}."
            )

        current = self.color_space or 'BGR'
        if mode != current:
            self.image = convert_to(self.image, current, mode)
            self.color_space = mode
        return self

    @requires_image
    @regional
    def adjust_brightness_contrast(self, alpha=1.0, beta=0):
        """alpha: contrast gain (1.0 = unchanged), beta: brightness offset.

        Results are clamped to the valid range (no wrap-around) and the dtype
        is preserved. ``beta`` is in 8-bit units (positive brightens, negative
        darkens). An alpha (transparency) channel is left untouched, and in
        HSV/LAB/YUV only the lightness channel is adjusted.
        """
        space = self.color_space
        color, alpha_channel = split_alpha(self.image, space)
        lightness = LIGHTNESS_CHANNEL.get(space)

        if lightness is not None and color.ndim == 3:
            result = color.copy()
            result[:, :, lightness] = _scale_shift(color[:, :, lightness], alpha, beta)
        else:
            result = _scale_shift(color, alpha, beta)

        self.image = join_alpha(result, alpha_channel)
        return self

    @requires_image
    @regional
    def invert(self):
        """Inverts the image (a negative). Transparency is preserved; HSV/LAB/YUV
        images are inverted via BGR so the result is a true photographic negative."""
        space = self.color_space
        color, alpha_channel = split_alpha(self.image, space)
        if space in LIGHTNESS_CHANNEL:
            bgr = convert_to(color, space, 'BGR')
            result = convert_to(_invert(bgr), 'BGR', space)
        else:
            result = _invert(color)
        self.image = join_alpha(result, alpha_channel)
        return self

    @requires_image
    @regional
    def histogram_equalization(self):
        """Improves contrast. Works on any color space (not just BGR) by
        equalizing luminance via a BGR/YUV round-trip, and leaves an
        existing alpha channel untouched rather than equalizing it too.

        Requires an 8-bit image.
        """
        require_uint8(self.image, "histogram_equalization()")

        if channel_count(self.image) == 1:
            gray = self.image if self.image.ndim == 2 else self.image[:, :, 0]
            self.image = cv2.equalizeHist(gray)
            return self

        current = self.color_space or 'BGR'
        image, alpha = split_alpha(self.image, current)
        color_space = 'BGR' if alpha is not None else current  # BGRA's first 3 channels are plain BGR

        # Convert to YUV, equalize the Y channel, convert back.
        yuv = convert_to(image, color_space, 'YUV')
        if yuv is image:
            yuv = yuv.copy()  # never mutate the caller's buffer in place
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        result = convert_to(yuv, 'YUV', color_space)

        self.image = join_alpha(result, alpha)
        return self

    @requires_image
    def color_mask(self, color=None, tolerance=10, lower=None, upper=None) -> np.ndarray:
        """A 0/255 mask of the pixels matching a colour. Does not modify the image.

        Give ``color`` as a name (``"red"``, ``"blue"``, ...) or a ``(b, g, r)``
        triple, with ``tolerance`` as the allowed hue difference (0-179 scale).
        Or give OpenCV HSV bounds as ``lower=`` and ``upper=``; a lower hue above
        the upper one wraps around through red. Fully transparent pixels never match.
        """
        if color is not None:
            if lower is not None or upper is not None:
                raise ValueError("Give either color or lower/upper, not both.")
            ranges = _hsv_ranges(color, int(tolerance))
        elif lower is not None and upper is not None:
            lower, upper = tuple(int(v) for v in lower), tuple(int(v) for v in upper)
            if lower[0] > upper[0]:
                ranges = [(lower, (179, upper[1], upper[2])), ((0, lower[1], lower[2]), upper)]
            else:
                ranges = [(lower, upper)]
        else:
            raise ValueError("Give a color, or both lower= and upper=.")

        pixels = to_uint8(self.image)
        space = self.color_space
        hsv = cv2.cvtColor(np.ascontiguousarray(as_bgr(pixels, space)), cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        if space == "BGRA":
            mask[pixels[:, :, 3] == 0] = 0
        return mask

    @requires_image
    def dominant_colors(self, k=5, seed=0) -> list[DominantColor]:
        """The ``k`` most representative colours, largest share first.

        Computed on a shrunken copy; the same ``seed`` gives the same answer.
        Fewer than ``k`` come back when the image has fewer distinct colours.
        """
        if not isinstance(k, numbers.Integral) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        pixels = to_uint8(self.image)
        space = self.color_space
        bgr = np.ascontiguousarray(as_bgr(pixels, space))
        height, width = bgr.shape[:2]
        scale = min(1.0, 128 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        flat = cv2.resize(bgr, size, interpolation=cv2.INTER_NEAREST).reshape(-1, 3)
        if space == "BGRA":
            opaque = cv2.resize(pixels[:, :, 3], size, interpolation=cv2.INTER_NEAREST).ravel() > 0
            flat = flat[opaque]
        if len(flat) == 0:
            return []
        k = min(int(k), len(np.unique(flat, axis=0)))
        centres, counts = _kmeans(flat.astype(np.float32), k, seed)
        order = np.argsort(-counts)
        return [
            DominantColor(tuple(int(round(float(v))) for v in centres[i]), float(counts[i] / counts.sum()))
            for i in order if counts[i]
        ]
