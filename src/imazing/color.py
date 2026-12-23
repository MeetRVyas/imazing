from __future__ import annotations

import numbers

import cv2
import numpy as np

from ._regions import regional
from ._validation import (
    LIGHTNESS_CHANNEL,
    VALID_COLOR_SPACES,
    channel_count,
    convert_to,
    join_alpha,
    require_uint8,
    requires_image,
    split_alpha,
)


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
