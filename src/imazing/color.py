from __future__ import annotations

import cv2
import numpy as np

from ._regions import regional
from ._validation import requires_image, convert_to, VALID_COLOR_SPACES


class ColorMixin:
    """Handles Colors, Tone, and Brightness"""

    @requires_image
    def convert_color(self, mode='GRAY'):
        """Converts color space. Options: GRAY, HSV, RGB, LAB, BGR, BGRA.

        Converts from the image's *actual current* color space.
        """
        mode = mode.upper()
        if mode not in VALID_COLOR_SPACES:
            raise ValueError(
                f"Invalid colour mode '{mode}'. "
                f"Valid modes are: {','.join(VALID_COLOR_SPACES)}."
            )

        current = self.color_space or 'BGR'
        if mode != current:
            self.image = convert_to(self.image, current, mode)
            self.color_space = mode
        return self

    @requires_image
    @regional
    def adjust_brightness_contrast(self, alpha=1.0, beta=0):
        """``out = alpha * pixel + beta``, clipped to the valid range.

        alpha: contrast gain (1.0 = unchanged, below 1.0 lowers contrast), beta: brightness
        offset (negative darkens). The alpha channel of a BGRA image is left untouched.
        """
        def scale(img):
            img = np.ascontiguousarray(img)
            return cv2.addWeighted(img, alpha, img, 0, beta)  # saturates; no abs()

        if self.image.ndim == 3 and self.image.shape[2] == 4:
            self.image = np.dstack([scale(self.image[:, :, :3]), self.image[:, :, 3]])
        else:
            self.image = scale(self.image)
        return self

    @requires_image
    @regional
    def invert(self):
        self.image = cv2.bitwise_not(self.image)
        return self

    @requires_image
    @regional
    def histogram_equalization(self):
        """Improves contrast. Works on any color space (not just BGR) by
        equalizing luminance via a BGR/YUV round-trip, and leaves an
        existing alpha channel untouched rather than equalizing it too."""
        if self.image.ndim == 2:
            self.image = cv2.equalizeHist(self.image)
            return self

        current = self.color_space or 'BGR'
        image = self.image
        alpha = None
        color_space = current
        if current == 'BGRA':
            image, alpha = image[:, :, :3], image[:, :, 3]
            color_space = 'BGR'  # BGRA's first 3 channels are plain BGR

        # Convert to BGR, equalize the Y channel via YUV, convert back.
        yuv = convert_to(image, color_space, 'YUV')
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        result = convert_to(yuv, 'YUV', color_space)

        if alpha is not None:
            result = np.dstack([result, alpha])

        self.image = result
        return self