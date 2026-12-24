"""Image quality measurements: is this picture sharp, well exposed, noisy?"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ._validation import gray_uint8, requires_image

# Sharpness is measured at a fixed size so the same threshold works across resolutions.
_SHARPNESS_SIDE = 512


class QualityMixin:
    """Measurements on the image. None of these modify it."""

    @requires_image
    def sharpness(self) -> float:
        """Variance of the Laplacian, measured with the longest side capped at 512 px.

        Higher means more fine detail. It depends on the subject (a clear sky
        scores low however well focused) and noise inflates it, so choose
        thresholds by looking at examples from your own data.
        """
        gray = gray_uint8(self.image, self.color_space)
        longest = max(gray.shape)
        if longest > _SHARPNESS_SIDE:
            scale = _SHARPNESS_SIDE / longest
            size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @requires_image
    def brightness(self) -> float:
        """Mean grey level, 0 (black) to 255 (white)."""
        return float(gray_uint8(self.image, self.color_space).mean())

    @requires_image
    def contrast(self) -> float:
        """Standard deviation of the grey levels."""
        return float(gray_uint8(self.image, self.color_space).std())

    @requires_image
    def noise_level(self) -> float:
        """Estimated noise sigma in grey levels (Immerkaer's method). Fine texture
        also raises it."""
        gray = gray_uint8(self.image, self.color_space).astype(np.float32)
        height, width = gray.shape
        if height < 3 or width < 3:
            return 0.0
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
        response = cv2.filter2D(gray, -1, kernel)[1:-1, 1:-1]
        return float(math.sqrt(math.pi / 2) * np.abs(response).sum() / (6 * (width - 2) * (height - 2)))

    def is_blurry(self, threshold: float = 100.0) -> bool:
        """True when :meth:`sharpness` is below ``threshold``."""
        return self.sharpness() < threshold

    @requires_image
    def quality_report(self, blur_threshold: float = 100.0, dark_threshold: float = 50.0,
                       bright_threshold: float = 205.0, contrast_threshold: float = 25.0) -> dict:
        """All the measurements as a JSON-friendly dict, plus an ``issues`` list
        drawn from ``blurry``, ``underexposed``, ``overexposed``, ``low_contrast``."""
        gray = gray_uint8(self.image, self.color_space)
        report = {
            "sharpness": self.sharpness(),
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "noise": self.noise_level(),
            "shadows_clipped": float((gray <= 3).mean()),
            "highlights_clipped": float((gray >= 252).mean()),
        }
        issues = []
        if report["sharpness"] < blur_threshold:
            issues.append("blurry")
        if report["brightness"] < dark_threshold:
            issues.append("underexposed")
        if report["brightness"] > bright_threshold:
            issues.append("overexposed")
        if report["contrast"] < contrast_threshold:
            issues.append("low_contrast")
        report["issues"] = issues
        return report
