from __future__ import annotations

import numbers

import cv2
import numpy as np

from ._regions import regional
from ._validation import (
    LIGHTNESS_CHANNEL,
    as_bgr,
    channel_count,
    convert_to,
    gray_uint8,
    join_alpha,
    positive_int,
    require_uint8,
    requires_image,
    split_alpha,
)


def _apply_bilateral(img, ksize):
    # cv2.bilateralFilter only supports 1- or 3-channel 8-bit images; a
    # 4-channel (BGRA) image would otherwise raise a cv2 error. Filter just
    # the color channels and reattach the original alpha unchanged.
    # ``ksize`` is the pixel-neighbourhood diameter (previously ignored).
    if img.ndim == 3 and img.shape[2] == 4:
        bgr, alpha = img[:, :, :3], img[:, :, 3]
        return np.dstack([cv2.bilateralFilter(np.ascontiguousarray(bgr), ksize, 75, 75), alpha])
    return cv2.bilateralFilter(img, ksize, 75, 75)


_VALID_BLUR_MODES = {
    "gaussian" : lambda img, ksize : cv2.GaussianBlur(img, (ksize, ksize), 0),
    "median" : lambda img, ksize : cv2.medianBlur(img, ksize),
    "box" : lambda img, ksize : cv2.blur(img, (ksize, ksize)),
    "bilateral" : _apply_bilateral,
}

_MORPHS = {
    'erode': cv2.MORPH_ERODE,
    'dilate': cv2.MORPH_DILATE,
    'open': cv2.MORPH_OPEN,
    'close': cv2.MORPH_CLOSE
}


def _apply_sobel(gray):
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    magnitude = cv2.magnitude(sobelx, sobely)
    # convertScaleAbs *saturates* at 255. A plain np.uint8() cast wraps values
    # above 255 around to arbitrary dark values, erasing the strongest edges.
    return cv2.convertScaleAbs(magnitude)


# Edge detectors receive an 8-bit single-channel image. ``t1``/``t2`` are the
# Canny hysteresis thresholds and are ignored by Sobel.
_EDGE_DETECTION_METHODS = {
    "canny" : lambda gray, t1, t2 : cv2.Canny(gray, t1, t2),
    "sobel" : lambda gray, t1, t2 : _apply_sobel(gray)
}

_THRESHOLD_TYPES = {
    "otsu" : lambda img, val : cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    "adaptive" : lambda img, val : cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  cv2.THRESH_BINARY, 11, 2),
    "default" : lambda img, val : cv2.threshold(img, val, 255, cv2.THRESH_BINARY)[1]
}

# Default strengths. Gaussian `amount` is the noise *variance* on a 0-1 intensity
# scale (0.01 is sigma = 0.1, about 25 grey levels); salt_pepper `amount` is the
# total fraction of pixels replaced, split evenly between salt and pepper.
_DEFAULT_NOISE_AMOUNT = {"gaussian": 0.01, "salt_pepper": 0.04}


def _apply_gaussian_noise(img, rs, amount):
    maxval = np.iinfo(img.dtype).max
    # img.shape works whether the image is (h, w) grayscale
    # or (h, w, c) color -- no need to unpack channel count.
    gauss = rs.normal(0, amount ** 0.5, img.shape)
    noisy = img.astype(np.float64) + gauss * maxval
    return np.clip(noisy, 0, maxval).astype(img.dtype)


def _apply_salt_pepper_noise(img, rs, amount):
    # Vectorized: a Python-level double loop here would be a real
    # bottleneck if this is ever called per-frame via VideoStream.
    prob = amount / 2
    out = img.copy()  # never write into the caller's array
    rnd = rs.random(img.shape[:2])
    out[rnd < prob] = 0
    out[rnd > 1 - prob] = np.iinfo(img.dtype).max
    return out


_NOISE_TYPES = {
    "gaussian" : _apply_gaussian_noise,
    "salt_pepper" : _apply_salt_pepper_noise,
}

_SHARPEN_KERNEL = np.array([[0, -1, 0],
                            [-1, 5, -1],
                            [0, -1, 0]], dtype=np.float32)


def _odd_kernel_size(ksize):
    if isinstance(ksize, bool) or not isinstance(ksize, numbers.Real):
        raise TypeError(f"ksize must be a number, got {type(ksize).__name__}.")
    ksize = int(ksize)
    if ksize < 1:
        raise ValueError(f"ksize must be >= 1, got {ksize}.")
    return ksize + 1 if ksize % 2 == 0 else ksize  # Kernel must be odd


class FilterMixin:
    """Handles Blurs, Edges, Noise, and Segmentation"""

    @requires_image
    @regional
    def blur(self, method='gaussian', ksize=5):
        """Methods: gaussian, median, box, bilateral.

        ``ksize`` is rounded up to the next odd number. For ``bilateral`` it
        is the neighbourhood diameter in pixels.
        """
        if method not in _VALID_BLUR_MODES :
            raise ValueError(
                f"Blur method '{method}' is not supported. "
                f"Valid methods are: {', '.join(_VALID_BLUR_MODES.keys())}."
            )
        ksize = _odd_kernel_size(ksize)
        self.image = _VALID_BLUR_MODES.get(method)(self.image, ksize)
        return self

    @requires_image
    @regional
    def sharpen(self):
        """Sharpens with a 3x3 kernel. Transparency (alpha) is left untouched."""
        color, alpha = split_alpha(self.image, self.color_space)
        sharpened = cv2.filter2D(np.ascontiguousarray(color), -1, _SHARPEN_KERNEL)
        self.image = join_alpha(sharpened, alpha)
        return self

    @requires_image
    def detect_edges(self, method='canny', t1=100, t2=200):
        """Edge map as a 2-D uint8 image. ``t1``/``t2`` are Canny thresholds
        (ignored by Sobel). Works from the grayscale version of the image, so
        it is correct for BGRA / RGB / HSV inputs too."""
        if method not in _EDGE_DETECTION_METHODS :
            raise ValueError(
                f"Edge detection method '{method}' is not supported. "
                f"Valid methods are: {', '.join(_EDGE_DETECTION_METHODS.keys())}."
            )
        gray = gray_uint8(self.image, self.color_space)
        self.image = _EDGE_DETECTION_METHODS.get(method)(gray, t1, t2)
        return self

    @requires_image
    @regional
    def morphological(self, op='erode', ksize=3, iterations=1):
        if op not in _MORPHS :
            raise ValueError(
                f"Morphological operation '{op}' is not supported. "
                f"Valid operations are: {', '.join(_MORPHS.keys())}."
            )
        ksize = positive_int(ksize, "ksize")
        iterations = positive_int(iterations, "iterations")
        kernel = np.ones((ksize, ksize), np.uint8)
        self.image = cv2.morphologyEx(self.image, _MORPHS.get(op), kernel, iterations=iterations)
        return self

    @requires_image
    @regional
    def denoise(self, strength=10):
        """Removes noise while keeping details. Requires an 8-bit image."""
        require_uint8(self.image, "denoise()")
        if channel_count(self.image) == 1:
            gray = self.image if self.image.ndim == 2 else self.image[:, :, 0]
            self.image = cv2.fastNlMeansDenoising(gray, None, strength, 7, 21)
            return self

        # fastNlMeansDenoisingColored requires exactly 3 channels; denoise the
        # color channels and keep alpha (if any) unchanged.
        color, alpha = split_alpha(self.image, self.color_space)
        denoised = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(color), None, strength, 10, 7, 21)
        self.image = join_alpha(denoised, alpha)
        return self

    @requires_image
    def segment_threshold(self, type='otsu', val=127):
        """Binary segmentation; returns a 2-D uint8 mask (0 / 255).

        ``type``: otsu, adaptive (ignores ``val``), or default (global threshold ``val``).
        """
        if type not in _THRESHOLD_TYPES :
            raise ValueError(
                f"Threshold type '{type}' is not supported. "
                f"Valid types are: {', '.join(_THRESHOLD_TYPES.keys())}."
            )
        gray = gray_uint8(self.image, self.color_space)
        self.image = _THRESHOLD_TYPES.get(type)(gray, val=val)
        return self

    @requires_image
    def remove_background_grabcut(self, rect, iterations=5, transparent=False):
        """Removes the background around the object inside ``rect``.

        ``rect`` = (x, y, w, h) of the foreground object (clamped to the
        image). Works on gray, BGR, BGRA, RGB, HSV, ... 8-bit images.

        By default the background is painted black and the image keeps its
        format. With ``transparent=True`` the result is a BGRA image whose alpha
        channel is the foreground mask instead.
        """
        require_uint8(self.image, "remove_background_grabcut()")
        iterations = positive_int(iterations, "iterations")
        space = self.color_space or 'BGR'

        bgr = np.ascontiguousarray(as_bgr(self.image, space))
        img_h, img_w = bgr.shape[:2]
        try:
            x, y, w, h = (int(round(float(v))) for v in rect)
        except (TypeError, ValueError):
            raise ValueError(f"rect must be four numbers (x, y, w, h), got {rect!r}.") from None
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, img_w), min(y + h, img_h)
        if x1 - x0 < 1 or y1 - y0 < 1:
            raise ValueError(f"rect {tuple(rect)!r} does not overlap the {img_w}x{img_h} image.")

        mask = np.zeros((img_h, img_w), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, mask, (x0, y0, x1 - x0, y1 - y0), bgdModel, fgdModel,
                    iterations, cv2.GC_INIT_WITH_RECT)
        foreground = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

        if transparent:
            self.image = np.dstack([bgr, foreground * 255])
            self.color_space = 'BGRA'
            return self

        color, alpha = split_alpha(self.image, space)
        if space in LIGHTNESS_CHANNEL:
            # zero in HSV/LAB/YUV is not "black"; mask in BGR and convert back
            result = convert_to(bgr * foreground[:, :, np.newaxis], 'BGR', space)
        elif color.ndim == 3:
            result = color * foreground[:, :, np.newaxis]
        else:
            result = color * foreground
        self.image = join_alpha(result, alpha)
        return self

    @requires_image
    @regional
    def add_noise(self, noise_type="gaussian", amount=None, seed=None, rng=None):
        """Adds noise to this image. Works on grayscale, color and BGRA images
        (8 or 16 bit); transparency is left untouched.

        ``amount`` sets the strength; ``None`` uses the default for the type:
        gaussian -> variance on a 0-1 scale (0.01), salt_pepper -> fraction of
        pixels replaced (0.04). ``seed`` makes the noise reproducible, or pass
        a ``numpy.random.Generator`` as ``rng`` (default: NumPy's global RNG,
        so ``np.random.seed`` works).
        """
        if noise_type not in _NOISE_TYPES :
            raise ValueError(
                f"Noise type '{noise_type}' is not supported. "
                f"Valid types are: {', '.join(_NOISE_TYPES.keys())}."
            )
        if amount is None:
            amount = _DEFAULT_NOISE_AMOUNT[noise_type]
        else:
            try:
                amount = float(amount)
            except (TypeError, ValueError):
                raise ValueError(f"amount must be a number, got {amount!r}.") from None
            upper = 1.0 if noise_type == "salt_pepper" else float("inf")
            if not 0 <= amount <= upper:
                raise ValueError(
                    f"amount for '{noise_type}' noise must be between 0 and {upper:g}, got {amount}."
                )
        if self.image.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"add_noise() requires a uint8 or uint16 image, got {self.image.dtype}.")
        if rng is not None:
            rs = rng
        else:
            rs = np.random if seed is None else np.random.RandomState(seed)
        color, alpha = split_alpha(self.image, self.color_space)
        self.image = join_alpha(_NOISE_TYPES.get(noise_type)(color, rs, amount), alpha)
        return self

    @requires_image
    @regional
    def pixelate(self, blocks=12):
        """Mosaic effect: the image (or region) is reduced to ``blocks`` blocks across its
        width, with the block rows following its aspect ratio.

        Because ``blocks`` is relative to the area being pixelated, the same value gives
        comparable results on a small face and a large one when used with ``region=``."""
        if blocks < 1:
            raise ValueError(f"blocks must be at least 1, got {blocks}.")
        h, w = self.image.shape[:2]
        bw = min(int(blocks), w)
        bh = max(1, min(h, round(bw * h / w)))
        small = cv2.resize(self.image, (bw, bh), interpolation=cv2.INTER_AREA)
        self.image = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return self
