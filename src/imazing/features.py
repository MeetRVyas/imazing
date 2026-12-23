from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from ._validation import (
    expected_channels,
    gray_uint8,
    positive_int,
    requires_image,
)
from .exceptions import ImazingError

# Optional imports handled nicely inside functions or here with checks
try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from pyzbar.pyzbar import decode as qr_decode
except (ImportError, OSError) as exc:
    qr_decode = None
    _PYZBAR_ERROR = exc
else:
    _PYZBAR_ERROR = None

# Haar cascades are expensive to build and aren't safe to share across threads,
# so each thread keeps its own cache of loaded classifiers, keyed by file path.
_cascade_cache = threading.local()
_DEFAULT_FACE_CASCADE = "haarcascade_frontalface_default.xml"


def _load_cascade(cascade_path=None):
    """Return a loaded (and cached) CascadeClassifier, with clear errors for bad paths."""
    if cascade_path is None:
        path = os.path.join(cv2.data.haarcascades, _DEFAULT_FACE_CASCADE)
        hint = " The OpenCV data directory looks incomplete; pass cascade_path= explicitly."
    else:
        path = os.fspath(cascade_path)
        hint = ""
    path = os.path.abspath(path)

    cache = _cascade_cache.__dict__.setdefault("items", {})
    cascade = cache.get(path)
    if cascade is None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Haar cascade file not found: {path}.{hint}")
        try:
            cascade = cv2.CascadeClassifier(path)
            failed = cascade.empty()
        except (cv2.error, SystemError):
            # Depending on the OpenCV build, a corrupt file either raises or yields an empty classifier.
            failed = True
        if failed:
            raise ImazingError(f"Could not load a Haar cascade from {path} (is it a valid cascade XML file?).")
        cache[path] = cascade
    return cascade


def _size_pair(value, name):
    """Accept an int (square) or a (w, h) pair; return a positive (w, h) tuple or None."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        value = (value, value)
    try:
        w, h = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an int or a (width, height) pair, got {value!r}.") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    return (w, h)


def _decode_payload(raw: bytes) -> str:
    """Barcode payloads are arbitrary bytes. UTF-8 if it is, else latin-1 (lossless)."""
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('latin-1')


class FeatureMixin:
    """Handles Detection, AI, and Recognition"""

    @requires_image
    def detect_contours(self, min_area=100, threshold=127):
        """Finds contours in the image (external contours of bright regions
        after thresholding at ``threshold``)."""
        gray = gray_uint8(self.image, self.color_space)
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if cv2.contourArea(c) > min_area]

    def _template_to_gray(self, template_img):
        """Accept an Imazing, an ndarray, or a file path, and return it as
        8-bit grayscale. Arrays are interpreted by shape (3 channels use this
        image's own 3-channel color space)."""
        from .core import Imazing  # local import: core imports this module

        if isinstance(template_img, (str, os.PathLike)):
            template_img = Imazing(template_img)
        if isinstance(template_img, Imazing):
            return gray_uint8(template_img.image, template_img.color_space)

        arr = np.asarray(template_img)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 2:
            space = 'GRAY'
        elif arr.ndim == 3 and arr.shape[2] == 3:
            own = self.color_space
            space = own if own and expected_channels(own) == 3 else 'BGR'
        elif arr.ndim == 3 and arr.shape[2] == 4:
            space = 'BGRA'
        else:
            raise ValueError(f"Unsupported template shape {arr.shape}.")
        return gray_uint8(arr, space)

    @requires_image
    def match_template(self, template_img, threshold=0.8, min_distance=None):
        """Finds a smaller image inside the current image.

        ``template_img`` may be an ``Imazing``, a NumPy array or a file path.
        Arrays with 3 channels are assumed to share this image's color space.

        Returns a list of ``(x, y)`` top-left corners (plain ints), one per
        distinct match. Neighbouring hits around the same match are merged,
        keeping the strongest: ``min_distance`` is the per-axis radius in
        pixels used for that (default: half the template's smaller side; ``0``
        disables merging and returns every pixel above ``threshold``).
        """
        gray = gray_uint8(self.image, self.color_space)
        tpl = self._template_to_gray(template_img)
        tpl_h, tpl_w = tpl.shape[:2]
        if tpl_h > gray.shape[0] or tpl_w > gray.shape[1]:
            raise ValueError(
                f"Template ({tpl_w}x{tpl_h}) is larger than the image "
                f"({gray.shape[1]}x{gray.shape[0]})."
            )

        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)  # flat regions give NaN/inf

        if min_distance is None:
            radius = max(1, min(tpl_w, tpl_h) // 2)
        elif min_distance == 0:
            radius = 0
        else:
            radius = positive_int(min_distance, "min_distance")

        candidates = res >= threshold
        if radius > 0:
            size = 2 * radius + 1
            candidates &= res >= cv2.dilate(res, np.ones((size, size), np.uint8))  # local maxima

        ys, xs = np.nonzero(candidates)
        return [(int(x), int(y)) for y, x in zip(ys, xs)]

    @requires_image
    def detect_faces(self, cascade_path=None, scale_factor=1.1, min_neighbors=4, min_size=None, max_size=None):
        """Detect faces with a Haar cascade (OpenCV's frontal-face model by default).

        scale_factor: step of the image pyramid, must be > 1. Smaller is more thorough but slower.
        min_neighbors: how many overlapping detections a face needs to be accepted. Raise it
            (5-8) to cut false positives, lower it to catch more faces.
        min_size / max_size: ignore faces smaller / larger than this, as an int (square)
            or a (width, height) pair in pixels.

        The defaults are the values this method has always used. Returns an int32 array of
        shape (N, 4) holding (x, y, w, h) per face, and shape (0, 4) when nothing is found, so
        ``len()`` and iteration always work. Pass it straight to a filter's ``region=``, e.g.
        ``im.pixelate(region=im.detect_faces())``.

        The cascade is loaded once per thread and reused, so repeated calls (for example once per
        video frame) don't rebuild the classifier each time.
        """
        if not scale_factor > 1.0:
            raise ValueError(f"scale_factor must be greater than 1, got {scale_factor}.")
        if min_neighbors < 0:
            raise ValueError(f"min_neighbors must be non-negative, got {min_neighbors}.")

        extra = {}
        if min_size is not None:
            extra["minSize"] = _size_pair(min_size, "min_size")
        if max_size is not None:
            extra["maxSize"] = _size_pair(max_size, "max_size")

        face_cascade = _load_cascade(cascade_path)
        gray = gray_uint8(self.image, self.color_space)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=int(min_neighbors), **extra
        )
        return np.asarray(faces, dtype=np.int32).reshape(-1, 4)

    @requires_image
    def decode_qr_barcode(self):
        """Decodes QR codes or barcodes.

        Returns a list of ``{'type', 'data', 'rect'}`` dicts. Non-UTF-8
        payloads are decoded as latin-1 instead of raising.
        """

        if qr_decode is None:
            raise ImportError(
                "QR/barcode decoding is not installed or unusable (pyzbar missing, or "
                "its zbar library could not be loaded). "
                "Install it with `pip install imazing[qr]`. "
                "On Windows, ensure the Visual C++ 2013 "
                "Redistributable (x64) is installed."
            ) from _PYZBAR_ERROR

        # pyzbar reads only the FIRST channel of a multi-channel array (i.e. blue
        # for BGR), which fails on coloured codes; hand it a proper luminance image.
        gray = np.ascontiguousarray(gray_uint8(self.image, self.color_space))
        decoded_objects = qr_decode(gray)
        results = []
        for obj in decoded_objects:
            results.append({
                'type': obj.type,
                'data': _decode_payload(obj.data),
                'rect': obj.rect
            })
        return results

    @requires_image
    def ocr_text(self, lang='eng', preprocess=True):
        """Extracts text using Tesseract.

        With ``preprocess=True`` (default) the image is grayscaled and Otsu
        binarised first; pass ``False`` to give Tesseract the grayscale image
        as-is (better for photos with uneven lighting or coloured text).
        """
        if not pytesseract:
            raise ImportError(
                "pytesseract not installed. Install it with `pip install imazing[ocr]`; "
                "the Tesseract OCR engine itself must also be installed."
            )
        gray = gray_uint8(self.image, self.color_space)
        if preprocess:
            gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return pytesseract.image_to_string(gray, lang=lang)
