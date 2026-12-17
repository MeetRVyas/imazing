from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from ._validation import requires_image, as_gray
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


class FeatureMixin:
    """Handles Detection, AI, and Recognition"""

    @requires_image
    def detect_contours(self, min_area=100):
        """Finds contours in the image."""
        gray = as_gray(self.image, self.color_space)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if cv2.contourArea(c) > min_area]

    @requires_image
    def match_template(self, template_img, threshold=0.8):
        """Finds a smaller image inside the current image.

        `template_img` is assumed to be in the same color space as this image.
        """
        gray = as_gray(self.image, self.color_space)
        tpl = as_gray(template_img, self.color_space)

        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        loc = np.where(res >= threshold)
        points = []
        for pt in zip(*loc[::-1]):
            points.append(pt)
        return points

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
        gray = as_gray(self.image, self.color_space)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=int(min_neighbors), **extra
        )
        return np.asarray(faces, dtype=np.int32).reshape(-1, 4)

    @requires_image
    def decode_qr_barcode(self):
        """Decodes QR codes or barcodes."""

        if qr_decode is None:
            raise ImportError(
                "QR/barcode decoding is unavailable. "
                "Install it with `pip install imazing[qr]`. "
                "On Windows, ensure the Visual C++ 2013 "
                "Redistributable (x64) is installed."
            ) from _PYZBAR_ERROR

        decoded_objects = qr_decode(self.image)
        results = []
        for obj in decoded_objects:
            results.append({
                'type': obj.type,
                'data': obj.data.decode('utf-8'),
                'rect': obj.rect
            })
        return results

    @requires_image
    def ocr_text(self, lang='eng'):
        """Extracts text using Tesseract."""
        if not pytesseract: raise ImportError("pytesseract not installed")
        # Preprocessing for better OCR
        gray = as_gray(self.image, self.color_space)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        return pytesseract.image_to_string(gray, lang=lang)