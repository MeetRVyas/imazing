from __future__ import annotations

import cv2
import numpy as np
import requests
import base64
import logging
import os
from typing import Union, Optional

# Import Mixins
from .geometry import GeometryMixin
from .color import ColorMixin
from .filters import FilterMixin
from .features import FeatureMixin
from .draw import DrawMixin
from .analysis import AnalysisMixin
from .exceptions import ImageLoadError
from ._validation import requires_image, infer_color_space, NEVER_FORWARD
from .exceptions import ImazingError

logger = logging.getLogger(__name__)

try:
    import pyautogui
except Exception:
    # Deliberately broad
    logger.debug("pyautogui unavailable (screen capture will be disabled)", exc_info=True)
    pyautogui = None

try:
    from PIL import Image, ImageGrab
except ImportError:
    Image = None
    ImageGrab = None

def _encode_params(ext, quality=None, png_compression=None):
    """cv2.imencode/imwrite parameters for a lossy ``quality`` or a PNG compression level."""
    if quality is not None and ext in ('.jpg', '.jpeg'):
        return [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    if quality is not None and ext == '.webp':
        return [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]
    if png_compression is not None and ext == '.png':
        return [int(cv2.IMWRITE_PNG_COMPRESSION), png_compression]
    return []


class Imazing(GeometryMixin, ColorMixin, FilterMixin, FeatureMixin, DrawMixin, AnalysisMixin):
    """
    Imazing Core: Inherits from all Mixins to provide a unified API.
    """

    def __init__(self, source: Union[str, np.ndarray, bytes, None] = None):
        self.image: Optional[np.ndarray] = None
        self.source = "don't know bruh!!"
        self.color_space: Optional[str] = None

        if source is not None:
            self.load(source)

    # --- I/O Operations ---

    def load(self, source: Union[str, os.PathLike, np.ndarray, bytes, bytearray, memoryview]):
        """Smart loader that detects source type: file path (``str`` or ``pathlib.Path``),
        URL, data URI, raw bytes (``bytes``/``bytearray``/``memoryview``) or an array.

        A failed load raises :class:`ImageLoadError` and leaves whatever image this object
        already holds untouched.
        """
        if isinstance(source, os.PathLike):
            source = os.fspath(source)
        elif isinstance(source, (bytearray, memoryview)):
            source = bytes(source)

        previous = (self.image, self.source, self.color_space)
        self.image = None
        try:
            if isinstance(source, np.ndarray):
                self.source = "np.ndarray"
                self.image = source.copy()
            elif isinstance(source, str):
                self.source = source
                if source.startswith(('http://', 'https://')):
                    self._load_from_url(source)
                elif os.path.isfile(source):
                    # Handle unicode paths by decoding from memory rather than cv2.imread
                    with open(source, "rb") as stream:
                        array = np.frombuffer(stream.read(), dtype=np.uint8)
                    self.image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
                elif source.startswith('data:image'):
                    self._load_from_base64(source)
            elif isinstance(source, bytes):
                self.source = "bytes"
                self._load_from_bytes(source)

            if self.image is None:
                raise ImageLoadError(f"Could not load image from source: {source!r}")
        except BaseException:
            self.image, self.source, self.color_space = previous
            raise

        self.color_space = infer_color_space(self.image)
        return self

    def _load_from_url(self, url, timeout=10):
        try:
            resp = requests.get(url, stream=True, timeout=timeout)
            resp.raise_for_status()
            arr = np.asarray(bytearray(resp.raw.read()), dtype=np.uint8)
            self.image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        except requests.RequestException as e:
            logger.error("Failed to fetch image from URL %s: %s", url, e)
            raise ImageLoadError(f"Could not fetch image from URL: {url}") from e

    def _load_from_bytes(self, data):
        arr = np.frombuffer(data, np.uint8)
        self.image = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)

    def _load_from_base64(self, base64_str):
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        decoded_data = base64.b64decode(base64_str)
        self._load_from_bytes(decoded_data)

    @classmethod
    def capture_screen(cls, region=None):
        """Captures full screen or region (x, y, w, h)."""
        if not pyautogui: raise ImportError("pyautogui not installed")
        img = pyautogui.screenshot(region=region)
        return cls(np.array(img)[:, :, ::-1]) # RGB to BGR

    @classmethod
    def from_clipboard(cls):
        """Reads image from clipboard."""
        if not Image: raise ImportError("Pillow not installed")
        img = ImageGrab.grabclipboard()
        if isinstance(img, Image.Image):
            return cls(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        return None

    @classmethod
    def capture_webcam(cls, camera_index=0):
        """Captures a single frame from webcam."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened(): return None
        ret, frame = cap.read()
        cap.release()
        if ret: return cls(frame)
        return None

    @requires_image
    def save(self, path, quality=95):
        """Saves image to disk (``str`` or ``pathlib.Path``), creating missing parent folders.
        Handles format params automatically."""
        path = os.fspath(path)
        ext = os.path.splitext(path)[1].lower()
        params = _encode_params(ext, quality, png_compression=9)  # PNG: max compression

        # Use imencode/write for unicode path support
        success, buffer = cv2.imencode(ext, self.image, params)
        if not success:
            raise ImazingError(f"Could not encode the image as {ext!r}.")
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "wb") as f:
            f.write(buffer)

    @requires_image
    def to_base64(self, format='.jpg', quality=None) -> str:
        """Returns Data URI base64 string.

        ``quality`` (0-100) sets the compression level for ``.jpg``/``.jpeg`` and ``.webp``;
        left as ``None`` the encoder's own default is used. Lossless formats ignore it.
        """
        _, buffer = cv2.imencode(format, self.image, _encode_params(format.lower(), quality))
        b64 = base64.b64encode(buffer).decode('utf-8')
        return f"data:image/{format[1:]};base64,{b64}"

    @requires_image
    def to_numpy(self):
        return self.image.copy()

    @property
    @requires_image
    def shape(self) -> tuple:
        """Shape of the currently loaded image."""
        return self.image.shape

    @property
    @requires_image
    def ndim(self) -> int:
        """Number of dimensions in the currently loaded image."""
        return self.image.ndim

    @property
    @requires_image
    def channels(self) -> int:
        """Number of channels in the currently loaded image."""
        return self.image.shape[2] if self.image.ndim == 3 else 1

    @property
    @requires_image
    def has_alpha(self) -> bool:
        """True if the currently loaded image has a 4th (alpha) channel."""
        return self.image.ndim == 3 and self.image.shape[2] == 4

    def __getattr__(self, name):
        """Forward unknown attributes to the underlying image.

        Only called when normal lookup fails. Reads ``image`` from ``__dict__`` rather than
        through ``self`` so that probing a half-built instance (unpickling, ``copy``) cannot
        recurse, and never forwards the copy/pickle protocol names (see ``NEVER_FORWARD``).
        """
        if name not in NEVER_FORWARD:
            image = self.__dict__.get("image")
            if image is not None:
                try:
                    return getattr(image, name)
                except AttributeError:
                    pass

        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    @property
    @requires_image
    def metadata(self) -> dict:
        """Structural metadata about the image *as it is now* (a fresh snapshot each time,
        so it follows ``resize()``, ``crop()``, ``convert_color()`` and ``load()``)."""
        return self._calculate_metadata()

    def _calculate_metadata(self) -> dict | None:
        if self.image is None:
            return None
        return {
            "width": self.image.shape[1],
            "height": self.image.shape[0],
            "channels": self.channels,
            "color_space": self.color_space,
            "dtype": str(self.image.dtype),
            "has_alpha": self.has_alpha,
        }

    def clone(self):
        """Returns an independent copy of this Imazing image."""
        cloned = self.__class__()
        cloned.image = self.image.copy() if self.image is not None else None
        cloned.source = self.source
        cloned.color_space = self.color_space
        return cloned

    @requires_image
    def show(self, window_name="Imazing Preview", wait=True):
        """Displays the image in a GUI window."""
        cv2.imshow(window_name, self.image)
        if wait:
            cv2.waitKey(0)
            cv2.destroyAllWindows()