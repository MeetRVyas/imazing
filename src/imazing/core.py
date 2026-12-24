from __future__ import annotations

import base64
import io
import logging
import os
from typing import Optional, Union

import cv2
import numpy as np
import requests

# Import Mixins
from .geometry import GeometryMixin
from .color import ColorMixin
from .filters import FilterMixin
from .features import FeatureMixin
from .draw import DrawMixin
from .analysis import AnalysisMixin
from .quality import QualityMixin
from .exceptions import ImageLoadError, ImageSaveError
from ._validation import (
    NEVER_FORWARD,
    VALID_COLOR_SPACES,
    channel_count,
    convert_to,
    expected_channels,
    infer_color_space,
    reconcile_color_space,
    requires_image,
    to_uint8,
)

logger = logging.getLogger(__name__)

_PYAUTOGUI_ERROR: Optional[BaseException] = None
try:
    import pyautogui
except Exception as _exc:
    # Deliberately broad: on a headless machine pyautogui raises KeyError /
    # Xlib errors at import time, not just ImportError.
    logger.debug("pyautogui unavailable (screen capture will be disabled)", exc_info=True)
    _PYAUTOGUI_ERROR = _exc
    pyautogui = None

try:
    from PIL import Image, ImageGrab
except ImportError:
    Image = None
    ImageGrab = None

SourceType = Union[str, "os.PathLike[str]", np.ndarray, bytes, bytearray, memoryview, "Imazing", None]

# Standard MIME types for the formats cv2.imencode can produce. Anything not
# listed falls back to ``image/<ext>``.
_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "jpe": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "bmp": "image/bmp",
    "tif": "image/tiff",
    "tiff": "image/tiff",
}


# EXIF orientation value -> the array operation that turns the stored pixels upright.
_EXIF_TRANSFORMS = {
    2: lambda a: cv2.flip(a, 1),
    3: lambda a: cv2.flip(a, -1),
    4: lambda a: cv2.flip(a, 0),
    5: lambda a: cv2.transpose(a),
    6: lambda a: cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE),
    7: lambda a: cv2.flip(cv2.transpose(a), -1),
    8: lambda a: cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE),
}


def _exif_orientation(data: bytes) -> int:
    """The EXIF orientation (1-8) of an encoded image; 1 when absent or unreadable."""
    if Image is None:
        return 1
    try:
        with Image.open(io.BytesIO(data)) as probe:  # lazy: reads headers only
            # Pillow decodes a whole PNG to look for EXIF, so only ask when the header has it.
            if probe.format == "PNG" and "exif" not in probe.info:
                return 1
            if probe.format not in ("JPEG", "MPO", "WEBP", "PNG"):
                return 1
            return int(probe.getexif().get(0x0112, 1))
    except Exception:  # damaged metadata must never stop an otherwise readable image loading
        logger.debug("could not read EXIF orientation", exc_info=True)
        return 1


def _encode_params(ext, quality=None, png_compression=None):
    """cv2.imencode/imwrite parameters for a lossy ``quality`` or a PNG compression level."""
    if quality is not None and ext in ('.jpg', '.jpeg'):
        return [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    if quality is not None and ext == '.webp':
        return [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]
    if png_compression is not None and ext == '.png':
        return [int(cv2.IMWRITE_PNG_COMPRESSION), png_compression]
    return []


class Imazing(GeometryMixin, ColorMixin, FilterMixin, FeatureMixin, DrawMixin, AnalysisMixin,
              QualityMixin):
    """
    Imazing Core: Inherits from all Mixins to provide a unified API.

    Every processing method mutates the instance and returns it, so calls can
    be chained. Use :meth:`clone` first if you need to keep the original.
    """

    #: Upper bound on the size of an image downloaded from a URL (bytes).
    MAX_URL_BYTES = 64 * 1024 * 1024

    def __init__(self, source: SourceType = None, color_space: Optional[str] = None, apply_exif: bool = True):
        self.image: Optional[np.ndarray] = None
        self.source: Optional[str] = None
        self._color_space: Optional[str] = None
        self._extra_metadata: dict = {}

        if source is not None:
            self.load(source, color_space=color_space, apply_exif=apply_exif)

    # --- I/O Operations ---

    def load(self, source: SourceType, color_space: Optional[str] = None, apply_exif: bool = True):
        """Smart loader that detects source type (path, URL, data URI, bytes, array).

        Accepts ``str`` / ``os.PathLike`` file paths, ``http(s)://`` URLs,
        ``data:image/...;base64,`` URIs, ``bytes`` / ``bytearray`` /
        ``memoryview`` of an encoded image, NumPy arrays (2-D or 3-D) and
        other ``Imazing`` instances.

        ``color_space`` lets you declare what a raw array contains (for
        example ``"RGB"`` for an array that came from Pillow or matplotlib);
        by default it is inferred from the channel count.

        Encoded images carrying an EXIF orientation tag (most phone photos) are
        turned upright, as photo viewers show them. Pass ``apply_exif=False`` to
        get the pixels exactly as stored, e.g. to match annotations made on them.

        The load is atomic: if it fails, the previously loaded image (if any)
        is left untouched.
        """
        image, label, inherited_space = self._decode_source(source, apply_exif)

        if color_space is not None:
            color_space = str(color_space).upper()
            if color_space not in VALID_COLOR_SPACES:
                raise ValueError(
                    f"Unknown color space '{color_space}'. Options: {', '.join(VALID_COLOR_SPACES)}."
                )
            if expected_channels(color_space) != channel_count(image):
                raise ValueError(
                    f"color_space '{color_space}' needs {expected_channels(color_space)} "
                    f"channel(s) but the image has {channel_count(image)}."
                )
        else:
            color_space = inherited_space

        self.image = image
        self.source = label
        self._color_space = color_space or infer_color_space(image)
        return self

    def _decode_source(self, source, apply_exif=True):
        """Return ``(array, source_label, color_space_or_None)`` or raise ImageLoadError."""
        if isinstance(source, Imazing):
            if source.image is None:
                raise ImageLoadError("Cannot load from an Imazing instance that has no image.")
            return source.image.copy(), source.source, source.color_space

        if isinstance(source, np.ndarray):
            if source.ndim not in (2, 3) or source.size == 0:
                raise ImageLoadError(
                    f"Unsupported array shape {source.shape}: expected a non-empty "
                    "2-D (grayscale) or 3-D (H, W, C) array."
                )
            array = source[:, :, 0] if source.ndim == 3 and source.shape[2] == 1 else source
            return array.copy(), "np.ndarray", None

        if isinstance(source, os.PathLike):
            source = os.fspath(source)
            if isinstance(source, bytes):
                source = os.fsdecode(source)

        if isinstance(source, str):
            if source.startswith(("http://", "https://")):
                return self._decode_bytes(self._fetch_url(source), "URL response", apply_exif), source, None
            if source.startswith("data:image"):
                return self._decode_bytes(self._decode_data_uri(source), "data URI", apply_exif), "data-uri", None
            if os.path.isfile(source):
                try:
                    # np.fromfile (instead of cv2.imread) handles unicode paths on Windows.
                    data = np.fromfile(source, dtype=np.uint8)
                except OSError as exc:
                    raise ImageLoadError(f"Could not read image file {source!r}: {exc}") from exc
                return self._decode_bytes(data, f"file {source!r}", apply_exif), source, None
            raise ImageLoadError(f"Could not load image from source: {source!r} (no such file).")

        if isinstance(source, (bytes, bytearray, memoryview)):
            return self._decode_bytes(source, "bytes", apply_exif), "bytes", None

        raise ImageLoadError(f"Unsupported image source type: {type(source).__name__}.")

    @staticmethod
    def _decode_bytes(data, what, apply_exif=True):
        buffer = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else data
        if buffer.size == 0:
            raise ImageLoadError(f"No image data in {what}.")
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ImageLoadError(f"Could not decode {what} as an image.")
        if apply_exif:
            transform = _EXIF_TRANSFORMS.get(_exif_orientation(buffer.tobytes()))
            if transform is not None:
                image = transform(image)
        return image

    @classmethod
    def _fetch_url(cls, url, timeout=10):
        """Download ``url`` and return its (content-decoded) body as bytes."""
        response = None
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()

            limit = cls.MAX_URL_BYTES
            declared = str(response.headers.get("Content-Length", ""))
            if declared.isdigit() and int(declared) > limit:
                raise ImageLoadError(
                    f"Refusing to download {url!r}: {int(declared)} bytes exceeds the "
                    f"{limit}-byte limit (Imazing.MAX_URL_BYTES)."
                )

            chunks, total = [], 0
            # iter_content() transparently handles Content-Encoding (gzip/deflate),
            # unlike reading response.raw directly.
            for chunk in response.iter_content(chunk_size=64 * 1024):
                total += len(chunk)
                if total > limit:
                    raise ImageLoadError(
                        f"Refusing to download {url!r}: response exceeds the {limit}-byte "
                        "limit (Imazing.MAX_URL_BYTES)."
                    )
                chunks.append(chunk)
            return b"".join(chunks)
        except requests.RequestException as exc:
            raise ImageLoadError(f"Failed to fetch image from {url!r}: {exc}") from exc
        finally:
            if response is not None:
                response.close()

    @staticmethod
    def _decode_data_uri(uri):
        header, comma, payload = uri.partition(",")
        if not comma:
            raise ImageLoadError("Malformed data URI: missing ',' separator.")
        if ";base64" not in header.lower():
            raise ImageLoadError("Only base64-encoded data URIs are supported.")
        payload = "".join(payload.split())  # tolerate line wrapping
        payload += "=" * (-len(payload) % 4)  # tolerate stripped padding
        try:
            return base64.b64decode(payload, validate=True)
        except ValueError as exc:  # binascii.Error is a ValueError
            raise ImageLoadError(f"Invalid base64 data in data URI: {exc}") from exc

    @classmethod
    def capture_screen(cls, region=None):
        """Captures full screen or region (x, y, w, h)."""
        if pyautogui is None:
            hint = f" ({_PYAUTOGUI_ERROR!r})" if _PYAUTOGUI_ERROR is not None else ""
            raise ImportError(
                "pyautogui not installed or unusable on this system" + hint +
                ". Install it with `pip install imazing[desktop]`; a display is required."
            )
        shot = pyautogui.screenshot(region=region)
        rgb = np.asarray(shot.convert("RGB"))
        return cls(np.ascontiguousarray(rgb[:, :, ::-1]))  # RGB to BGR

    @classmethod
    def from_clipboard(cls):
        """Reads an image from the clipboard.

        Returns ``None`` when the clipboard holds no image. If it holds
        copied image *files* (a file manager copy), the first readable one is
        loaded. Transparency is preserved (BGRA).
        """
        if not Image:
            raise ImportError("Pillow not installed")
        clip = ImageGrab.grabclipboard()
        if isinstance(clip, Image.Image):
            has_alpha = clip.mode in ("RGBA", "LA", "PA") or "transparency" in clip.info
            if has_alpha:
                return cls(cv2.cvtColor(np.asarray(clip.convert("RGBA")), cv2.COLOR_RGBA2BGRA))
            return cls(cv2.cvtColor(np.asarray(clip.convert("RGB")), cv2.COLOR_RGB2BGR))
        if isinstance(clip, (list, tuple)):
            for path in clip:
                try:
                    return cls(path)
                except ImageLoadError:
                    continue
        return None

    @classmethod
    def capture_webcam(cls, camera_index=0, warmup_frames=0):
        """Captures a single frame from webcam.

        Many cameras return dark/unexposed first frames; pass
        ``warmup_frames`` to discard a few before the real capture.
        """
        cap = cv2.VideoCapture(camera_index)
        try:
            if not cap.isOpened():
                return None
            for _ in range(max(0, int(warmup_frames))):
                cap.read()
            ret, frame = cap.read()
        finally:
            cap.release()
        if ret:
            return cls(frame)
        return None

    # --- Output ---

    def _image_for_output(self):
        """The pixels as OpenCV's writers / viewers expect them.

        OpenCV always interprets 3 channels as BGR. If this instance is in
        RGB/HSV/LAB/YUV, writing ``self.image`` directly would produce wrong
        colors, so convert to BGR first.
        """
        space = self.color_space
        if space in ("RGB", "HSV", "LAB", "YUV"):
            return convert_to(self.image, space, "BGR")
        return self.image

    @requires_image
    def save(self, path, quality=95):
        """Saves image to disk. Handles format params automatically.

        The format is chosen from the file extension. The image is written
        with correct colors even if it is currently in RGB/HSV/LAB/YUV.
        Returns ``self`` so it can end (or continue) a chain.

        Raises:
            ImageSaveError: missing/unknown extension or unsupported pixel format.
            OSError: the file cannot be written (permissions...). Missing parent
            folders are created.
        """
        path = os.fspath(path)
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        ext = os.path.splitext(path)[1].lower()
        if not ext:
            raise ImageSaveError(
                f"Cannot save to {path!r}: the file name needs an extension "
                "(e.g. .png, .jpg) so the format can be chosen."
            )
        if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not 0 <= quality <= 100:
            raise ValueError(f"quality must be between 0 and 100, got {quality!r}.")
        quality = int(quality)

        params = _encode_params(ext, quality, png_compression=9)  # PNG: max compression
        image = self._image_for_output()
        if image.dtype == np.uint16 and ext not in ('.png', '.tif', '.tiff'):
            image = to_uint8(image)  # scale 16-bit down for 8-bit-only formats instead of saturating

        # Use imencode/write for unicode path support
        try:
            success, buffer = cv2.imencode(ext, image, params)
        except cv2.error as exc:
            raise ImageSaveError(
                f"Could not encode image as {ext!r} ({self.image.dtype}, "
                f"{self.channels} channel(s)): {str(exc).strip().splitlines()[-1]}"
            ) from exc
        if not success:
            raise ImageSaveError(f"Encoding the image as {ext!r} failed.")
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "wb") as f:
            buffer.tofile(f)
        return self

    @requires_image
    def to_base64(self, format='.jpg', quality=None) -> str:
        """Returns Data URI base64 string (e.g. ``data:image/jpeg;base64,...``).

        ``format`` may be given with or without the leading dot. ``quality``
        (0-100) applies to JPEG/WebP; ``None`` uses the encoder's default.
        """
        ext = str(format).lower().lstrip('.')
        if not ext:
            raise ValueError("format must not be empty.")
        try:
            image = self._image_for_output()
            if image.dtype == np.uint16 and ext not in ('png', 'tif', 'tiff'):
                image = to_uint8(image)
            success, buffer = cv2.imencode('.' + ext, image, _encode_params('.' + ext, quality))
        except cv2.error as exc:
            raise ImageSaveError(
                f"Could not encode image as '.{ext}': {str(exc).strip().splitlines()[-1]}"
            ) from exc
        if not success:
            raise ImageSaveError(f"Encoding the image as '.{ext}' failed.")
        b64 = base64.b64encode(buffer).decode('utf-8')
        mime = _MIME_TYPES.get(ext, f"image/{ext}")
        return f"data:{mime};base64,{b64}"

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

    @property
    def color_space(self) -> Optional[str]:
        """Current color space (``GRAY``, ``BGR``, ``RGB``, ``HSV``, ``LAB``, ``BGRA`` or ``YUV``).

        Self-correcting: if an operation changed the channel count (edge
        detection, thresholding, grayscale conversion...) the stored value is
        re-inferred from the array instead of going stale.
        """
        image = self.__dict__.get("image")
        space = self.__dict__.get("_color_space")
        reconciled = reconcile_color_space(image, space)
        if reconciled != space:
            self._color_space = reconciled
        return reconciled

    @color_space.setter
    def color_space(self, value: Optional[str]) -> None:
        if value is not None:
            value = str(value).upper()
            if value not in VALID_COLOR_SPACES:
                raise ValueError(
                    f"Unknown color space '{value}'. Options: {', '.join(VALID_COLOR_SPACES)}."
                )
        self._color_space = value

    def __getattr__(self, name):
        """Forward unknown attributes to the underlying image.

        Only reached when normal lookup fails. The copy/pickle protocol names
        are never forwarded (otherwise ``copy.deepcopy`` / ``pickle`` would
        silently hand back the underlying ndarray), and ``image`` is read via
        ``__dict__`` so a half-constructed instance can't recurse forever.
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

    def __repr__(self) -> str:
        if self.image is None:
            return f"{type(self).__name__}(empty)"
        return (
            f"{type(self).__name__}(shape={self.image.shape}, dtype={self.image.dtype}, "
            f"color_space={self.color_space!r}, source={self.source!r})"
        )

    @property
    @requires_image
    def metadata(self) -> dict:
        """Structural metadata about the loaded image, always current.

        Assigning a dict stores *extra* user keys that are merged in; the
        structural keys (width, height, ...) are recomputed on every access
        so they can never go stale after resize/crop/convert.
        """
        meta = dict(self._extra_metadata)
        meta.update(self._calculate_metadata())
        return meta

    @metadata.setter
    def metadata(self, value: dict) -> None:
        self._extra_metadata = dict(value) if value else {}

    def _calculate_metadata(self) -> dict:
        return {
            "width": self.image.shape[1],
            "height": self.image.shape[0],
            "channels": self.channels,
            "color_space": self.color_space,
            "dtype": str(self.image.dtype),
            "has_alpha": self.has_alpha,
        }

    def clone(self):
        """Returns an independent copy of this Imazing image (works on an empty instance too)."""
        cloned = self.__class__()
        cloned.image = self.image.copy() if self.image is not None else None
        cloned.source = self.source
        cloned._color_space = self.__dict__.get("_color_space")
        cloned._extra_metadata = dict(self._extra_metadata)
        return cloned

    @requires_image
    def show(self, window_name="Imazing Preview", wait=True):
        """Displays the image in a GUI window.

        With ``wait=True`` (default) this blocks until a key is pressed and
        then closes *this* window only. With ``wait=False`` it returns
        immediately; OpenCV only repaints when ``cv2.waitKey()`` runs, so call
        it yourself (e.g. ``cv2.waitKey(1)`` in a video loop).
        """
        cv2.imshow(window_name, self._image_for_output())
        if wait:
            cv2.waitKey(0)
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass  # the user already closed it with the window's own button
