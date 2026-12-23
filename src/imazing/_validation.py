"""Shared helpers. Not part of the public API."""

from __future__ import annotations

import functools
import numbers

import cv2
import numpy as np

from .exceptions import NoImageLoadedError


def requires_image(method):
    """Guard a mixin method that operates on `self.image`.

    Without this, calling e.g. `Imazing().resize(width=10)` fails deep
    inside OpenCV with a bare `AttributeError: 'NoneType' object has no
    attribute 'shape'`.

    This raises a clear, catchable error at the point of the actual mistake instead.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self.image is None:
            raise NoImageLoadedError(
                f"{method.__qualname__}() requires a loaded image, but none is set. "
                "Call .load(source) first, or pass a source to Imazing(source)."
            )
        return method(self, *args, **kwargs)
    return wrapper


# Attribute forwarding -----------------------------------------------------
# Imazing and AnnotatedImage forward unknown attributes to the object they wrap, so
# `img.mean()` or `np.asarray(img)` just work. These names must never be forwarded:
# copy.copy / copy.deepcopy / pickle probe them on the *instance*. Forwarding hands
# them the wrapped array's own implementations (so `deepcopy(Imazing)` returned a bare
# ndarray), and probing a half-built instance -- exactly what unpickling does -- used to
# recurse forever, because the forwarder itself needs `self.image`.
NEVER_FORWARD = frozenset({
    "image",
    "__copy__", "__deepcopy__",
    "__getstate__", "__setstate__",
    "__reduce__", "__reduce_ex__",
    "__getnewargs__", "__getnewargs_ex__", "__getinitargs__",
})


# Color-space bookkeeping ------------------------------------------------
VALID_COLOR_SPACES = ('GRAY', 'BGR', 'RGB', 'HSV', 'LAB', 'BGRA', 'YUV')

# BGR is the hub: every space converts to/from BGR directly, and a
# transition between two non-BGR spaces (e.g. HSV -> LAB) is routed through
# it, since OpenCV doesn't expose most of those pairs as a single flag.
_TO_BGR = {
    'GRAY': cv2.COLOR_GRAY2BGR,
    'RGB': cv2.COLOR_RGB2BGR,
    'HSV': cv2.COLOR_HSV2BGR,
    'LAB': cv2.COLOR_Lab2BGR,
    'BGRA': cv2.COLOR_BGRA2BGR,
    'YUV': cv2.COLOR_YUV2BGR,
}

_FROM_BGR = {
    'GRAY': cv2.COLOR_BGR2GRAY,
    'RGB': cv2.COLOR_BGR2RGB,
    'HSV': cv2.COLOR_BGR2HSV,
    'LAB': cv2.COLOR_BGR2Lab,
    'BGRA': cv2.COLOR_BGR2BGRA,
    'YUV': cv2.COLOR_BGR2YUV,
}

# Spaces whose first/only "brightness-like" channel is not simply every channel.
# Maps space -> index of the channel that carries lightness.
LIGHTNESS_CHANNEL = {'HSV': 2, 'LAB': 0, 'YUV': 0}


def channel_count(image):
    """Number of channels of an array (1 for 2-D arrays)."""
    return 1 if image.ndim == 2 else image.shape[2]


def expected_channels(color_space):
    """How many channels a given color space occupies."""
    if color_space == 'GRAY':
        return 1
    if color_space == 'BGRA':
        return 4
    return 3


def infer_color_space(image):
    """Best-effort guess of an array's color space from its shape alone, used the moment an image is loaded.
    1/3/4-channel -> GRAY/BGR/BGRA convention."""
    if image is None:
        return None
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return 'GRAY'
    if image.ndim == 3 and image.shape[2] == 3:
        return 'BGR'
    if image.ndim == 3 and image.shape[2] == 4:
        return 'BGRA'
    return None  # unusual channel count -- caller shouldn't assume a space


def reconcile_color_space(image, color_space):
    """Return `color_space` if it is consistent with the array's channel
    count, otherwise re-infer it from the shape.

    Operations such as edge detection or thresholding turn a 3-channel image
    into a 1-channel one without touching the stored ``color_space``; this
    keeps the two from drifting apart.
    """
    if image is None:
        return color_space
    if color_space is None or expected_channels(color_space) != channel_count(image):
        return infer_color_space(image)
    return color_space


def convert_to(image, current, target):
    """Converts `image` from `current` color space to `target`, routing
    through BGR when there's no direct OpenCV conversion code.

    When no conversion is needed (``current == target``) the *same array
    object* is returned, so callers must copy before mutating. Otherwise a
    new array is returned.
    """
    current = (current or 'BGR').upper()
    target = target.upper()
    if current not in VALID_COLOR_SPACES:
        raise ValueError(f"Unknown source color space '{current}'.")
    if target not in VALID_COLOR_SPACES:
        raise ValueError(f"Unknown target color space '{target}'.")
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        # A single-channel array can only be gray, whatever its label claims. Trusting
        # the shape keeps a stale label from sending cvtColor a 2-D array it can't convert.
        current = 'GRAY'
    if current == target:
        return image
    try:
        if current != 'BGR':
            image = cv2.cvtColor(image, _TO_BGR[current])
        if target != 'BGR':
            image = cv2.cvtColor(image, _FROM_BGR[target])
    except cv2.error as exc:
        raise ValueError(
            f"Cannot convert a {image.dtype} image from {current} to {target}: "
            f"{str(exc).strip().splitlines()[-1]}"
        ) from exc
    return image


def as_gray(image, current):
    """Returns a grayscale version of `image` for methods (face/contour
    detection, OCR, perceptual hashing) that need single-channel input,
    converting from whatever color space it's actually in."""
    return convert_to(image, current, 'GRAY')


def as_bgr(image, current):
    """Returns a 3-channel BGR version of `image` for methods that expect that specific layout."""
    return convert_to(image, current, 'BGR')


# Alpha handling ---------------------------------------------------------
def split_alpha(image, color_space):
    """Split a BGRA image into (color, alpha). Other layouts return (image, None)."""
    if color_space == 'BGRA' and image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3]
    return image, None


def join_alpha(color, alpha):
    """Inverse of :func:`split_alpha`."""
    if alpha is None:
        return color
    return np.dstack([color, alpha])


# Dtype guards -----------------------------------------------------------
def require_uint8(image, what):
    """Raise a clear error for operations that only accept 8-bit images."""
    if image.dtype != np.uint8:
        raise ValueError(
            f"{what} requires an 8-bit (uint8) image, got {image.dtype}. "
            "Convert it first, e.g. Imazing(arr.astype('uint8'))."
        )


def to_uint8(image):
    """Losslessly-as-possible 8-bit view of an image for detectors that need
    uint8 input. uint16 is scaled down; other dtypes are rejected."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image >> 8).astype(np.uint8)
    raise ValueError(f"Unsupported pixel type {image.dtype}; expected uint8 or uint16.")


def gray_uint8(image, color_space):
    """Grayscale uint8 version of `image`, whatever it started as."""
    return as_gray(to_uint8(image), color_space)


# Argument helpers -------------------------------------------------------
def positive_int(value, name):
    """Coerce a size-like argument to an int >= 1, or raise a clear error."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    ivalue = int(np.floor(value + 0.5))
    if ivalue < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return ivalue


def non_negative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    ivalue = int(np.floor(value + 0.5))
    if ivalue < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")
    return ivalue


def normalize_color(image, color):
    """Return `color` as a tuple with one entry per channel of `image`.

    * A single number (or 1-tuple) is treated as a grey level and repeated
      across the color channels (alpha stays opaque).
    * A shorter tuple is padded with 255 (e.g. an opaque alpha).
    * A longer tuple is truncated (e.g. a BGR colour on a grey image uses B).

    Colors are always given in BGR order, matching OpenCV conventions,
    regardless of the image's color space.
    """
    channels = channel_count(image)
    if isinstance(color, numbers.Real):
        color = (color,)
    color = tuple(color)
    if not color:
        raise ValueError("color must not be empty.")
    if len(color) == 1 and channels >= 3:
        grey = color[0]
        return (grey, grey, grey) + ((255,) if channels == 4 else ())
    if channels == 1 and len(color) >= 3:
        b, g, r = color[:3]
        return (int(round(0.114 * b + 0.587 * g + 0.299 * r)),)
    if len(color) < channels:
        color = color + (255,) * (channels - len(color))
    return color[:channels]
