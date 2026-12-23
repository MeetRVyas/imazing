from __future__ import annotations

import os

import cv2
import numpy as np

from ._validation import channel_count, normalize_color, requires_image


def _normalize_color(image, color):
    """Extends or truncates a color tuple to match the image's channel
    count. Without this, drawing on a BGRA image with a plain 3-value BGR
    color leaves the alpha channel at 0 (OpenCV zero-fills channels the
    color tuple doesn't specify) -- the shape is drawn but fully
    transparent, with no error to indicate anything went wrong.

    A single number is accepted as a grey level.
    """
    return normalize_color(image, color)


def _i(value):
    """Round a coordinate / size to the int OpenCV's drawing functions require."""
    return int(np.floor(float(value) + 0.5))


def _blend(roi, overlay, alpha):
    """Blend ``overlay`` over ``roi`` (same height/width) and return the result
    in ``roi``'s dtype and channel layout.

    The overlay may be gray, BGR or BGRA; a BGRA overlay's own alpha channel is
    honoured per pixel (multiplied by the global ``alpha``).
    """
    dtype = roi.dtype
    if overlay.dtype != dtype:
        raise ValueError(
            f"overlay dtype ({overlay.dtype}) must match the image dtype ({dtype})."
        )

    base_channels, ov_channels = channel_count(roi), channel_count(overlay)
    if ov_channels not in (1, 3, 4):
        raise ValueError(f"Unsupported overlay with {ov_channels} channels.")

    ov_alpha = None
    if ov_channels == 4:
        ov_alpha, overlay = overlay[:, :, 3], overlay[:, :, :3]
        ov_channels = 3

    base_color_channels = 1 if base_channels == 1 else 3
    if base_color_channels == 3 and ov_channels == 1:
        overlay = np.dstack([overlay, overlay, overlay])
    elif base_color_channels == 1 and ov_channels == 3:
        overlay = cv2.cvtColor(np.ascontiguousarray(overlay), cv2.COLOR_BGR2GRAY)

    if base_channels == 4:
        base_color, base_alpha = roi[:, :, :3], roi[:, :, 3]
    else:
        base_color, base_alpha = roi, None

    if ov_alpha is None:
        blended = cv2.addWeighted(np.ascontiguousarray(base_color), 1 - alpha,
                                  np.ascontiguousarray(overlay), alpha, 0)
        if base_alpha is None:
            return blended
        full = np.full_like(base_alpha, np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) \
            else np.ones_like(base_alpha)
        out_alpha = cv2.addWeighted(np.ascontiguousarray(base_alpha), 1 - alpha, full, alpha, 0)
        return np.dstack([blended, out_alpha])

    if not np.issubdtype(dtype, np.integer):
        raise ValueError("Per-pixel overlay transparency requires an integer image dtype.")
    maxval = float(np.iinfo(dtype).max)
    a = (ov_alpha.astype(np.float32) / maxval) * float(alpha)         # (h, w)
    a_c = a[:, :, np.newaxis] if base_color.ndim == 3 else a
    out = base_color.astype(np.float32) * (1.0 - a_c) + overlay.astype(np.float32) * a_c
    out = np.clip(out + 0.5, 0, maxval).astype(dtype)
    if base_alpha is None:
        return out
    out_a = (base_alpha.astype(np.float32) / maxval) * (1.0 - a) + a
    out_alpha = np.clip(out_a * maxval + 0.5, 0, maxval).astype(dtype)
    return np.dstack([out, out_alpha])


class DrawMixin:
    """Handles Annotation and Overlays

    Colors are always given in **BGR** order (OpenCV's convention), whatever
    the image's current color space. A single number is a grey level.
    Coordinates may be ints or floats (rounded).
    """

    @requires_image
    def draw_rect(self, x, y, w, h, color=(0, 255, 0), thickness=2):
        color = _normalize_color(self.image, color)
        cv2.rectangle(self.image, (_i(x), _i(y)), (_i(x + w), _i(y + h)), color, _i(thickness))
        return self

    @requires_image
    def draw_circle(self, x, y, r, color=(0, 0, 255), thickness=-1):
        color = _normalize_color(self.image, color)
        cv2.circle(self.image, (_i(x), _i(y)), _i(r), color, _i(thickness))
        return self

    @requires_image
    def draw_text(self, text, x, y, size=1.0, color=(255, 255, 255), thickness=1):
        """Draws text (OpenCV's built-in font: ASCII only)."""
        color = _normalize_color(self.image, color)
        cv2.putText(self.image, str(text), (_i(x), _i(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    float(size), color, _i(thickness))
        return self

    @requires_image
    def overlay_image(self, overlay_img, x=0, y=0, alpha=0.5):
        """Overlays another image (Imazing object / numpy array / file path) with transparency.

        ``alpha`` is the global opacity of the overlay. If the overlay has its
        own alpha channel (a BGRA logo/PNG) it is honoured per pixel on top of
        that. The overlay may be gray, BGR or BGRA regardless of the base
        image's layout, but must share its dtype and (for 3-channel images)
        color space.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0.")

        if isinstance(overlay_img, (str, os.PathLike)):
            from .core import Imazing  # local import: core imports this module
            overlay_img = Imazing(overlay_img)
        if not isinstance(overlay_img, np.ndarray):
            overlay_img = overlay_img.to_numpy()

        x, y = _i(x), _i(y)
        h, w = overlay_img.shape[:2]
        img_h, img_w = self.image.shape[:2]

        # Intersect the overlay's bounding box (which may start negative or
        # extend past the edges) with the base image's bounds.
        dest_x0, dest_y0 = max(x, 0), max(y, 0)
        dest_x1, dest_y1 = min(x + w, img_w), min(y + h, img_h)

        if dest_x1 <= dest_x0 or dest_y1 <= dest_y0:
            return self  # overlay doesn't touch the image at all

        # The matching crop of the overlay itself,
        # offset by however much was cut off on the left/top.
        src_x0, src_y0 = dest_x0 - x, dest_y0 - y
        src_x1 = src_x0 + (dest_x1 - dest_x0)
        src_y1 = src_y0 + (dest_y1 - dest_y0)

        roi = self.image[dest_y0:dest_y1, dest_x0:dest_x1]
        overlay_crop = overlay_img[src_y0:src_y1, src_x0:src_x1]

        self.image[dest_y0:dest_y1, dest_x0:dest_x1] = _blend(roi, overlay_crop, alpha)
        return self
