"""Helpers shared by the apps. Not part of the public API."""

from __future__ import annotations

import os
from contextlib import contextmanager

import cv2
import numpy as np

from .. import Imazing, ImazingError, VideoStream


def as_bgr_image(source) -> Imazing:
    """A private 8-bit BGR copy of any source ``Imazing`` accepts, so apps can
    work on it without touching the caller's object."""
    image = Imazing(source)
    pixels = image.to_numpy()
    if pixels.dtype == np.uint16:
        image = Imazing((pixels >> 8).astype(np.uint8), color_space=image.color_space)
    elif pixels.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 or uint16 image, got {pixels.dtype}.")
    return image.convert_color("BGR")


def same_file(a, b) -> bool:
    return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)


@contextmanager
def open_video(source):
    """A ``VideoStream`` that is known to be open, and is always released."""
    stream = VideoStream(source)
    try:
        if not stream.is_opened:
            raise ImazingError(f"Could not open video source {source!r}.")
        yield stream
    finally:
        stream.release()


def write_video(output_path, frames, fps):
    """Write ``frames`` (``Imazing`` or arrays) to ``output_path`` and return how
    many were written. The size comes from the first frame."""
    output_path = os.fspath(output_path)
    writer = None
    count = 0
    try:
        for frame in frames:
            pixels = frame.image if isinstance(frame, Imazing) else np.asarray(frame)
            if writer is None:
                height, width = pixels.shape[:2]
                fourcc = "XVID" if output_path.lower().endswith(".avi") else "mp4v"
                folder = os.path.dirname(output_path)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*fourcc),
                                         fps if fps > 0 else 30.0, (width, height))
                if not writer.isOpened():
                    raise OSError(f"Could not open {output_path!r} for video writing.")
                size = (width, height)
            if pixels.ndim == 2:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
            elif pixels.shape[2] == 4:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
            if (pixels.shape[1], pixels.shape[0]) != size:
                pixels = cv2.resize(pixels, size)
            writer.write(np.ascontiguousarray(pixels))
            count += 1
    finally:
        if writer is not None:
            writer.release()
    return count
