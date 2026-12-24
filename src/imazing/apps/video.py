"""Run a function over every frame of a video."""

from __future__ import annotations

import numpy as np

from .. import Imazing, ImazingError
from ._common import open_video, same_file, write_video


def process_video(input_path, output_path, frame_fn) -> int:
    """Apply ``frame_fn`` to each frame and write the results to ``output_path``.

    ``frame_fn`` receives an ``Imazing`` frame and may modify it in place or
    return a new image (``Imazing`` or uint8 array); the output size of the first
    frame decides the size of the new video.
    Returns the number of frames written. Audio is not carried over.

        process_video("in.mp4", "out.mp4", lambda f: f.detect_edges())
    """
    if same_file(input_path, output_path):
        raise ValueError("output_path must differ from input_path.")

    with open_video(input_path) as stream:
        def results():
            for frame in stream:
                result = frame_fn(frame)
                if result is None:
                    result = frame
                elif not isinstance(result, Imazing) and not (
                        isinstance(result, np.ndarray) and result.dtype == np.uint8 and result.ndim in (2, 3)):
                    # e.g. detect_faces() boxes, which must not be written as pixels
                    raise TypeError(f"frame_fn must return an image or None, got {type(result).__name__}.")
                yield result

        written = write_video(output_path, results(), stream.fps)
    if written == 0:
        raise ImazingError(f"No frames could be read from {input_path!r}.")
    return written
