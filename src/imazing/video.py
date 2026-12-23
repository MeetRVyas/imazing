from __future__ import annotations

import os

import cv2
import numpy as np

from .core import Imazing
from ._validation import to_uint8


class VideoStream:
    """Helper for reading/writing video or continuous webcam processing.

    Construction never raises for an unreadable source (``read_frame()`` just
    returns ``None``); check :attr:`is_opened` if you need to know. Usable as a
    context manager, and iterable over its frames::

        with VideoStream("clip.mp4") as vs:
            for frame in vs:
                ...
    """

    def __init__(self, source=0):
        if isinstance(source, os.PathLike):
            source = os.fspath(source)
        self.cap = cv2.VideoCapture(source)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps == fps else 0.0  # NaN -> 0 (some webcams report NaN)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.writer = None

    @property
    def is_opened(self) -> bool:
        """True if the capture device / file was opened successfully."""
        return bool(self.cap.isOpened())

    def read_frame(self):
        ret, frame = self.cap.read()
        if ret:
            return Imazing(frame)
        return None

    def __iter__(self):
        while True:
            frame = self.read_frame()
            if frame is None:
                return
            yield frame

    def start_recording(self, filename, fps=None, fourcc='mp4v'):
        """Start writing frames to ``filename``.

        Raises ``RuntimeError`` if the stream has no frame size yet (it failed
        to open) and ``OSError`` if the file / codec can't be opened. Calling
        it again finishes the previous recording first.
        """
        if self.width < 1 or self.height < 1:
            raise RuntimeError(
                "Cannot start recording: the video stream reports no frame size "
                "(was the source opened? see VideoStream.is_opened)."
            )
        if fps is None:
            fps = self.fps if self.fps > 0 else 20.0
        if not fps > 0:
            raise ValueError(f"fps must be positive, got {fps!r}.")
        if len(fourcc) != 4:
            raise ValueError(f"fourcc must be a 4-character code such as 'mp4v', got {fourcc!r}.")

        self.stop_recording()  # don't leak (or corrupt) a previous writer
        filename = os.fspath(filename)
        writer = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*fourcc), fps, (self.width, self.height))
        if not writer.isOpened():
            writer.release()
            raise OSError(
                f"Could not open {filename!r} for video writing with codec {fourcc!r}; "
                "check that the folder exists and that the codec/extension are supported."
            )
        self.writer = writer

    def _frame_for_writer(self, frame):
        """Normalise a frame to what VideoWriter needs: 8-bit BGR at the stream size.

        ``VideoWriter.write`` silently discards frames whose size, depth or
        channel count differ from what it was opened with, so a processed
        frame (resized, grayscale, BGRA...) used to vanish without a trace.
        """
        if isinstance(frame, Imazing):
            arr = frame._image_for_output()
        else:
            arr = np.asarray(frame)
        arr = to_uint8(arr)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif not (arr.ndim == 3 and arr.shape[2] == 3):
            raise ValueError(f"Cannot write a frame of shape {arr.shape} to a video.")

        if arr.shape[1] != self.width or arr.shape[0] != self.height:
            shrinking = arr.shape[0] * arr.shape[1] > self.width * self.height
            arr = cv2.resize(arr, (self.width, self.height),
                             interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        return np.ascontiguousarray(arr)

    def write_frame(self, imazing_obj):
        """Append a frame (an ``Imazing`` or a NumPy array) to the recording.

        Frames that don't match the stream's size or format are converted
        (grayscale/BGRA -> BGR, resized) instead of being silently dropped.
        """
        if self.writer is None:
            raise RuntimeError("write_frame() called before start_recording().")
        if imazing_obj is None:
            raise ValueError("Cannot write a None frame (did read_frame() hit the end of the stream?).")
        self.writer.write(self._frame_for_writer(imazing_obj))

    def stop_recording(self):
        """Finish the current recording (no-op if none is active)."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def release(self):
        self.cap.release()
        self.stop_recording()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False
