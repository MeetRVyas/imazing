"""Motion detection for a fixed camera."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import AnnotationSet, BoundingBox, Imazing, ImazingError
from ._common import open_video, same_file, write_video


class MotionDetector:
    """Feed frames in order; get boxes around whatever differs from the learnt
    background. The camera must stay still.

        detector = MotionDetector()
        for frame in VideoStream(0):
            moving = detector.update(frame)
            frame.draw(moving)
    """

    def __init__(self, min_area: int = 500, sensitivity: float = 25.0, history: int = 300,
                 warmup: int = 10):
        """``min_area``: smallest blob reported, in pixels. ``sensitivity``: how far
        a pixel must differ (lower reacts to more). ``history``: frames the
        background adapts over. ``warmup``: initial frames that only train it."""
        self.min_area = min_area
        self.warmup = warmup
        self._seen = 0
        self._model = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=sensitivity, detectShadows=True)

    def update(self, frame) -> AnnotationSet:
        """Boxes labelled ``"motion"`` for this frame, largest first."""
        pixels = frame.image if isinstance(frame, Imazing) else np.asarray(frame)
        mask = self._model.apply(pixels)
        self._seen += 1
        if self._seen <= self.warmup:
            return AnnotationSet()
        mask = np.where(mask >= 200, 255, 0).astype(np.uint8)  # 127 marks shadows
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [
            BoundingBox(*cv2.boundingRect(c), label="motion")
            for c in contours if cv2.contourArea(c) >= self.min_area
        ]
        return AnnotationSet(boxes=sorted(boxes, key=lambda b: -b.area))


@dataclass
class MotionEvent:
    start_frame: int
    end_frame: int  # inclusive
    start_time: float  # seconds
    end_time: float


def _to_events(active, fps, min_frames, max_gap):
    runs = []
    for index in active:
        if runs and index - runs[-1][1] - 1 <= max_gap:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [
        MotionEvent(start, end, start / fps, (end + 1) / fps)
        for start, end in runs if end - start + 1 >= min_frames
    ]


def detect_motion(input_path, output_path=None, min_frames: int = 3, max_gap: int = 10,
                  **detector_options) -> list[MotionEvent]:
    """The stretches of a video where something moves.

    Events shorter than ``min_frames`` are dropped and pauses up to ``max_gap``
    frames don't split one. With ``output_path``, also writes a copy with moving
    areas outlined. ``detector_options`` go to :class:`MotionDetector`. Times
    assume 30 fps if the file reports none.
    """
    if output_path is not None and same_file(input_path, output_path):
        raise ValueError("output_path must differ from input_path.")
    detector = MotionDetector(**detector_options)
    active: list[int] = []
    total = 0

    with open_video(input_path) as stream:
        fps = stream.fps if stream.fps > 0 else 30.0

        def processed():
            nonlocal total
            for index, frame in enumerate(stream):
                total += 1
                moving = detector.update(frame)
                if moving:
                    active.append(index)
                    frame.draw(moving, labels=False)
                yield frame

        if output_path is None:
            for _ in processed():
                pass
        else:
            write_video(output_path, processed(), fps)
    if total == 0:
        raise ImazingError(f"No frames could be read from {input_path!r}.")
    return _to_events(active, fps, min_frames, max_gap)
