"""Stitch overlapping photos into one."""

from __future__ import annotations

import cv2

from .. import Imazing, ImazingError
from ._common import as_bgr_image

_FAILURES = {
    1: "not enough overlapping images",
    2: "could not relate the images to each other",
    3: "could not estimate the camera positions",
}


def stitch(images, mode: str = "panorama") -> Imazing:
    """Combine overlapping images.

    ``mode="panorama"`` is for a camera turned on the spot; ``"scans"`` for flat
    material such as a scanned map in pieces. Neighbouring shots should share
    roughly a third of their content.

    Raises:
        ImazingError: OpenCV could not join them (usually too little overlap or
        too little texture).

        stitch(["left.jpg", "middle.jpg", "right.jpg"]).save("wide.jpg")
    """
    modes = {"panorama": cv2.Stitcher_PANORAMA, "scans": cv2.Stitcher_SCANS}
    if mode not in modes:
        raise ValueError(f"mode must be one of {', '.join(modes)}, got {mode!r}.")
    frames = [as_bgr_image(source).to_numpy() for source in images]
    if len(frames) < 2:
        raise ValueError("stitch() needs at least two images.")
    status, result = cv2.Stitcher_create(modes[mode]).stitch(frames)
    if status != 0:
        hint = " If the subject is flat or the camera moved sideways, try mode='scans'." if mode == "panorama" else ""
        raise ImazingError(f"Stitching failed: {_FAILURES.get(status, f'error code {status}')}.{hint}")
    return Imazing(result)
