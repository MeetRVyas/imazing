"""What changed between two images, and where is this thing on my screen?"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import AnnotationSet, BoundingBox, Imazing
from ._common import as_bgr_image
from .align import align_images


@dataclass
class DiffResult:
    regions: AnnotationSet   # one box per changed area, largest first
    changed_fraction: float  # share of pixels that differ
    mask: np.ndarray         # 0/255, the differing pixels
    image: Imazing           # ``after`` with the changed areas outlined

    @property
    def identical(self) -> bool:
        return self.changed_fraction == 0.0


def visual_diff(before, after, threshold: int = 25, min_area: int = 25,
                resize: bool = False, align: bool = False) -> DiffResult:
    """Compare two images pixel by pixel, e.g. two UI screenshots.

    Args:
        threshold: how far (0-255) any channel must move to count, which ignores
            compression noise.
        min_area: boxes are only reported for changes of at least this many pixels.
        resize: scale ``after`` to ``before``'s size instead of refusing.
        align: first register ``after`` onto ``before`` (for photos taken from
            slightly different positions). Areas ``after`` doesn't cover are ignored.
    """
    first, second = as_bgr_image(before), as_bgr_image(after)
    covered = None
    if align:
        alignment = align_images(second, first)
        height, width = second.shape[:2]
        covered = cv2.warpPerspective(np.full((height, width), 255, np.uint8), alignment.homography,
                                      (first.shape[1], first.shape[0]), flags=cv2.INTER_NEAREST)
        covered = cv2.erode(covered, np.ones((5, 5), np.uint8))
        second = alignment.image
    elif first.shape != second.shape:
        if not resize:
            raise ValueError(
                f"Images differ in size ({first.shape[1]}x{first.shape[0]} vs "
                f"{second.shape[1]}x{second.shape[0]}); pass resize=True or align=True.")
        second.resize(width=first.shape[1], height=first.shape[0])

    delta = cv2.absdiff(first.to_numpy(), second.to_numpy()).max(axis=2)
    mask = np.where(delta > threshold, 255, 0).astype(np.uint8)
    if covered is not None:
        mask[covered == 0] = 0

    # Join nearby changed pixels so one edited word is one region, not twenty.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for index in range(1, count):
        x, y, w, h, _ = (int(v) for v in stats[index])
        changed = int(np.count_nonzero(mask[y:y + h, x:x + w][labels[y:y + h, x:x + w] == index]))
        if changed >= min_area:
            boxes.append(BoundingBox(x, y, w, h, label="changed"))
    boxes.sort(key=lambda b: -b.area)

    highlighted = second.clone()
    for box in boxes:
        highlighted.draw_rect(box.x, box.y, box.width, box.height, color=(0, 0, 255), thickness=2)
    return DiffResult(AnnotationSet(boxes=boxes), float(np.count_nonzero(mask) / mask.size),
                      mask, highlighted)


def find_on_screen(template, threshold: float = 0.85, scales=(1.0,), region=None) -> AnnotationSet:
    """Take a screenshot and locate ``template`` in it. Needs the ``desktop`` extra.

    Boxes are in screenshot pixels, offset by ``region`` if given. On high-DPI
    displays these can differ from mouse coordinates.
    """
    screen = Imazing.capture_screen(region=region)
    found = screen.find_template(template, threshold=threshold, scales=scales)
    if region is not None:
        for box in found.boxes:
            box.x += region[0]
            box.y += region[1]
    return found
