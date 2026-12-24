"""Feature matching: line one photo up with another, or locate an object in a
scene even when it is rotated, scaled or seen at an angle."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import Imazing, ImazingError, Polygon
from ._common import as_bgr_image

_METHODS = ("sift", "orb")


@dataclass
class Alignment:
    image: Imazing          # the input, warped into the reference's frame
    homography: np.ndarray  # 3x3, input pixels -> reference pixels
    inliers: int            # matches that agree with the homography


def _homography(source: Imazing, destination: Imazing, method, min_matches, max_features):
    """The homography mapping ``source`` onto ``destination``, or ``(None, 0)``."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}, got {method!r}.")
    if min_matches < 4:
        raise ValueError(f"min_matches must be at least 4, got {min_matches}.")
    if method == "sift":
        detector, norm = cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2
    else:
        detector, norm = cv2.ORB_create(nfeatures=max_features), cv2.NORM_HAMMING
    grays = [image.clone().convert_color("GRAY").to_numpy() for image in (source, destination)]
    (keys_a, desc_a), (keys_b, desc_b) = (detector.detectAndCompute(g, None) for g in grays)
    if desc_a is None or desc_b is None or len(keys_a) < 4 or len(keys_b) < 4:
        return None, 0

    pairs = cv2.BFMatcher(norm).knnMatch(desc_a, desc_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_matches:
        return None, 0
    points_a = np.float32([keys_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    points_b = np.float32([keys_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, inlier_mask = cv2.findHomography(points_a, points_b, cv2.RANSAC, 5.0)
    if matrix is None or int(inlier_mask.sum()) < min_matches:
        return None, 0
    return matrix, int(inlier_mask.sum())


def align_images(image, reference, method: str = "sift", min_matches: int = 10,
                 max_features: int = 5000) -> Alignment:
    """Warp ``image`` so it lines up with ``reference`` (same size as the latter).

    Suited to flat subjects (forms, pages, screens) or cameras that only rotate.

    Raises:
        ImazingError: the two share too few recognisable details.
    """
    moving, fixed = as_bgr_image(image), as_bgr_image(reference)
    matrix, inliers = _homography(moving, fixed, method, min_matches, max_features)
    if matrix is None:
        raise ImazingError("Could not align: too few matching details between the two images.")
    pixels = cv2.warpPerspective(moving.to_numpy(), matrix, (fixed.shape[1], fixed.shape[0]))
    return Alignment(Imazing(pixels), matrix, inliers)


def find_object(template, scene, method: str = "sift", min_matches: int = 10,
                max_features: int = 5000) -> Polygon | None:
    """Where the flat object in ``template`` appears in ``scene``, as its four
    corners (top-left, top-right, bottom-right, bottom-left of the template), or
    ``None``. Handles rotation, scale and perspective, but needs a textured object.
    """
    needle, haystack = as_bgr_image(template), as_bgr_image(scene)
    matrix, inliers = _homography(needle, haystack, method, min_matches, max_features)
    if matrix is None:
        return None
    height, width = needle.shape[:2]
    corners = np.float32([(0, 0), (width, 0), (width, height), (0, height)]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, matrix)
    # A twisted or collapsed outline means the matches were coincidences.
    if not cv2.isContourConvex(projected) or cv2.contourArea(projected) < 16:
        return None
    return Polygon([(float(x), float(y)) for x, y in projected.reshape(-1, 2)], label="object",
                   score=min(1.0, inliers / 50.0))
