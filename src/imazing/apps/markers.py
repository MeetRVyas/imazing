"""ArUco / AprilTag square markers: make them, find them, pin pictures to them."""

from __future__ import annotations

import cv2
import numpy as np

from .. import AnnotationSet, Imazing, ImazingError, Polygon
from ._common import as_bgr_image


def _dictionary(name: str):
    wanted = f"DICT_{name}".lower()
    for attribute in dir(cv2.aruco):
        if attribute.lower() == wanted:
            key = getattr(cv2.aruco, attribute)
            getter = getattr(cv2.aruco, "getPredefinedDictionary", None) or cv2.aruco.Dictionary_get
            return getter(key)
    raise ValueError(f"Unknown marker dictionary {name!r} (examples: '4x4_50', '6x6_250', 'apriltag_36h11').")


def _detect(gray, dictionary):
    modern = hasattr(cv2.aruco, "ArucoDetector")  # OpenCV >= 4.7
    parameters = cv2.aruco.DetectorParameters() if modern else cv2.aruco.DetectorParameters_create()
    # OpenCV up to 4.7 treats a marker and the edge of its white margin as one
    # candidate and keeps the margin, which can't be decoded. This keeps them apart.
    parameters.minMarkerDistanceRate = 0.035
    if modern:
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
    if ids is None:
        return []
    return sorted(((int(i), c.reshape(4, 2)) for c, i in zip(corners, ids.ravel())), key=lambda m: m[0])


def generate_marker(marker_id: int, size: int = 200, dictionary: str = "4x4_50",
                    border: bool = True) -> Imazing:
    """A printable marker ``size`` px across, plus (by default) the white margin
    detection relies on."""
    chosen = _dictionary(dictionary)
    count = len(chosen.bytesList)
    if not 0 <= marker_id < count:
        raise ValueError(f"marker_id must be between 0 and {count - 1} for dictionary {dictionary!r}.")
    if hasattr(cv2.aruco, "generateImageMarker"):
        pixels = cv2.aruco.generateImageMarker(chosen, marker_id, size)
    else:
        pixels = cv2.aruco.drawMarker(chosen, marker_id, size)
    image = Imazing(pixels)
    if border:
        margin = max(1, size // 8)
        image.pad(margin, margin, margin, margin, color=255)
    return image


def find_markers(source, dictionary: str = "4x4_50") -> AnnotationSet:
    """Every marker in view: a polygon (corners clockwise from the marker's own
    top-left) and a box, each with ``label="marker"`` and ``text`` set to its id."""
    gray = as_bgr_image(source).convert_color("GRAY").to_numpy()
    found = AnnotationSet()
    for marker_id, corners in _detect(gray, _dictionary(dictionary)):
        polygon = Polygon([(float(x), float(y)) for x, y in corners], label="marker")
        box = polygon.bounding_box()
        box.text = str(marker_id)
        found.add(box)
        found.add(polygon)
    return found


def overlay_on_marker(source, overlay, marker_id: int | None = None, dictionary: str = "4x4_50",
                      scale: float = 1.0) -> Imazing:
    """A copy of ``source`` with ``overlay`` drawn in perspective over a marker
    (simple augmented reality). ``marker_id=None`` covers every marker seen;
    ``scale`` > 1 makes the picture larger than the marker. The overlay is
    stretched to the marker's square shape.

    Raises:
        ImazingError: the requested marker isn't visible.
    """
    if not scale > 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    base = as_bgr_image(source)
    picture = as_bgr_image(overlay).to_numpy()
    matches = _detect(base.clone().convert_color("GRAY").to_numpy(), _dictionary(dictionary))
    if marker_id is not None:
        matches = [m for m in matches if m[0] == marker_id]
    if not matches:
        raise ImazingError("No marker found" if marker_id is None else f"Marker {marker_id} not found")

    out = base.to_numpy()
    height, width = picture.shape[:2]
    source_corners = np.float32([(0, 0), (width, 0), (width, height), (0, height)])
    unit = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
    scaled = np.float32((unit - 0.5) * scale + 0.5).reshape(-1, 1, 2)
    for _, corners in matches:
        # Grow or shrink in the marker's own plane, so perspective stays right.
        plane = cv2.getPerspectiveTransform(unit, np.float32(corners))
        target = cv2.perspectiveTransform(scaled, plane).reshape(4, 2)
        matrix = cv2.getPerspectiveTransform(source_corners, target)
        size = (out.shape[1], out.shape[0])
        warped = cv2.warpPerspective(picture, matrix, size)
        mask = cv2.warpPerspective(np.full((height, width), 255, np.uint8), matrix, size,
                                   flags=cv2.INTER_NEAREST)
        out[mask > 0] = warped[mask > 0]
    return Imazing(out)


def marker_poses(source, marker_length: float, calibration, dictionary: str = "4x4_50") -> dict:
    """3D position of each marker relative to a calibrated camera.

    ``marker_length`` is the printed side length of the black square, not counting
    the white margin; translations come back in the same unit. Returns ``{id: (rvec, tvec)}``; ``tvec[2]`` is the distance along
    the viewing axis. ``calibration`` comes from ``calibrate_camera``.
    """
    image = as_bgr_image(source)
    matrix = calibration.matrix_for((image.shape[1], image.shape[0]))
    gray = image.convert_color("GRAY").to_numpy()
    half = marker_length / 2.0
    model = np.float32([(-half, half, 0), (half, half, 0), (half, -half, 0), (-half, -half, 0)])
    poses = {}
    for marker_id, corners in _detect(gray, _dictionary(dictionary)):
        ok, rvec, tvec = cv2.solvePnP(model, corners, matrix, calibration.dist_coeffs,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            poses[marker_id] = (rvec.ravel(), tvec.ravel())
    return poses
