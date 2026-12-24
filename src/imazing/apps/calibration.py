"""Camera calibration from chessboard photos, and lens-distortion removal."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import Imazing, ImazingError
from ._common import as_bgr_image


@dataclass
class CameraCalibration:
    camera_matrix: np.ndarray  # 3x3 intrinsics
    dist_coeffs: np.ndarray    # lens distortion
    image_size: tuple[int, int]  # (width, height) of the calibration photos
    error: float = float("nan")  # RMS reprojection error in pixels; below ~0.5 is good
    views: int = 0             # photos that were usable

    def __post_init__(self):
        # accept plain lists, so intrinsics from elsewhere can be typed in by hand
        self.camera_matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).ravel()
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))

    def matrix_for(self, size) -> np.ndarray:
        """The intrinsics rescaled to another resolution of the same shape."""
        sx, sy = size[0] / self.image_size[0], size[1] / self.image_size[1]
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(
                f"Calibrated at {self.image_size[0]}x{self.image_size[1]}; a {size[0]}x{size[1]} "
                "image has a different aspect ratio, so the calibration doesn't apply.")
        return np.diag([sx, sy, 1.0]) @ self.camera_matrix

    def undistort(self, source, keep_all: bool = False) -> Imazing:
        """``source`` with lens distortion removed, at the same size.

        By default the view is zoomed just enough to have no empty borders, which
        can trim the edges. ``keep_all=True`` keeps every original pixel and
        leaves black where there is none.
        """
        image = as_bgr_image(source)
        size = (image.shape[1], image.shape[0])
        matrix = self.matrix_for(size)
        new_matrix, _ = cv2.getOptimalNewCameraMatrix(
            matrix, self.dist_coeffs, size, 1 if keep_all else 0, size)
        return Imazing(cv2.undistort(image.to_numpy(), matrix, self.dist_coeffs, None, new_matrix))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({
            "camera_matrix": self.camera_matrix.tolist(), "dist_coeffs": self.dist_coeffs.tolist(),
            "image_size": list(self.image_size), "error": self.error, "views": self.views,
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CameraCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(data["camera_matrix"]), np.array(data["dist_coeffs"]),
                   tuple(data["image_size"]), data["error"], data["views"])


def find_chessboard(source, pattern_size=(9, 6)) -> np.ndarray | None:
    """Sub-pixel positions of a chessboard's inner corners, or ``None``.

    ``pattern_size`` counts inner corners (a board of 10x7 squares is ``(9, 6)``).
    """
    gray = as_bgr_image(source).convert_color("GRAY").to_numpy()
    found, corners = cv2.findChessboardCorners(gray, tuple(pattern_size))
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria).reshape(-1, 2)


def calibrate_camera(images, pattern_size=(9, 6), square_size: float = 1.0,
                     min_views: int = 5) -> CameraCalibration:
    """Calibrate a camera from photos of a printed chessboard.

    Take 10-20 sharp photos with the board at different angles and positions,
    all at the same resolution. ``square_size`` sets the unit of any distances
    measured later. Photos where the board isn't found are skipped.
    """
    columns, rows = pattern_size
    board = np.zeros((columns * rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size

    object_points, image_points, size = [], [], None
    for source in images:
        image = as_bgr_image(source)
        current = (image.shape[1], image.shape[0])
        if size is None:
            size = current
        elif current != size:
            raise ValueError(f"All photos must be the same size; got {size} and {current}.")
        corners = find_chessboard(image, pattern_size)
        if corners is not None:
            object_points.append(board)
            image_points.append(corners.astype(np.float32))

    if len(image_points) < min_views:
        raise ImazingError(
            f"The {columns}x{rows} chessboard was found in only {len(image_points)} photo(s); "
            f"need at least {min_views}.")
    error, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    return CameraCalibration(matrix, distortion.ravel(), size, float(error), len(image_points))
