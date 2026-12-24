"""Panorama, alignment, markers and calibration, against known geometry."""

import cv2
import numpy as np
import pytest

from imazing import ImazingError
from imazing.apps import (CameraCalibration, align_images, calibrate_camera, find_chessboard,
                          find_markers, find_object, generate_marker, marker_poses, overlay_on_marker,
                          stitch, visual_diff)


def _textured(width, height, seed=5):
    """Random shapes and letters: plenty of distinct corners for feature matching."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width, 3), 120, np.uint8)
    for _ in range(width * height // 1500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.rectangle(canvas, (x, y), (x + int(rng.integers(8, 40)), y + int(rng.integers(8, 40))), color, -1)
        elif kind == 1:
            cv2.circle(canvas, (x, y), int(rng.integers(4, 20)), color, -1)
        else:
            cv2.putText(canvas, chr(int(rng.integers(65, 91))), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return canvas


WARP = np.array([[0.92, -0.16, 70], [0.15, 0.90, 40], [0.0001, 0.00005, 1]])


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_align_images_undoes_a_known_warp(method):
    reference = _textured(500, 400)
    moved = cv2.warpPerspective(reference, WARP, (600, 500))
    result = align_images(moved, reference, method=method)
    assert result.image.shape == reference.shape and result.inliers >= 10
    assert cv2.absdiff(result.image.image, reference)[20:-20, 20:-20].mean() < 10
    expected = np.linalg.inv(WARP)
    assert np.allclose(result.homography / result.homography[2, 2], expected / expected[2, 2], rtol=0.05, atol=1.0)


def test_find_object_locates_a_warped_template():
    template = _textured(240, 180, seed=9)
    scene = _textured(700, 500, seed=2)
    matrix = np.array([[0.8, -0.35, 300], [0.35, 0.8, 120], [0, 0, 1]])
    mask = cv2.warpPerspective(np.full(template.shape[:2], 255, np.uint8), matrix, (700, 500))
    scene[mask > 0] = cv2.warpPerspective(template, matrix, (700, 500))[mask > 0]

    found = find_object(template, scene)
    corners = np.float32([(0, 0), (240, 0), (240, 180), (0, 180)]).reshape(-1, 1, 2)
    expected = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    assert np.linalg.norm(np.array(found.points) - expected, axis=1).max() < 5


def test_matching_unrelated_or_blank_images_gives_nothing():
    blank = np.full((200, 200, 3), 128, np.uint8)
    assert find_object(blank, _textured(300, 300)) is None
    with pytest.raises(ImazingError, match="align"):
        align_images(blank, _textured(300, 300))
    with pytest.raises(ValueError):
        align_images(blank, blank, method="surf")


def test_visual_diff_with_alignment_ignores_camera_movement():
    before = _textured(500, 400)
    after = before.copy()
    cv2.rectangle(after, (200, 150), (279, 209), (0, 0, 0), -1)
    shifted = cv2.warpAffine(after, np.float32([[1, 0, 12], [0, 1, 7]]), (500, 400))
    result = visual_diff(before, shifted, align=True, threshold=40, min_area=200)
    assert len(result.regions.boxes) == 1
    box = result.regions.boxes[0]
    assert abs(box.center[0] - 240) < 12 and abs(box.center[1] - 180) < 12


def test_stitch_rebuilds_a_wide_scene():
    scene = _textured(1000, 400)
    result = stitch([scene[:, :600], scene[:, 400:]], mode="scans")
    height, width = result.shape[:2]
    assert abs(width - 1000) < 20 and abs(height - 400) < 20


def test_stitch_reports_failure_and_bad_arguments():
    with pytest.raises(ImazingError, match="Stitching failed"):
        stitch([np.zeros((200, 200, 3), np.uint8)] * 2)
    with pytest.raises(ValueError):
        stitch([_textured(100, 100)])
    with pytest.raises(ValueError):
        stitch([_textured(100, 100)] * 2, mode="cylindrical")


# --- Markers -------------------------------------------------------------------

def _scene_with(*placements):
    canvas = np.full((400, 600, 3), 200, np.uint8)
    for marker_id, x, y in placements:
        marker = generate_marker(marker_id, size=120).image
        canvas[y:y + marker.shape[0], x:x + marker.shape[1]] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return canvas


def test_generate_and_find_markers():
    found = find_markers(_scene_with((7, 40, 60), (23, 350, 180)))
    assert [b.text for b in found.boxes] == ["7", "23"]
    assert np.allclose(found.polygons[0].points[0], (55, 75), atol=1.5)  # 120 px plus a 15 px border
    assert len(find_markers(np.full((100, 100, 3), 255, np.uint8))) == 0
    with pytest.raises(ValueError):
        generate_marker(50, dictionary="4x4_50")
    with pytest.raises(ValueError, match="dictionary"):
        generate_marker(1, dictionary="nope")
    assert generate_marker(1, dictionary="apriltag_36h11", border=False).shape == (200, 200)


def test_overlay_on_marker_covers_it():
    scene = _scene_with((7, 100, 100))
    green = np.zeros((50, 80, 3), np.uint8)
    green[:] = (0, 255, 0)
    out = overlay_on_marker(scene, green).image
    assert out[175, 175].tolist() == [0, 255, 0] and np.array_equal(out[:90], scene[:90])
    bigger = overlay_on_marker(scene, green, marker_id=7, scale=1.5).image
    assert (bigger == (0, 255, 0)).all(axis=2).sum() == pytest.approx(180 * 180, rel=0.05)
    with pytest.raises(ImazingError, match="9"):
        overlay_on_marker(scene, green, marker_id=9)


# --- Calibration and pose ------------------------------------------------------

CAMERA = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])


def _view(flat, pixels_per_unit, centre, rotation, translation):
    """``flat`` (a picture of a plane) as the pinhole camera would see it at that pose."""
    to_plane = np.array([[1 / pixels_per_unit, 0, -centre[0] / pixels_per_unit],
                         [0, 1 / pixels_per_unit, -centre[1] / pixels_per_unit], [0, 0, 1]])
    matrix, _ = cv2.Rodrigues(np.float64(rotation))
    projection = CAMERA @ np.column_stack([matrix[:, 0], matrix[:, 1], translation])
    return cv2.warpPerspective(flat, projection @ to_plane, (640, 480), borderValue=(255, 255, 255))


def _board_views():
    square = 50
    board = np.full((square * 9, square * 12, 3), 255, np.uint8)
    for row in range(7):
        for col in range(10):
            if (row + col) % 2 == 0:
                board[(row + 1) * square:(row + 2) * square, (col + 1) * square:(col + 2) * square] = 0
    poses = [((0.0, 0.0, 0.0), (0, 0, 14)), ((0.45, 0.0, 0.0), (0, 0, 15)), ((-0.4, 0.1, 0.05), (0.5, 0, 15)),
             ((0.0, 0.5, 0.0), (0, 0.3, 15)), ((0.1, -0.45, -0.1), (-0.5, 0, 15)),
             ((0.3, 0.35, 0.3), (0, 0, 16)), ((-0.3, -0.3, -0.25), (0.3, -0.3, 16))]
    return [_view(board, square, (square * 6, square * 4.5), r, t) for r, t in poses]


def test_calibration_recovers_a_known_camera(tmp_path):
    views = _board_views()
    assert find_chessboard(views[0]).shape == (54, 2)
    calibration = calibrate_camera(views + [np.zeros((480, 640, 3), np.uint8)])
    assert calibration.views == 7 and calibration.error < 0.5
    assert calibration.camera_matrix[0, 0] == pytest.approx(800, rel=0.03)
    assert calibration.camera_matrix[1, 1] == pytest.approx(800, rel=0.03)

    calibration.save(tmp_path / "camera.json")
    loaded = CameraCalibration.load(tmp_path / "camera.json")
    assert np.allclose(loaded.camera_matrix, calibration.camera_matrix) and loaded.image_size == (640, 480)
    assert loaded.undistort(views[0]).shape == (480, 640, 3)
    assert loaded.undistort(views[0], keep_all=True).shape == (480, 640, 3)
    assert loaded.matrix_for((1280, 960))[0, 0] == pytest.approx(2 * loaded.camera_matrix[0, 0])
    with pytest.raises(ValueError, match="aspect"):
        loaded.matrix_for((640, 640))


def test_calibration_needs_enough_usable_photos():
    with pytest.raises(ImazingError, match="only 0"):
        calibrate_camera([np.zeros((480, 640, 3), np.uint8)] * 6)
    with pytest.raises(ValueError, match="same size"):
        calibrate_camera([np.zeros((480, 640, 3), np.uint8), np.zeros((100, 100, 3), np.uint8)])


def test_marker_pose_measures_distance():
    marker = cv2.cvtColor(generate_marker(3, size=240).image, cv2.COLOR_GRAY2BGR)  # 30 px white margin
    photo = _view(marker, 80, (150, 150), (0.0, 0.0, 0.0), (0.2, -0.1, 12))  # a 3-unit marker, 12 away
    calibration = CameraCalibration(CAMERA, np.zeros(5), (640, 480), 0.0, 0)
    poses = marker_poses(photo, 3.0, calibration)
    assert np.allclose(poses[3][1], (0.2, -0.1, 12), atol=0.25)


def test_calibration_can_be_built_from_known_intrinsics():
    camera = CameraCalibration(CAMERA.tolist(), [0, 0, 0, 0, 0], (640, 480))
    assert camera.camera_matrix.shape == (3, 3) and camera.dist_coeffs.shape == (5,)
    assert camera.views == 0 and np.isnan(camera.error)
    assert np.allclose(camera.matrix_for((1280, 960))[:2], CAMERA[:2] * 2)
