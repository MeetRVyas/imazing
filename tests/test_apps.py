"""Scanner, anonymizer, montage, diff, motion and video apps."""

import cv2
import numpy as np
import pytest

from imazing import AnnotationSet, BoundingBox, Imazing, ImazingError, VideoStream
from imazing.apps import (MotionDetector, anonymize, anonymize_folder, anonymize_video, compare,
                          detect_motion, find_document, find_on_screen, find_sensitive, montage,
                          order_corners, process_video, scan_document, visual_diff)

PAGE_W, PAGE_H = 420, 560

# Where the page's corners land in the photo (top-left, top-right, bottom-right, bottom-left).
POSES = {
    "straight": [(190, 60), (610, 60), (610, 620), (190, 620)],
    "perspective": [(230, 90), (590, 70), (680, 640), (140, 610)],
    "rotated": [(330, 30), (700, 290), (420, 690), (50, 430)],
}


def _page():
    page = np.full((PAGE_H, PAGE_W, 3), 235, np.uint8)
    for row in range(8):
        cv2.putText(page, "lorem ipsum dolor sit amet", (30, 80 + row * 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    page[20:40, 20:120] = (0, 0, 255)  # red mark near the top-left, to check orientation
    return page


def _photo(corners, size=(800, 720), seed=0):
    rng = np.random.default_rng(seed)
    grain = cv2.resize(rng.integers(30, 80, (90, 100), dtype=np.uint8), size)
    photo = cv2.cvtColor(grain, cv2.COLOR_GRAY2BGR)
    source = np.float32([(0, 0), (PAGE_W, 0), (PAGE_W, PAGE_H), (0, PAGE_H)])
    matrix = cv2.getPerspectiveTransform(source, np.float32(corners))
    cv2.warpPerspective(_page(), matrix, size, dst=photo, borderMode=cv2.BORDER_TRANSPARENT)
    return photo


# --- Document scanner ----------------------------------------------------------

def test_order_corners_from_any_order():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    for start in range(4):
        shuffled = square[start:] + square[:start]
        assert order_corners(shuffled[::-1]).tolist() == [list(map(float, p)) for p in square]
    assert len({tuple(p) for p in order_corners([(5, 0), (10, 5), (5, 10), (0, 5)])}) == 4
    with pytest.raises(ValueError):
        order_corners([(0, 0), (1, 1)])


@pytest.mark.parametrize("pose", ["straight", "perspective"])
def test_find_document_locates_the_corners(pose):
    found = find_document(_photo(POSES[pose]))
    error = np.linalg.norm(np.array(found.points) - np.array(POSES[pose]), axis=1)
    assert error.max() < 8


def test_find_document_handles_a_strongly_rotated_page():
    found = find_document(_photo(POSES["rotated"]))
    for corner in POSES["rotated"]:  # which corner counts as "first" is arbitrary near 45 degrees
        assert min(np.linalg.norm(np.array(found.points) - corner, axis=1)) < 8


def test_scan_document_flattens_the_page():
    result = scan_document(_photo(POSES["perspective"]), size=(PAGE_W, PAGE_H))
    assert result.shape == (PAGE_H, PAGE_W, 3)
    blue, green, red = result.image[30, 60]
    assert red > 180 and blue < 90 and green < 90  # the mark is back at the top-left
    difference = cv2.absdiff(result.image, _page())[10:-10, 10:-10]
    assert difference.mean() < 15


def test_scan_document_modes_corners_and_input_untouched():
    photo = Imazing(_photo(POSES["straight"]))
    before = photo.image.copy()
    black_white = scan_document(photo, mode="bw")
    assert black_white.color_space == "GRAY" and set(np.unique(black_white.image)) <= {0, 255}
    assert np.array_equal(photo.image, before)
    manual = scan_document(photo, corners=POSES["straight"][::-1], mode="gray")
    assert manual.shape == (560, 420)
    with pytest.raises(ValueError):
        scan_document(photo, mode="sepia")


def _tiles(size=(800, 720)):
    """A tiled floor: long straight grout lines forming many rectangles, but no sheet."""
    floor = np.full((size[1], size[0], 3), 185, np.uint8)
    for top in range(0, size[1], 230):
        for left in range(0, size[0], 260):
            cv2.rectangle(floor, (left + 8, top + 8), (left + 259, top + 229), (80, 90, 110), -1)
    return floor


def test_find_document_is_not_fooled_by_grout_lines():
    assert find_document(_tiles()) is None


def test_find_document_copes_with_a_cluttered_background():
    rng = np.random.default_rng(3)
    desk = np.full((720, 800, 3), 90, np.uint8)
    for _ in range(60):
        start = [int(v) for v in rng.integers(0, 720, 2)]
        colour = [int(v) for v in rng.integers(20, 200, 3)]
        cv2.circle(desk, start, int(rng.integers(10, 70)), colour, int(rng.integers(2, 9)))
    corners = POSES["perspective"]
    source = np.float32([(0, 0), (PAGE_W, 0), (PAGE_W, PAGE_H), (0, PAGE_H)])
    matrix = cv2.getPerspectiveTransform(source, np.float32(corners))
    cv2.warpPerspective(_page(), matrix, (800, 720), dst=desk, borderMode=cv2.BORDER_TRANSPARENT)
    found = find_document(desk)
    assert np.linalg.norm(np.array(found.points) - np.array(corners), axis=1).max() < 10


def test_scan_document_says_when_there_is_no_document():
    blank = np.full((300, 400, 3), 90, np.uint8)
    assert find_document(blank) is None
    with pytest.raises(ImazingError, match="corners"):
        scan_document(blank)


# --- Anonymizer ----------------------------------------------------------------

def _noisy(height=120, width=160, seed=1):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


def _fixed(_image):
    return [(40, 30, 40, 40)]


@pytest.mark.parametrize("method", ["pixelate", "blur", "blackout"])
def test_anonymize_changes_only_the_target(method):
    source = _noisy()
    out = anonymize(source, targets=_fixed, method=method).image
    region = (slice(30, 70), slice(40, 80))
    assert cv2.absdiff(out[region], source[region]).mean() > 30
    assert np.array_equal(out[90:], source[90:]) and np.array_equal(out[:, 100:], source[:, 100:])
    if method == "blackout":
        assert not out[region].any()


def test_anonymize_covers_the_whole_face_box(monkeypatch):
    monkeypatch.setattr(Imazing, "detect_faces", lambda self, **kw: np.array([[60, 40, 40, 40]], np.int32))
    out = anonymize(_noisy(), method="blackout").image
    assert not out[40:80, 60:100].any()  # corners included, despite the elliptical mask


def test_anonymize_validates_and_combines_targets():
    with pytest.raises(ValueError, match="method"):
        anonymize(_noisy(), targets=_fixed, method="erase")
    with pytest.raises(ValueError, match="Unknown target"):
        anonymize(_noisy(), targets="plates")
    both = find_sensitive(_noisy(), [_fixed, lambda i: AnnotationSet(boxes=[BoundingBox(0, 0, 5, 5)])])
    assert len(both.boxes) == 2


def test_anonymize_folder_keeps_structure_and_reports_failures(tmp_path):
    source, target = tmp_path / "in", tmp_path / "out"
    (source / "nested").mkdir(parents=True)
    Imazing(_noisy()).save(source / "a.png")
    Imazing(_noisy()).save(source / "nested" / "b.png")
    (source / "broken.jpg").write_bytes(b"not an image")
    results = anonymize_folder(source, target, recursive=True, targets=_fixed, method="blackout")
    assert [r.regions for r in results] == [1, 0, 1]
    assert results[1].error and not (target / "broken.jpg").exists()
    assert not Imazing(target / "nested" / "b.png").image[30:70, 40:80].any()
    assert Imazing(source / "a.png").image[30:70, 40:80].any()  # originals untouched


@pytest.mark.parametrize("output", [".", "in", "in/out"])
def test_anonymize_folder_refuses_overlapping_folders(tmp_path, output):
    (tmp_path / "in").mkdir()
    with pytest.raises(ValueError, match="separate"):
        anonymize_folder(tmp_path / "in", tmp_path / output, targets=_fixed)


def test_anonymize_folder_rejects_a_bad_target_up_front(tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(ValueError, match="Unknown target"):
        anonymize_folder(tmp_path / "in", tmp_path / "out", targets="plates")


# --- Video ---------------------------------------------------------------------

def _video(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


def _frames(path):
    with VideoStream(str(path)) as stream:
        return [frame.image for frame in stream]


def test_process_video_applies_the_function(tmp_path):
    _video(tmp_path / "in.avi", [np.full((48, 64, 3), 200, np.uint8)] * 5)
    assert process_video(tmp_path / "in.avi", tmp_path / "out.mp4", lambda f: f.resize(width=32)) == 5
    out = _frames(tmp_path / "out.mp4")
    assert len(out) == 5 and out[0].shape == (24, 32, 3)


def test_process_video_rejects_bad_use(tmp_path):
    _video(tmp_path / "in.avi", [np.zeros((48, 64, 3), np.uint8)] * 2)
    with pytest.raises(ValueError, match="differ"):
        process_video(tmp_path / "in.avi", tmp_path / "in.avi", lambda f: f)
    with pytest.raises(ImazingError, match="open"):
        process_video(tmp_path / "missing.avi", tmp_path / "out.avi", lambda f: f)
    with pytest.raises(TypeError, match="image"):
        process_video(tmp_path / "in.avi", tmp_path / "out.avi", lambda f: f.detect_faces())


def test_anonymize_video_covers_frames_the_detector_missed(tmp_path):
    white = np.full((64, 96, 3), 255, np.uint8)
    _video(tmp_path / "in.avi", [white] * 12)
    calls = iter(range(12))

    def flickering(_image):  # finds the "face" in frames 4 and 6 only
        return [(20, 20, 24, 24)] if next(calls) in (4, 6) else []

    stats = anonymize_video(tmp_path / "in.avi", tmp_path / "out.avi", targets=flickering,
                            method="blackout", hold=2)
    assert stats == {"frames": 12, "frames_with_detections": 2, "frames_covered": 7}
    covered = [frame[32, 32].mean() < 60 for frame in _frames(tmp_path / "out.avi")]
    assert covered == [False] * 2 + [True] * 7 + [False] * 3


def _moving_square():
    background = np.full((120, 200, 3), 60, np.uint8)
    frames = []
    for index in range(60):
        frame = background.copy()
        if 30 <= index < 45:
            x = 10 + (index - 30) * 11
            cv2.rectangle(frame, (x, 40), (x + 30, 70), (240, 240, 240), -1)
        frames.append(frame)
    return frames


def test_motion_detector_boxes_the_moving_object():
    detector = MotionDetector(min_area=200)
    results = [detector.update(frame) for frame in _moving_square()]
    assert not any(results[:30])
    box = results[35].boxes[0]
    assert box.label == "motion" and box.iou(BoundingBox(65, 40, 31, 31)) > 0.5


def test_detect_motion_returns_timed_events(tmp_path):
    _video(tmp_path / "in.avi", _moving_square())
    events = detect_motion(tmp_path / "in.avi", tmp_path / "out.avi", min_area=200)
    assert len(events) == 1
    assert 30 <= events[0].start_frame <= 32 and 44 <= events[0].end_frame <= 50
    assert events[0].start_time == pytest.approx(events[0].start_frame / 10)
    assert len(_frames(tmp_path / "out.avi")) == 60


# --- Montage, diff, screen -----------------------------------------------------

def test_montage_grid_size_and_mixed_inputs():
    images = [_noisy(), _noisy(60, 160), np.zeros((50, 50), np.uint8), np.zeros((10, 10, 4), np.uint8),
              Imazing(_noisy()).convert_color("HSV")]
    sheet = montage(images, cols=3, cell_size=(80, 60), padding=10)
    assert sheet.shape == (2 * 60 + 3 * 10, 3 * 80 + 4 * 10, 3)
    assert sheet.image[0, 0].tolist() == [30, 30, 30]
    with pytest.raises(ValueError):
        montage([])
    with pytest.raises(ValueError):
        montage(images, labels=["one"])


def test_compare_places_two_images_side_by_side():
    sheet = compare(np.zeros((100, 120, 3), np.uint8), np.full((100, 120, 3), 255, np.uint8))
    height, width = sheet.shape[:2]
    assert width == 2 * 120 + 3 * 8 and height == 100 + 24 + 2 * 8
    assert sheet.image[60, 60].tolist() == [0, 0, 0] and sheet.image[60, 190].tolist() == [255, 255, 255]


def test_visual_diff_boxes_each_change():
    before = np.full((200, 300, 3), 200, np.uint8)
    after = before.copy()
    cv2.rectangle(after, (20, 30), (59, 49), (0, 0, 0), -1)
    cv2.rectangle(after, (200, 100), (279, 179), (255, 0, 0), -1)
    after[5, 5] = 0  # a single pixel, below min_area
    result = visual_diff(before, after)
    assert [b.as_tuple() for b in result.regions.boxes] == [(200, 100, 80, 80), (20, 30, 40, 20)]
    assert result.changed_fraction == pytest.approx((40 * 20 + 80 * 80 + 1) / 60000)
    assert not result.identical and visual_diff(before, before).identical
    with pytest.raises(ValueError, match="differ in size"):
        visual_diff(before, before[:100])
    assert visual_diff(before, cv2.resize(before, (150, 100)), resize=True).identical


def test_find_on_screen_offsets_by_region(monkeypatch):
    screen = _noisy()
    monkeypatch.setattr(Imazing, "capture_screen", classmethod(lambda cls, region=None: cls(screen)))
    found = find_on_screen(screen[50:80, 60:100], region=(1000, 500, 160, 120))
    assert [b.as_tuple() for b in found.boxes] == [(1060, 550, 40, 30)]
