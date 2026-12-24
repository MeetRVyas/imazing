"""The shared pieces: EXIF orientation, box maths, draw(), and the find_* results."""

import importlib.util
import io
import json
import shutil

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from imazing import (AnnotatedImage, AnnotationSet, BoundingBox, Dataset, Imazing, Keypoints,
                     Label, Mask, Polygon, non_max_suppression)

requires_ocr = pytest.mark.skipif(
    importlib.util.find_spec("pytesseract") is None or shutil.which("tesseract") is None,
    reason="tesseract is not installed",
)
requires_qr = pytest.mark.skipif(
    importlib.util.find_spec("pyzbar") is None or importlib.util.find_spec("qrcode") is None,
    reason="pyzbar/qrcode are not installed",
)


def _scene():
    """A black 200x300 image with two white rectangles of different sizes."""
    image = np.zeros((200, 300, 3), np.uint8)
    cv2.rectangle(image, (20, 30), (99, 89), (255, 255, 255), -1)
    cv2.rectangle(image, (180, 100), (219, 139), (255, 255, 255), -1)
    return image


def _with_orientation(orientation, fmt="JPEG"):
    pixels = np.zeros((40, 80, 3), np.uint8)
    pixels[:10, :20] = (255, 0, 0)  # an off-centre mark, so every orientation differs
    pixels[30:, :40] = (0, 255, 0)
    exif = Image.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, fmt, exif=exif, quality=100)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_matches_pillow(orientation, fmt):
    data = _with_orientation(orientation, fmt)
    expected = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))[:, :, ::-1]
    actual = Imazing(data).image
    assert actual.shape == expected.shape
    assert np.abs(actual.astype(int) - expected.astype(int)).mean() < 3  # two JPEG decoders


def test_apply_exif_false_keeps_stored_pixels(tmp_path):
    path = tmp_path / "phone.jpg"
    path.write_bytes(_with_orientation(6))
    assert Imazing(path).shape[:2] == (80, 40)
    assert Imazing(path, apply_exif=False).shape[:2] == (40, 80)
    assert Imazing().load(path, apply_exif=False).shape[:2] == (40, 80)


def test_box_iou_and_nms():
    a = BoundingBox(0, 0, 10, 10, score=0.9)
    b = BoundingBox(5, 0, 10, 10, score=0.8)
    far = BoundingBox(50, 50, 10, 10, score=0.1)
    assert a.iou(a) == 1.0
    assert a.iou(b) == pytest.approx(50 / 150)
    assert a.iou(far) == 0.0
    assert non_max_suppression([b, a, far], 0.3) == [a, far]
    assert non_max_suppression([b, a, far], 0.5) == [a, b, far]
    with pytest.raises(ValueError):
        non_max_suppression([a], 2)


def test_annotation_set_behaves_like_a_collection():
    assert not AnnotationSet() and len(AnnotationSet()) == 0
    found = AnnotationSet(boxes=[BoundingBox(0, 0, 1, 1)], labels=[Label("x")])
    assert len(found) == 2 and bool(found)
    assert list(found) == [found.boxes[0], found.labels[0]]


def test_text_survives_clip_and_geometry():
    box = BoundingBox(-5, 2, 20, 10, label="text", score=0.5, text="hello")
    assert box.clip(100, 100).text == "hello"
    pair = AnnotatedImage(np.zeros((50, 50, 3), np.uint8), AnnotationSet(boxes=[box]))
    moved = pair.flip().resize(width=100).annotations.boxes[0]
    assert (moved.text, moved.label, moved.score) == ("hello", "text", 0.5)


def test_draw_renders_every_annotation_kind():
    mask = np.zeros((100, 120), np.uint8)
    mask[60:90, 10:40] = 1
    annotations = AnnotationSet(
        boxes=[BoundingBox(50, 20, 30, 30, label="a", score=0.5)],
        polygons=[Polygon([(90, 60), (110, 90), (80, 90)], label="b")],
        keypoints=[Keypoints([(5, 50, 1), (15, 50, 0)])],
        masks=[Mask(mask, label="c")],
        labels=[Label("scene", 0.9)],
    )
    image = Imazing(np.zeros((100, 120, 3), np.uint8)).draw(annotations, color=(10, 200, 30), labels=False)
    assert image.image[20, 60].any()        # box edge
    assert image.image[90, 95].any()        # polygon edge
    assert image.image[50, 5].any()         # visible keypoint
    assert not image.image[50, 15].any()    # hidden keypoint
    assert image.image[75, 25].tolist() == [4, 80, 12]  # 40% mask tint
    captioned = Imazing(np.zeros((100, 120, 3), np.uint8)).draw(annotations)
    assert captioned.image[:16, :40].any()  # the image-level label


@pytest.mark.parametrize("shape", [(60, 60), (60, 60, 3), (60, 60, 4)])
def test_draw_works_on_gray_colour_and_alpha(shape):
    image = Imazing(np.zeros(shape, np.uint8))
    image.draw(BoundingBox(10, 30, 20, 20, label="x", text="caption"))
    assert image.shape == shape and image.image.any()


def test_draw_nothing_and_bad_input():
    image = Imazing(_scene())
    assert np.array_equal(image.clone().draw(AnnotationSet()).image, image.image)
    with pytest.raises(TypeError):
        image.clone().draw([(1, 2, 3, 4)])
    with pytest.raises(ValueError, match="Mask shape"):
        image.clone().draw(Mask(np.ones((3, 3))))


def test_annotated_image_draws_its_own_annotations():
    pair = AnnotatedImage(np.zeros((40, 40, 3), np.uint8), AnnotationSet(boxes=[BoundingBox(5, 5, 20, 20)]))
    assert pair.draw(labels=False) is pair
    assert pair.image.image[5, 10].any()


def test_region_accepts_annotation_sets_and_polygons():
    found = AnnotationSet(polygons=[Polygon([(20, 30), (100, 30), (100, 90), (20, 90)])])
    for region in (found, found.polygons[0], found.polygons):
        out = Imazing(_scene()).invert(region=region).image
        assert not out[60, 60].any() and out[120, 200].all()
    assert np.array_equal(Imazing(_scene()).invert(region=AnnotationSet()).image, _scene())


def test_find_contours_pairs_box_and_polygon_for_coco(tmp_path):
    found = Imazing(_scene()).find_contours()
    assert len(found.boxes) == len(found.polygons) == 2
    assert sorted((b.x, b.y) for b in found.boxes) == [(20, 30), (180, 100)]
    Dataset.from_paths([_scene()], [found]).to_coco(tmp_path)
    assert len(json.loads((tmp_path / "annotations.json").read_text())["annotations"]) == 2


def test_find_color_orders_by_size_and_pairs_for_coco(tmp_path):
    image = np.zeros((100, 200, 3), np.uint8)
    cv2.rectangle(image, (10, 10), (29, 29), (0, 0, 255), -1)
    cv2.rectangle(image, (100, 20), (179, 79), (0, 0, 255), -1)
    found = Imazing(image).find_color("red")
    assert [(b.x, b.y, b.label) for b in found.boxes] == [(100, 20, "red"), (10, 10, "red")]
    assert len(Imazing(image).find_color("blue")) == 0
    Dataset.from_paths([image], [found]).to_coco(tmp_path)
    assert len(json.loads((tmp_path / "annotations.json").read_text())["annotations"]) == 2


def test_find_template_returns_sized_scored_boxes_at_any_scale():
    rng = np.random.default_rng(0)
    patch = cv2.resize(rng.integers(0, 256, (8, 8), dtype=np.uint8), (40, 40), interpolation=cv2.INTER_NEAREST)
    scene = np.full((200, 300), 128, np.uint8)
    scene[20:60, 30:70] = patch
    scene[100:160, 150:210] = cv2.resize(patch, (60, 60), interpolation=cv2.INTER_LINEAR)

    single = Imazing(scene).find_template(patch)
    assert [b.as_tuple() for b in single.boxes] == [(30, 20, 40, 40)]
    both = Imazing(scene).find_template(patch, scales=(1.0, 1.5))
    assert sorted(b.as_tuple() for b in both.boxes) == [(30, 20, 40, 40), (150, 100, 60, 60)]
    assert all(0.8 <= b.score <= 1.0 for b in both.boxes)
    with pytest.raises(ValueError, match="flat"):
        Imazing(scene).find_template(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="fit"):
        Imazing(scene).find_template(patch, scales=(20,))


def test_find_faces_wraps_detect_faces(monkeypatch):
    monkeypatch.setattr(Imazing, "detect_faces", lambda self, **kw: np.array([[1, 2, 3, 4]], np.int32))
    found = Imazing(_scene()).find_faces()
    assert found.boxes == [BoundingBox(1, 2, 3, 4, label="face")]
    assert type(found.boxes[0].x) is int


@requires_qr
def test_find_codes_reports_payload_and_position():
    import qrcode

    code = np.array(qrcode.make("https://example.com/x").convert("RGB"))[:, :, ::-1]
    found = Imazing(np.ascontiguousarray(code)).find_codes()
    assert [(b.label, b.text) for b in found.boxes] == [("qrcode", "https://example.com/x")]


@requires_ocr
def test_find_text_returns_one_box_per_word():
    page = Imazing(np.full((200, 700, 3), 255, np.uint8))
    page.draw_text("HELLO WORLD", 40, 120, size=2.5, color=(0, 0, 0), thickness=5)
    found = page.find_text()
    assert [b.text.upper() for b in found.boxes] == ["HELLO", "WORLD"]
    assert found.boxes[0].x < found.boxes[1].x and found.boxes[0].label == "text"
