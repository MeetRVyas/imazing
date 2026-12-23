"""Tests for Dataset, dataset statistics and format codecs (previously untested)."""

import json
import logging

import cv2
import numpy as np
import pytest

from imazing import AnnotationSet, BoundingBox, Dataset, Label, Mask, Polygon


@pytest.fixture
def image_dir(tmp_path, color_image):
    d = tmp_path / "src"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), color_image)
    cv2.imwrite(str(d / "b[1].png"), 255 - color_image)
    (d / "notes.txt").write_text("not an image")
    return d


def _annotated(image_dir):
    box = BoundingBox(10, 20, 30, 40, label="cat")
    poly = Polygon([(10, 20), (40, 20), (40, 60), (10, 60)], label="cat")
    return Dataset.from_paths(
        [str(image_dir / "a.png")], [AnnotationSet(boxes=[box], polygons=[poly])]
    )


def test_from_directory_and_extension_spelling(image_dir, tmp_path):
    assert len(Dataset.from_directory(image_dir)) == 2
    assert len(Dataset.from_directory(image_dir, extensions=["PNG"])) == 2
    with pytest.raises(FileNotFoundError):
        Dataset.from_directory(tmp_path / "missing")


def test_batches_split_dedupe_validate(image_dir):
    ds = Dataset.from_paths([str(image_dir / "a.png")] * 3 + [str(image_dir / "missing.png")])
    with pytest.raises(ValueError):
        ds.batches(0)  # validated eagerly
    assert [len(b) for b in ds.subset([0, 1, 2]).batches(2)] == [2, 1]
    assert ds.validate().num_errors == 1
    assert len(ds.drop_invalid().deduplicate()) == 1
    assert sum(len(part) for part in ds.split(seed=1)) == 4
    with pytest.raises(ValueError):
        ds.split(1.5, -0.25, -0.25)


def test_stats_counts_labels(image_dir):
    stats = _annotated(image_dir).stats()
    assert stats.num_corrupt == 0 and stats.box_count_total == 1
    assert stats.label_counts["cat"] == 2
    with pytest.raises(ValueError):
        _annotated(image_dir).stats(sample=-1)


def test_coco_round_trip_is_stable_and_uses_polygon_area(image_dir, tmp_path):
    ds = _annotated(image_dir)
    counts = []
    for i in range(3):
        out = tmp_path / f"coco{i}"
        ds.to_coco(out)
        data = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
        counts.append(len(data["annotations"]))
        ds = Dataset.from_coco(out, out / "annotations.json")
    assert counts == [1, 1, 1]
    assert data["annotations"][0]["area"] == pytest.approx(30 * 40)


def test_coco_without_copying_images_references_original_names(image_dir, tmp_path):
    out = tmp_path / "coco"
    _annotated(image_dir).to_coco(out, copy_images=False)
    data = json.loads((out / "annotations.json").read_text(encoding="utf-8"))
    assert data["images"][0]["file_name"] == "a.png"


def test_yolo_round_trip_and_unknown_labels_are_reported(image_dir, tmp_path, caplog):
    ds = _annotated(image_dir)
    ds.to_yolo(tmp_path / "y", ["cat"])
    back = Dataset.from_yolo(tmp_path / "y/images", tmp_path / "y/labels", tmp_path / "y/classes.txt")
    box = back[0].annotations.boxes[0]
    assert (box.x, box.y, box.width, box.height) == pytest.approx((10, 20, 30, 40), abs=1e-3)
    with caplog.at_level(logging.WARNING):
        ds.to_yolo(tmp_path / "y2", ["dog"])
    assert "skipped 1 box" in caplog.text


def test_yolo_segmentation_lines_and_bad_lines(image_dir, tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    (tmp_path / "classes.txt").write_text("thing\n", encoding="utf-8")
    (labels / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    ds = Dataset.from_yolo(image_dir, labels, tmp_path / "classes.txt")
    assert len(ds) == 2  # notes.txt ignored
    ann = ds[0].annotations
    assert len(ann.polygons) == 1 and ann.boxes[0].width == pytest.approx(64)
    (labels / "a.txt").write_text("0 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="a.txt:1"):
        Dataset.from_yolo(image_dir, labels, tmp_path / "classes.txt")


def test_voc_round_trip_with_non_ascii_label(tmp_path, bgra_image):
    ds = Dataset.from_paths([bgra_image], [AnnotationSet(boxes=[BoundingBox(1, 2, 3, 4, label="café 猫")])])
    ds.to_voc(tmp_path)
    back = Dataset.from_voc(tmp_path / "JPEGImages", tmp_path / "Annotations")
    assert back[0].annotations.boxes[0].label == "café 猫"
    assert "<depth>3</depth>" in (tmp_path / "Annotations/000000.xml").read_text(encoding="utf-8")


def test_image_mask_round_trip_keeps_values_and_bracket_names(image_dir, tmp_path):
    mask = np.zeros((120, 160), np.int32)
    mask[5:9, 5:9] = 300
    Dataset.from_paths([str(image_dir / "a.png")], [AnnotationSet(masks=[Mask(mask)])]) \
        .to_image_mask_folders(tmp_path / "m")
    back = Dataset.from_image_mask_folders(tmp_path / "m/images", tmp_path / "m/masks")
    assert back[0].annotations.masks[0].data.max() == 300

    masks = tmp_path / "masks"
    masks.mkdir()
    cv2.imwrite(str(masks / "b[1].png"), np.ones((120, 160), np.uint8))
    ds = Dataset.from_image_mask_folders(image_dir, masks)
    assert [len(item.annotations.masks) for item in ds] == [0, 1]


def test_class_folders_cannot_escape_output_and_never_overwrite(tmp_path, color_image):
    ds = Dataset.from_paths([color_image], [AnnotationSet(labels=[Label("../../escape")])])
    out = tmp_path / "deep" / "out"
    ds.to_class_folders(out)
    ds.to_class_folders(out)
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.jpg"))
    assert written == ["deep/out/.._.._escape/000000.jpg", "deep/out/.._.._escape/000001.jpg"]
