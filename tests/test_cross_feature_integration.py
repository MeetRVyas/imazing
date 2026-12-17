"""Cross-feature regression tests for the Demo 1 + Demo 2 integration.

These tests intentionally exercise combinations of the two change sets rather
than repeat their unit tests:

* tuned face detections -> region-aware pixelation;
* configurable noise -> region-aware filtering;
* corrected brightness clipping/alpha handling -> regional filtering;
* AnnotatedImage copy/deepcopy -> delegated regional operations;
* Path loading/parent-directory creation -> region operation -> save;
* corrected color-space bookkeeping -> subsequent analysis.

Copy this file into the repository's tests/ directory. It uses no optional
extras (Tesseract, ZBar, PyAutoGUI, Pillow, or scikit-image).
"""

from __future__ import annotations

import copy

import cv2
import numpy as np

from imazing import AnnotatedImage, AnnotationSet, BoundingBox, Imazing
import imazing.features as features


def _texture(height: int = 80, width: int = 100) -> np.ndarray:
    """Small deterministic BGR image with enough variation for pixelation."""
    rng = np.random.default_rng(20261217)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _outside_mask(height: int, width: int, rect: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect
    mask = np.ones((height, width), dtype=bool)
    mask[y : y + h, x : x + w] = False
    return mask


class _FixedCascade:
    """Deterministic stand-in for OpenCV's cascade classifier."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def detectMultiScale(
        self,
        image: np.ndarray,
        *,
        scaleFactor: float,
        minNeighbors: int,
        **kwargs,
    ) -> np.ndarray:
        self.calls.append(
            {
                "image_shape": image.shape,
                "scaleFactor": scaleFactor,
                "minNeighbors": minNeighbors,
                **kwargs,
            }
        )
        return np.asarray([[25, 20, 30, 28]], dtype=np.int32)


def test_tuned_face_detections_feed_region_pixelation(monkeypatch):
    """Demo 1's N-by-4 detections should plug straight into region= after tuning."""
    cascade = _FixedCascade()
    monkeypatch.setattr(features, "_load_cascade", lambda cascade_path=None: cascade)

    source = _texture()
    image = Imazing(source)
    faces = image.detect_faces(
        scale_factor=1.2,
        min_neighbors=6,
        min_size=(18, 18),
        max_size=(64, 64),
    )

    assert faces.dtype == np.int32
    assert faces.shape == (1, 4)
    assert tuple(faces[0]) == (25, 20, 30, 28)
    assert cascade.calls[0]["scaleFactor"] == 1.2
    assert cascade.calls[0]["minNeighbors"] == 6
    assert cascade.calls[0]["minSize"] == (18, 18)
    assert cascade.calls[0]["maxSize"] == (64, 64)

    # expand=0.2 grows the detector box to x=19..61, y=14..54.
    expanded_rect = (19, 14, 42, 40)
    result = image.clone().pixelate(
        blocks=5,
        region=faces,
        shape="ellipse",
        feather=0.15,
        expand=0.2,
    )

    assert result is not image
    assert result.image.shape == source.shape
    assert np.array_equal(
        result.image[_outside_mask(80, 100, expanded_rect)],
        source[_outside_mask(80, 100, expanded_rect)],
    )
    assert np.any(result.image != source)


def test_configurable_gaussian_noise_composes_with_region_filtering(monkeypatch):
    """Demo 2's amount parameter must survive Demo 1's @regional decorator."""
    source = np.full((64, 64, 3), 128, dtype=np.uint8)
    np.random.seed(12345)

    result = Imazing(source).add_noise(
        "gaussian",
        amount=0.04,
        region=(16, 16, 32, 32),
    )

    outside = _outside_mask(64, 64, (16, 16, 32, 32))
    inside = ~outside
    assert np.array_equal(result.image[outside], source[outside])
    assert np.any(result.image[inside] != source[inside])
    assert result.image.shape == source.shape
    assert result.image.dtype == source.dtype


def test_saturating_brightness_and_alpha_preservation_work_inside_a_region():
    """Demo 2's corrected math must work through Demo 1's regional wrapper."""
    source = np.zeros((40, 40, 4), dtype=np.uint8)
    source[:, :, :3] = 10
    source[:, :, 3] = np.arange(40, dtype=np.uint8)[None, :]

    result = Imazing(source).adjust_brightness_contrast(
        alpha=1.0,
        beta=-100,
        region=(10, 10, 20, 20),
    )

    region = np.zeros((40, 40), dtype=bool)
    region[10:30, 10:30] = True

    # Negative values saturate at zero; they must not bounce back to positive.
    assert np.all(result.image[10:30, 10:30, :3] == 0)
    # Pixels outside the selected rectangle are untouched.
    assert np.array_equal(result.image[~region, :3], source[~region, :3])
    # The alpha channel is preserved both inside and outside the region.
    assert np.array_equal(result.image[:, :, 3], source[:, :, 3])


def test_deepcopied_annotated_image_supports_region_pixelation():
    """Demo 2's AnnotatedImage deepcopy fix must coexist with Demo 1 delegation."""
    source = _texture()
    annotations = AnnotationSet(
        boxes=[BoundingBox(20, 16, 36, 34, label="face")]
    )
    original = AnnotatedImage(Imazing(source), annotations)
    duplicate = copy.deepcopy(original)

    assert isinstance(duplicate, AnnotatedImage)
    assert duplicate is not original
    assert duplicate.annotations.boxes[0] is not original.annotations.boxes[0]

    returned = duplicate.pixelate(
        blocks=5,
        region=duplicate.annotations.boxes,
        shape="ellipse",
        feather=0.2,
        expand=0.1,
    )

    assert returned is duplicate
    assert np.array_equal(original.image.image, source)
    assert np.any(duplicate.image.image != source)
    assert duplicate.annotations.boxes[0].label == "face"
    assert duplicate.image.metadata["width"] == source.shape[1]
    assert duplicate.image.metadata["height"] == source.shape[0]


def test_path_load_region_operation_and_nested_save_work_together(tmp_path):
    """Demo 2's Path I/O and mkdir behavior should work with Demo 1's regions."""
    source = _texture()
    source_path = tmp_path / "input.png"
    assert cv2.imwrite(str(source_path), source)

    image = Imazing(source_path)
    image.pixelate(
        blocks=4,
        region=BoundingBox(18, 14, 42, 40, label="subject"),
        shape="ellipse",
        feather=0.1,
    )

    destination = tmp_path / "nested" / "results" / "pixelated.png"
    image.save(destination)

    assert destination.is_file()
    reloaded = Imazing(destination)
    assert reloaded.shape == source.shape
    assert reloaded.metadata["width"] == source.shape[1]
    assert reloaded.metadata["height"] == source.shape[0]


def test_single_channel_outputs_keep_metadata_consistent_for_followup_analysis():
    """Demo 2's color-space fixes should allow normal analysis chaining."""
    image = Imazing(_texture()).convert_color("HSV")

    edges = image.clone().detect_edges(method="sobel")
    assert edges.image.ndim == 2
    assert edges.color_space == "GRAY"
    assert edges.metadata["channels"] == 1
    assert isinstance(edges.compute_hash(), int)
    assert isinstance(edges.detect_contours(), list)

    thresholded = image.clone().segment_threshold(type="otsu")
    assert thresholded.image.ndim == 2
    assert thresholded.color_space == "GRAY"
    assert thresholded.metadata["channels"] == 1
    assert isinstance(thresholded.detect_contours(), list)
