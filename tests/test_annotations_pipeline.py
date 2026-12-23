"""Tests for annotations / AnnotatedImage / pipeline (previously untested)."""

import copy
import pickle

import numpy as np
import pytest

from imazing import (
    AnnotatedImage, AnnotationSet, BoundingBox, Choice, Compose, Imazing, Keypoints, Label,
    Mask, OneOf, Polygon, RandInt, Transform, Uniform,
)


def _marked_pair(size=(20, 30)):
    """Image with a bright block, plus a mask and box covering exactly that block."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[2:7, 3:11] = 255
    mask = np.zeros((h, w), np.uint8)
    mask[2:7, 3:11] = 1
    return AnnotatedImage(img, AnnotationSet(boxes=[BoundingBox(3, 2, 8, 5)], masks=[Mask(mask)]))


def _extent(binary):
    ys, xs = np.nonzero(binary)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1  # continuous x0, y0, x1, y1


def _assert_in_sync(ai):
    pixels = ai.image.image[:, :, 0] > 127
    mask = ai.annotations.masks[0].data > 0
    assert np.array_equal(pixels, mask), "mask no longer lines up with the image"
    box = ai.annotations.boxes[0]
    assert (box.x, box.y, box.x2, box.y2) == pytest.approx(_extent(pixels), abs=1e-6)


@pytest.mark.parametrize("op", [
    lambda a: a.flip(horizontal=True),
    lambda a: a.flip(horizontal=False, vertical=True),
    lambda a: a.flip(horizontal=True, vertical=True),
    lambda a: a.flip(horizontal=False, vertical=False),
    lambda a: a.crop(1, 1, 20, 15),
    lambda a: a.crop(-4, -4, 100, 100),
    lambda a: a.pad(2, 3, 4, 5),
    lambda a: a.rotate(180),
    lambda a: a.rotate(90, expand=True),
])
def test_exact_geometry_ops_keep_image_mask_and_box_in_sync(op):
    ai = _marked_pair()
    op(ai)
    _assert_in_sync(ai)


def test_warp_perspective_accepts_lists_and_moves_annotations():
    ai = _marked_pair()
    corners = [[0, 0], [29, 0], [0, 19], [29, 19]]
    ai.warp_perspective(corners, corners, (30, 20))
    _assert_in_sync(ai)


@pytest.mark.parametrize("seed", range(12))
def test_augment_random_is_reproducible_and_keeps_shapes_consistent(seed):
    a, b = _marked_pair(), _marked_pair()
    np.random.seed(0)
    a.augment_random(rng=seed)
    np.random.seed(0)
    b.augment_random(rng=seed)
    assert np.array_equal(a.image.image, b.image.image)
    assert a.annotations.masks[0].data.shape == a.image.image.shape[:2]


def test_instance_id_masks_are_not_truncated():
    mask = np.zeros((10, 10), np.int32)
    mask[2:5, 2:5] = 70000
    ai = AnnotatedImage(np.zeros((10, 10, 3), np.uint8), AnnotationSet(masks=[Mask(mask)]))
    ai.flip()
    assert ai.annotations.masks[0].data.max() == 70000
    assert ai.annotations.masks[0].data.dtype == np.int32


def test_keypoints_leaving_the_frame_are_marked_invisible():
    ai = AnnotatedImage(np.zeros((20, 20, 3), np.uint8),
                        AnnotationSet(keypoints=[Keypoints([(2, 2, 2), (15, 15, 2)])]))
    ai.crop(0, 0, 10, 10)
    assert [p[2] for p in ai.annotations.keypoints[0].points] == [2, 0]


@pytest.mark.parametrize("clone", [copy.deepcopy, copy.copy, lambda o: pickle.loads(pickle.dumps(o))])
def test_copy_and_pickle_preserve_types(clone, color_image):
    assert isinstance(clone(Imazing(color_image)), Imazing)
    assert isinstance(clone(_marked_pair()), AnnotatedImage)


def test_annotation_primitives():
    triangle = Polygon([(0, 0), (10, 0), (0, 10)], label="t", score=0.5)
    assert triangle.area == 50
    assert triangle.bounding_box().score == 0.5
    with pytest.raises(ValueError):
        BoundingBox(0, 0, float("nan"), 1)
    with pytest.raises(ValueError):
        Polygon([]).bounding_box()
    aset = AnnotationSet().add(Label("cat")).add(triangle)
    assert not aset.is_empty()


# --- pipeline ------------------------------------------------------------------

def test_non_image_return_values_do_not_break_a_pipeline(tmp_path, color_image):
    pipeline = Compose([
        Transform("save", path=str(tmp_path / "a.png")),
        Transform("detect_faces"),
        Transform("resize", width=40),
    ])
    out = pipeline(Imazing(color_image))
    assert isinstance(out, Imazing) and out.shape[1] == 40


def test_seeded_pipeline_is_reproducible(color_image):
    def build():
        return Compose([
            Transform("rotate", angle=Uniform(-20, 20)),
            OneOf([Transform("flip"), Transform("invert")], weights=[1, 1]),
            Transform("crop", x=RandInt(0, 5), y=Choice([0, 1]), w=50, h=50),
        ], seed=7)
    assert np.array_equal(build()(Imazing(color_image)).image, build()(Imazing(color_image)).image)


@pytest.mark.parametrize("bad", [
    lambda: OneOf([Transform("invert")], weights=[0]),
    lambda: OneOf([Transform("invert")], weights=[-1]),
    lambda: RandInt(5, 1),
    lambda: Choice([]),
    lambda: Transform("invert", p=2),
])
def test_invalid_pipeline_arguments_fail_fast(bad):
    with pytest.raises(ValueError):
        bad()


def test_transform_repr_has_no_dangling_comma():
    assert repr(Transform("invert")) == "Transform('invert', p=1.0)"
