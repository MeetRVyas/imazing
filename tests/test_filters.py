import numpy as np
import pytest

from imazing import Imazing


class TestBlur:
    @pytest.mark.parametrize("method", ["gaussian", "median", "box", "bilateral"])
    def test_all_methods_run_without_error(self, color_image, method):
        im = Imazing(color_image).blur(method=method, ksize=5)
        assert im.image.shape == color_image.shape

    def test_even_ksize_is_handled(self, color_image):
        """ksize must be odd for most OpenCV blur kernels; the method bumps
        it up by one internally rather than crashing."""
        im = Imazing(color_image).blur(method="gaussian", ksize=4)
        assert im.image.shape == color_image.shape

    def test_bilateral_on_bgra_does_not_crash_and_preserves_alpha(self, bgra_image):
        """Regression test: cv2.bilateralFilter only supports 1- or
        3-channel images and raises on 4-channel input directly."""
        original_alpha = bgra_image[:, :, 3].copy()
        im = Imazing(bgra_image).blur(method="bilateral")
        assert im.image.shape == bgra_image.shape
        assert np.array_equal(im.image[:, :, 3], original_alpha)


class TestSharpen:
    def test_sharpen_runs(self, color_image):
        im = Imazing(color_image).sharpen()
        assert im.image.shape == color_image.shape


class TestDetectEdges:
    def test_canny(self, color_image):
        im = Imazing(color_image).detect_edges(method="canny")
        assert im.image is not None

    def test_sobel(self, color_image):
        im = Imazing(color_image).detect_edges(method="sobel")
        assert im.image is not None

    def test_sobel_on_grayscale(self, gray_image):
        im = Imazing(gray_image).detect_edges(method="sobel")
        assert im.image is not None


class TestMorphological:
    @pytest.mark.parametrize("op", ["erode", "dilate", "open", "close"])
    def test_all_ops_run_without_error(self, color_image, op):
        im = Imazing(color_image).morphological(op=op)
        assert im.image.shape == color_image.shape


class TestDenoise:
    def test_denoise_color(self, color_image):
        im = Imazing(color_image).denoise(strength=5)
        assert im.image.shape == color_image.shape

    def test_denoise_grayscale(self, gray_image):
        im = Imazing(gray_image).denoise(strength=5)
        assert im.image.shape == gray_image.shape

    def test_denoise_bgra_does_not_crash_and_preserves_alpha(self, bgra_image):
        """Regression test: fastNlMeansDenoisingColored requires exactly
        3 channels and raises on 4-channel input directly."""
        original_alpha = bgra_image[:, :, 3].copy()
        im = Imazing(bgra_image).denoise(strength=5)
        assert im.image.shape == bgra_image.shape
        assert np.array_equal(im.image[:, :, 3], original_alpha)


class TestSegmentThreshold:
    @pytest.mark.parametrize("thresh_type", ["otsu", "adaptive"])
    def test_all_types_run_without_error(self, color_image, thresh_type):
        im = Imazing(color_image).segment_threshold(type=thresh_type)
        assert im.image is not None

    def test_runs_on_an_already_hsv_image(self, color_image):
        """Regression test: segment_threshold used to assume any 3-channel
        image was BGR; it should now convert from the image's actual
        current color space instead."""
        im = Imazing(color_image).convert_color("HSV").segment_threshold()
        assert im.image.ndim == 2

    def test_runs_on_bgra_image(self, bgra_image):
        im = Imazing(bgra_image).segment_threshold()
        assert im.image.ndim == 2


class TestRemoveBackgroundGrabcut:
    def test_runs_without_error(self, color_image):
        h, w = color_image.shape[:2]
        im = Imazing(color_image).remove_background_grabcut((5, 5, w - 10, h - 10))
        assert im.image.shape == color_image.shape


class TestAddNoise:
    def test_gaussian_on_color_image(self, color_image):
        im = Imazing(color_image).add_noise("gaussian")
        assert im.image.shape == color_image.shape

    def test_gaussian_on_grayscale_image_does_not_crash(self, gray_image):
        """Regression test for the confirmed bug: add_noise('gaussian') used
        to assume 3 channels and raise ValueError on grayscale input."""
        im = Imazing(gray_image).add_noise("gaussian")
        assert im.image.shape == gray_image.shape

    def test_salt_pepper_on_color_image(self, color_image):
        im = Imazing(color_image).add_noise("salt_pepper")
        assert im.image.shape == color_image.shape

    def test_salt_pepper_on_grayscale_image(self, gray_image):
        im = Imazing(gray_image).add_noise("salt_pepper")
        assert im.image.shape == gray_image.shape

    def test_salt_pepper_actually_introduces_extreme_values(self, color_image):
        """Sanity check the vectorized rewrite still does what it's supposed
        to: introduce a mix of 0s and 255s."""
        im = Imazing(color_image.copy()).add_noise("salt_pepper")
        assert (im.image == 0).any() or (im.image == 255).any()


# --------------------------------------------------------------------------- #
#  region= / shape= / feather= / expand=  and  pixelate()
# --------------------------------------------------------------------------- #
def _noise(shape=(80, 100, 3), seed=0):
    """Random pixels, so any filter visibly changes whatever area it touches."""
    return np.random.RandomState(seed).randint(0, 256, shape, dtype=np.uint8)


def _outside(shape, x, y, w, h):
    """Boolean mask that is True everywhere except the (x, y, w, h) box."""
    m = np.ones(shape[:2], dtype=bool)
    m[y:y + h, x:x + w] = False
    return m


# Every method that accepts region=, with arguments that make it change the pixels.
REGIONAL_OPS = [
    ("blur", {"ksize": 9}),
    ("blur", {"method": "median", "ksize": 9}),
    ("blur", {"method": "box", "ksize": 9}),
    ("blur", {"method": "bilateral"}),
    ("sharpen", {}),
    ("morphological", {"op": "dilate"}),
    ("denoise", {"strength": 20}),
    ("add_noise", {"noise_type": "gaussian"}),
    ("add_noise", {"noise_type": "salt_pepper"}),
    ("pixelate", {"blocks": 3}),
    ("adjust_brightness_contrast", {"alpha": 1.5, "beta": 20}),
    ("invert", {}),
    ("histogram_equalization", {}),
]

REGIONAL_IDS = [f"{n}-" + "-".join(str(v) for v in k.values()) if k else n for n, k in REGIONAL_OPS]


def _as_color_space(kind, bgr):
    import cv2

    return {
        "bgr": bgr,
        "gray": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        "bgra": cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA),
    }[kind]


class TestRegion:
    def test_rect_region_changes_only_pixels_inside(self):
        img = _noise()
        out = Imazing(img).blur("gaussian", 15, region=(20, 10, 40, 30)).to_numpy()
        outside = _outside(img.shape, 20, 10, 40, 30)
        assert np.array_equal(out[outside], img[outside])
        assert not np.array_equal(out[~outside], img[~outside])

    def test_region_result_equals_filtering_the_crop(self):
        """The effect only ever sees pixels inside the region."""
        import cv2

        img = _noise()
        out = Imazing(img).blur("gaussian", 9, region=(20, 10, 40, 30)).to_numpy()
        assert np.array_equal(out[10:40, 20:60], cv2.GaussianBlur(img[10:40, 20:60], (9, 9), 0))

    def test_without_region_behaviour_is_unchanged(self):
        import cv2

        img = _noise()
        assert np.array_equal(Imazing(img).blur("gaussian", 9).to_numpy(), cv2.GaussianBlur(img, (9, 9), 0))

    def test_ellipse_leaves_the_corners_of_its_box_untouched(self):
        img = _noise()
        out = Imazing(img).invert(region=(20, 10, 40, 30), shape="ellipse").to_numpy()
        assert np.array_equal(out[10, 20], img[10, 20])          # top-left corner of the box
        assert np.array_equal(out[25, 40], 255 - img[25, 40])    # centre is inverted

    def test_feather_produces_partially_blended_edge_pixels(self):
        img = _noise()
        out = Imazing(img).invert(region=(20, 10, 40, 30), shape="ellipse", feather=0.5).to_numpy()
        untouched = out == img
        fully_inverted = out == 255 - img
        assert (~untouched & ~fully_inverted).any()

    def test_feathered_rect_fades_towards_its_border(self):
        img = np.zeros((40, 40), dtype=np.uint8)
        out = Imazing(img).invert(region=(0, 0, 40, 40), feather=1.0).to_numpy()
        assert out[0, 0] < out[10, 10] < out[20, 20] <= 255      # strength rises towards the centre

    def test_expand_grows_the_region_on_every_side(self):
        img = _noise()
        out = Imazing(img).invert(region=(30, 20, 20, 20), expand=0.5).to_numpy()
        assert np.array_equal(out[10:50, 20:60], 255 - img[10:50, 20:60])
        outside = _outside(img.shape, 20, 10, 40, 40)
        assert np.array_equal(out[outside], img[outside])

    def test_region_is_clipped_to_the_image(self):
        img = _noise()
        out = Imazing(img).invert(region=(-20, -20, 50, 50)).to_numpy()
        assert np.array_equal(out[:30, :30], 255 - img[:30, :30])
        Imazing(img).invert(region=(90, 70, 500, 500))           # overhangs the corner: no error
        assert np.array_equal(Imazing(img).invert(region=(500, 500, 10, 10)).to_numpy(), img)  # fully outside

    def test_several_regions_from_an_n_by_4_array(self):
        img = _noise()
        boxes = np.array([[5, 5, 20, 20], [60, 40, 30, 30]])
        out = Imazing(img).invert(region=boxes).to_numpy()
        assert np.array_equal(out[5:25, 5:25], 255 - img[5:25, 5:25])
        assert np.array_equal(out[40:70, 60:90], 255 - img[40:70, 60:90])
        untouched = _outside(img.shape, 5, 5, 20, 20) & _outside(img.shape, 60, 40, 30, 30)
        assert np.array_equal(out[untouched], img[untouched])

    def test_bounding_box_and_list_of_bounding_boxes(self):
        from imazing import BoundingBox

        img = _noise()
        one = Imazing(img).invert(region=BoundingBox(5, 5, 20, 20)).to_numpy()
        assert np.array_equal(one[5:25, 5:25], 255 - img[5:25, 5:25])
        two = Imazing(img).invert(region=[BoundingBox(5, 5, 20, 20), BoundingBox(60, 40, 30, 30)]).to_numpy()
        assert np.array_equal(two[40:70, 60:90], 255 - img[40:70, 60:90])

    @pytest.mark.parametrize("nothing", [(), [], np.empty((0, 4), dtype=np.int32)])
    def test_empty_region_is_a_noop(self, nothing):
        """So ``im.blur(region=im.detect_faces())`` is harmless when no face is found."""
        img = _noise()
        assert np.array_equal(Imazing(img).blur(ksize=9, region=nothing).to_numpy(), img)

    def test_detect_faces_result_can_be_passed_straight_in(self):
        img = _noise()
        im = Imazing(img)
        assert np.array_equal(im.blur(ksize=9, region=im.detect_faces()).to_numpy(), img)  # no faces in noise

    @pytest.mark.parametrize("kind", ["bgr", "gray", "bgra"])
    @pytest.mark.parametrize("name, kwargs", REGIONAL_OPS, ids=REGIONAL_IDS)
    def test_every_regional_op_keeps_shape_dtype_and_the_outside_untouched(self, name, kwargs, kind):
        img = _as_color_space(kind, _noise())
        out = getattr(Imazing(img), name)(region=(20, 10, 40, 30), **kwargs).to_numpy()
        assert out.shape == img.shape and out.dtype == img.dtype
        outside = _outside(img.shape, 20, 10, 40, 30)
        assert np.array_equal(out[outside], img[outside])

    @pytest.mark.parametrize("name, kwargs", REGIONAL_OPS, ids=REGIONAL_IDS)
    def test_every_regional_op_survives_a_tiny_region(self, name, kwargs):
        img = _noise()
        out = getattr(Imazing(img), name)(region=(10, 10, 3, 3), **kwargs).to_numpy()
        assert out.shape == img.shape

    def test_works_through_annotated_image_delegation(self):
        from imazing import AnnotatedImage, AnnotationSet, BoundingBox

        aset = AnnotationSet()
        aset.add(BoundingBox(20, 10, 40, 30, label="face"))
        ann = AnnotatedImage(Imazing(_noise()), aset)
        ann.pixelate(4, region=ann.annotations.boxes)
        assert ann.image.shape == (80, 100, 3)

    @pytest.mark.parametrize(
        "bad",
        [(1, 2, 3), (1, 2, -3, 4), "nope", [[1, 2, 3], [4, 5, 6]], (0, 0, float("nan"), 5), np.zeros((2, 2, 4))],
    )
    def test_malformed_region_raises_value_error(self, bad):
        with pytest.raises(ValueError):
            Imazing(_noise()).blur(region=bad)

    def test_invalid_shape_raises_value_error(self):
        with pytest.raises(ValueError, match="star"):
            Imazing(_noise()).blur(region=(0, 0, 5, 5), shape="star")

    @pytest.mark.parametrize("kwargs", [{"feather": 1.5}, {"feather": -0.1}, {"expand": -1}])
    def test_out_of_range_feather_or_expand_raises(self, kwargs):
        with pytest.raises(ValueError):
            Imazing(_noise()).blur(region=(0, 0, 5, 5), **kwargs)

    @pytest.mark.parametrize("kwargs", [{"shape": "ellipse"}, {"feather": 0.2}, {"expand": 0.2}])
    def test_shape_feather_expand_without_region_raise(self, kwargs):
        """Silently ignoring them would hide a forgotten region=."""
        with pytest.raises(ValueError, match="region"):
            Imazing(_noise()).blur(**kwargs)

    def test_region_keywords_are_visible_in_the_signature(self):
        import inspect

        params = inspect.signature(Imazing.blur).parameters
        assert {"region", "shape", "feather", "expand"} <= set(params)
        assert "region" in (Imazing.blur.__doc__ or "")

    def test_methods_that_change_the_image_size_are_rejected(self):
        from imazing._regions import regional

        @regional
        def shrink(self):
            self.image = self.image[::2, ::2]
            return self

        class Shrinker(Imazing):
            pass

        Shrinker.shrink = shrink
        with pytest.raises(ValueError, match="size or channels"):
            Shrinker(_noise()).shrink(region=(0, 0, 10, 10))


class TestPixelate:
    def test_reduces_the_image_to_a_grid_of_blocks(self):
        out = Imazing(_noise((80, 80, 3))).pixelate(blocks=8).to_numpy()
        assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 64

    def test_blocks_follow_the_aspect_ratio(self):
        out = Imazing(_noise((40, 120, 3))).pixelate(blocks=12).to_numpy()
        assert out.shape == (40, 120, 3)
        assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 12 * 4

    def test_more_blocks_than_pixels_is_the_identity(self):
        img = _noise()
        assert np.array_equal(Imazing(img).pixelate(blocks=10_000).to_numpy(), img)

    @pytest.mark.parametrize("blocks", [0, -3])
    def test_rejects_non_positive_blocks(self, blocks):
        with pytest.raises(ValueError):
            Imazing(_noise()).pixelate(blocks=blocks)

    def test_blocks_are_relative_to_the_region_so_big_and_small_faces_match(self):
        img = _noise((200, 200, 3))
        out = Imazing(img).pixelate(blocks=4, region=[(10, 10, 40, 40), (80, 80, 100, 100)]).to_numpy()
        for x, y, s in [(10, 10, 40), (80, 80, 100)]:
            assert len(np.unique(out[y:y + s, x:x + s].reshape(-1, 3), axis=0)) <= 16
