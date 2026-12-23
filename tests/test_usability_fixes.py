"""Regression tests for papercuts found while building a large multi-pass demo on top of imazing.

Each class pins one fix. They all failed before the fixes went in.
"""

import copy
import pickle
import random

import cv2
import numpy as np
import pytest

from imazing import (AnnotatedImage, AnnotationSet, BoundingBox, ImageLoadError, Imazing,
                     NoImageLoadedError)
from imazing._validation import as_gray, convert_to


@pytest.fixture
def photo_like() -> np.ndarray:
    """A 512 px image with smooth structure, closer to a photo than white noise
    (perceptual hashing is meaningless on pure noise)."""
    rng = np.random.default_rng(3)
    base = cv2.resize(rng.random((6, 6, 3)).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)
    img = (base * 255).clip(0, 255).astype(np.uint8)
    cv2.circle(img, (200, 180), 90, (240, 240, 240), -1)
    cv2.rectangle(img, (300, 260), (460, 440), (20, 40, 200), -1)
    return img


# --- colour-space bookkeeping ---------------------------------------------------------------

class TestColorSpaceAfterSingleChannelOps:
    def test_detect_edges_marks_image_gray(self, color_image):
        assert Imazing(color_image).detect_edges("canny").color_space == "GRAY"
        assert Imazing(color_image).detect_edges("sobel").color_space == "GRAY"

    def test_segment_threshold_marks_image_gray(self, color_image):
        assert Imazing(color_image).segment_threshold("otsu").color_space == "GRAY"

    def test_metadata_agrees_with_the_array(self, color_image):
        meta = Imazing(color_image).detect_edges("canny").metadata
        assert meta["channels"] == 1 and meta["color_space"] == "GRAY"

    @pytest.mark.parametrize("first", ["canny", "sobel"])
    def test_edges_can_be_chained_into_contours_and_hash(self, color_image, first):
        im = Imazing(color_image).detect_edges(first)
        im.detect_contours()
        assert isinstance(im.compute_hash(), int)

    def test_threshold_can_be_chained_into_contours(self, color_image):
        assert isinstance(Imazing(color_image).segment_threshold("otsu").detect_contours(), list)

    def test_convert_color_after_threshold_really_converts(self, color_image):
        """Used to be a silent no-op, because the label still said BGR."""
        im = Imazing(color_image).segment_threshold("otsu").convert_color("BGR")
        assert im.image.ndim == 3 and im.image.shape[2] == 3

    def test_conversion_trusts_the_array_shape_over_a_stale_label(self, gray_image):
        """Defence in depth: even if some future op forgets to update color_space."""
        assert as_gray(gray_image, "BGR").shape == gray_image.shape
        assert convert_to(gray_image, "HSV", "BGR").shape == gray_image.shape + (3,)

    def test_sobel_respects_the_declared_color_space(self, color_image):
        bgr = Imazing(color_image).detect_edges("sobel").to_numpy()
        im = Imazing(color_image[:, :, ::-1].copy())
        im.color_space = "RGB"  # same pixels, honestly labelled
        assert np.array_equal(im.detect_edges("sobel").to_numpy(), bgr)


class TestSobelSaturates:
    def test_strong_edges_clip_at_255_instead_of_wrapping(self):
        step = np.zeros((40, 40), np.uint8)
        step[:, 20:] = 255
        out = Imazing(step).detect_edges("sobel").to_numpy()
        gx = cv2.Sobel(step, cv2.CV_64F, 1, 0, ksize=5)
        gy = cv2.Sobel(step, cv2.CV_64F, 0, 1, ksize=5)
        expected = np.clip(cv2.magnitude(gx, gy), 0, 255).astype(np.uint8)
        assert np.array_equal(out, expected)
        assert out.max() == 255


# --- copy / pickle ---------------------------------------------------------------------------

class TestCopyAndPickle:
    def test_pickle_roundtrip(self, color_image):
        im = Imazing(color_image).convert_color("HSV")
        back = pickle.loads(pickle.dumps(im))
        assert isinstance(back, Imazing)
        assert back.color_space == "HSV"
        assert np.array_equal(back.image, im.image)

    def test_deepcopy_returns_an_independent_imazing(self, color_image):
        im = Imazing(color_image)
        dup = copy.deepcopy(im)
        assert isinstance(dup, Imazing), "deepcopy used to hand back a bare ndarray"
        dup.image[0, 0] = (1, 2, 3)
        assert not np.array_equal(dup.image[0, 0], im.image[0, 0])

    def test_shallow_copy_works(self, color_image):
        assert isinstance(copy.copy(Imazing(color_image)), Imazing)

    def test_pickle_of_an_empty_instance(self):
        assert pickle.loads(pickle.dumps(Imazing())).image is None

    def test_annotated_image_pickle_and_deepcopy_keep_annotations(self, color_image):
        notes = AnnotationSet()
        notes.add(BoundingBox(10, 10, 20, 20, label="x"))
        ai = AnnotatedImage(Imazing(color_image), notes)
        for dup in (pickle.loads(pickle.dumps(ai)), copy.deepcopy(ai)):
            assert isinstance(dup, AnnotatedImage)
            assert len(dup.annotations.boxes) == 1
            assert np.array_equal(dup.image.image, color_image)

    def test_numpy_interop_still_works(self, color_image):
        assert np.asarray(Imazing(color_image)).shape == color_image.shape

    def test_forwarding_to_the_array_still_works(self, color_image):
        im = Imazing(color_image)
        assert im.mean() == color_image.mean()
        assert im.astype(np.float32).dtype == np.float32

    def test_unknown_attribute_is_a_clean_attribute_error(self, color_image):
        assert not hasattr(Imazing(), "definitely_missing")
        assert not hasattr(Imazing(color_image), "definitely_missing")
        assert not hasattr(AnnotatedImage(Imazing(color_image)), "definitely_missing")


# --- metadata ----------------------------------------------------------------------------------

class TestMetadataIsLive:
    def test_follows_resize_and_crop(self, color_image):
        im = Imazing(color_image).resize(width=80)
        assert im.metadata["width"] == 80 == im.shape[1]
        im.crop(0, 0, 30, 20)
        assert (im.metadata["width"], im.metadata["height"]) == (30, 20)

    def test_follows_convert_color(self, color_image):
        meta = Imazing(color_image).convert_color("GRAY").metadata
        assert meta["channels"] == 1 and meta["color_space"] == "GRAY"

    def test_load_after_construction_refreshes_metadata(self, color_image):
        im = Imazing().load(color_image)
        assert im.metadata["width"] == color_image.shape[1]

    def test_clone_after_late_load_works(self, color_image):
        assert Imazing().load(color_image).clone().shape == color_image.shape

    def test_inspect_after_late_load_works(self, color_image, tmp_path, capsys):
        Imazing().load(color_image).inspect(str(tmp_path / "out"))
        assert (tmp_path / "out" / "report.json").exists()

    def test_returned_dict_is_a_snapshot(self, color_image):
        im = Imazing(color_image)
        im.metadata["width"] = -1
        assert im.metadata["width"] == color_image.shape[1]

    def test_clone_metadata_is_independent(self, color_image):
        im = Imazing(color_image)
        dup = im.clone().resize(width=50)
        assert im.metadata["width"] == color_image.shape[1]
        assert dup.metadata["width"] == 50

    def test_still_requires_an_image(self):
        with pytest.raises(NoImageLoadedError):
            Imazing().metadata


# --- loading and saving --------------------------------------------------------------------------

class TestLoadAcceptsMoreSources:
    def test_pathlib_path(self, color_image, tmp_path):
        path = tmp_path / "a.png"
        cv2.imwrite(str(path), color_image)
        assert Imazing(path).shape == color_image.shape

    def test_bytearray_and_memoryview(self, color_image):
        _, buf = cv2.imencode(".png", color_image)
        assert Imazing(bytearray(buf.tobytes())).shape == color_image.shape
        assert Imazing(memoryview(buf.tobytes())).shape == color_image.shape

    def test_bad_path_raises_even_when_an_image_is_already_loaded(self, color_image):
        im = Imazing(color_image)
        with pytest.raises(ImageLoadError):
            im.load("this_path_does_not_exist_12345.jpg")
        assert np.array_equal(im.image, color_image), "a failed load must leave the old image intact"

    def test_unsupported_type_raises_even_when_an_image_is_already_loaded(self, color_image):
        with pytest.raises(ImageLoadError):
            Imazing(color_image).load(12345)


class TestSave:
    def test_creates_missing_parent_folders(self, color_image, tmp_path):
        target = tmp_path / "a" / "b" / "c.png"
        Imazing(color_image).save(target)
        assert np.array_equal(Imazing(target).image, color_image)


class TestToBase64Quality:
    @pytest.mark.parametrize("fmt", [".jpg", ".webp"])
    def test_lower_quality_means_a_smaller_payload(self, photo_like, fmt):
        im = Imazing(photo_like)
        assert len(im.to_base64(fmt, quality=30)) < len(im.to_base64(fmt, quality=95))

    def test_quality_roundtrips_as_a_valid_image(self, photo_like):
        uri = Imazing(photo_like).to_base64(".webp", quality=40)
        assert uri.startswith("data:image/webp;base64,")
        assert Imazing(uri).shape == photo_like.shape

    def test_quality_is_ignored_for_lossless_formats(self, color_image):
        im = Imazing(color_image)
        assert im.to_base64(".png", quality=10) == im.to_base64(".png")

    def test_default_call_is_unchanged(self, color_image):
        assert Imazing(color_image).to_base64().startswith("data:image/jpeg;base64,")  # B44


# --- hashing -----------------------------------------------------------------------------------------

def _bits(a, b):
    return bin(a ^ b).count("1")


class TestHash:
    def test_robust_to_a_mild_resize_and_rotation(self, photo_like):
        base = Imazing(photo_like).compute_hash()
        smaller = Imazing(photo_like).resize(width=256).compute_hash()
        rotated = Imazing(photo_like).rotate(3).compute_hash()
        assert _bits(base, smaller) <= 3
        assert _bits(base, rotated) <= 10

    def test_area_interpolation_drifts_less_than_the_legacy_default(self):
        """Averaging while shrinking is what keeps an average-hash stable; bilinear sampling
        skips most of a large, detailed image. Judged on average over several textured
        images and perturbations, because any single case can go either way."""
        def textured(seed):
            rng = np.random.default_rng(seed)
            base = cv2.resize(rng.random((20, 20, 3)).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)
            img = ((base + rng.normal(0, 0.06, (512, 512, 3)).astype(np.float32)) * 255).clip(0, 255).astype(np.uint8)
            for _ in range(6):
                color = tuple(int(v) for v in rng.integers(0, 255, 3))
                cv2.circle(img, tuple(int(v) for v in rng.integers(60, 450, 2)), int(rng.integers(20, 70)), color, -1)
            return img

        perturb = [lambda i: i.rotate(4), lambda i: i.resize(width=256), lambda i: i.blur("gaussian", 5)]
        drift = {cv2.INTER_AREA: [], cv2.INTER_LINEAR: []}
        for seed in range(8):
            arr = textured(seed)
            for f in perturb:
                for interp in drift:
                    a = Imazing(arr).compute_hash(interpolation=interp)
                    b = f(Imazing(arr)).compute_hash(interpolation=interp)
                    drift[interp].append(_bits(a, b))
        assert np.mean(drift[cv2.INTER_AREA]) + 1.5 < np.mean(drift[cv2.INTER_LINEAR])

    def test_legacy_hashes_are_reproducible_on_request(self, color_image):
        resized = cv2.resize(color_image, (8, 8))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        expected = sum(2 ** i for i, v in enumerate((gray > gray.mean()).flatten()) if v)
        assert Imazing(color_image).compute_hash(interpolation=cv2.INTER_LINEAR) == expected

    def test_size_argument_still_works(self, color_image):
        assert Imazing(color_image).compute_hash(size=4) < 2 ** 16


# --- noise --------------------------------------------------------------------------------------------

def _flat(value=128, n=200):
    return np.full((n, n, 3), value, np.uint8)


class TestNoiseStrength:
    def test_default_gaussian_noise_leaves_the_picture_recognisable(self):
        out = Imazing(_flat()).add_noise("gaussian").to_numpy().astype(float)
        assert 15 < out.std() < 40, "the default used to be sigma ~ 70 grey levels, which destroys most images"

    def test_amount_scales_gaussian_noise(self):
        weak = Imazing(_flat()).add_noise("gaussian", amount=0.002).to_numpy().astype(float).std()
        strong = Imazing(_flat()).add_noise("gaussian", amount=0.05).to_numpy().astype(float).std()
        assert weak < 15 < 40 < strong

    def test_amount_is_the_fraction_of_salt_and_pepper_pixels(self):
        out = Imazing(_flat()).add_noise("salt_pepper", amount=0.10).to_numpy()
        hit = ((out == 0).all(axis=2) | (out == 255).all(axis=2)).mean()
        assert 0.08 < hit < 0.12

    def test_salt_pepper_default_is_unchanged(self):
        out = Imazing(_flat()).add_noise("salt_pepper").to_numpy()
        hit = ((out == 0).all(axis=2) | (out == 255).all(axis=2)).mean()
        assert 0.03 < hit < 0.05  # 2% salt + 2% pepper, as before

    @pytest.mark.parametrize("kind", ["gaussian", "salt_pepper"])
    @pytest.mark.parametrize("bad", [-0.1, "lots"])
    def test_bad_amount_raises(self, kind, bad):
        with pytest.raises(ValueError):
            Imazing(_flat()).add_noise(kind, amount=bad)


# --- detect_faces ------------------------------------------------------------------------------------------

class TestDetectFacesReturnType:
    def test_no_faces_is_an_empty_n_by_4_array(self):
        faces = Imazing(_flat(0, 80)).detect_faces()
        assert isinstance(faces, np.ndarray)
        assert faces.shape == (0, 4)
        assert list(faces) == []

    def test_unpacking_loop_works_with_and_without_hits(self):
        for x, y, w, h in Imazing(_flat(0, 80)).detect_faces():
            raise AssertionError("no faces expected")


# --- brightness / contrast --------------------------------------------------------------------------------------

class TestBrightnessContrastSaturates:
    def test_darkening_clips_at_zero_instead_of_bouncing_back_up(self):
        out = Imazing(np.full((4, 4, 3), 10, np.uint8)).adjust_brightness_contrast(alpha=1.0, beta=-100)
        assert (out.image == 0).all(), "abs() used to turn 10 - 100 into 90"

    def test_brightening_clips_at_255(self):
        out = Imazing(np.full((4, 4, 3), 200, np.uint8)).adjust_brightness_contrast(alpha=1.0, beta=100)
        assert (out.image == 255).all()

    def test_normal_case_is_unchanged(self):
        out = Imazing(np.full((4, 4, 3), 100, np.uint8)).adjust_brightness_contrast(alpha=1.2, beta=20)
        assert (out.image == 140).all()

    def test_alpha_channel_of_bgra_is_left_alone(self, bgra_image):
        out = Imazing(bgra_image).adjust_brightness_contrast(alpha=0.5, beta=-30)
        assert np.array_equal(out.image[:, :, 3], bgra_image[:, :, 3])

    def test_grayscale_works(self, gray_image):
        assert Imazing(gray_image).adjust_brightness_contrast(alpha=1.1, beta=5).shape == gray_image.shape


# --- augment_random ---------------------------------------------------------------------------------------------

class TestAugmentRandomLabels:
    @staticmethod
    def _force(monkeypatch, choice):
        real = random.choice

        def fake(seq):
            return choice if "flip" in seq else real(seq)  # only steer the augmentation pick
        monkeypatch.setattr(random, "choice", fake)

    def test_noise_means_noise(self, monkeypatch, photo_like):
        self._force(monkeypatch, "noise")
        diff = Imazing(photo_like).augment_random().to_numpy().astype(int) - photo_like.astype(int)
        assert np.count_nonzero(diff) > 0.5 * diff.size
        top_share = np.bincount((diff + 255).ravel()).max() / diff.size
        assert top_share < 0.2, "noise differs pixel to pixel; a brightness shift would repeat one value"

    def test_brightness_means_a_uniform_shift(self, monkeypatch):
        self._force(monkeypatch, "brightness")
        flat = np.full((20, 20, 3), 128, np.uint8)
        out = Imazing(flat).augment_random().to_numpy()
        assert len(np.unique(out)) == 1, "a brightness change moves every pixel by the same amount"
