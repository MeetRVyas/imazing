"""Colour masks, dominant colours, quality metrics and dataset cleaning."""

import cv2
import numpy as np
import pytest

from imazing import Dataset, DominantColor, Imazing


def _swatches():
    image = np.zeros((100, 100, 3), np.uint8)
    image[:, :50] = (0, 0, 255)      # 50% red
    image[:, 50:80] = (0, 255, 0)    # 30% green
    image[:, 80:] = (255, 0, 0)      # 20% blue
    return image


def test_color_mask_by_name_bgr_and_hsv_range():
    image = Imazing(_swatches())
    red = image.color_mask("red")
    assert red[:, :50].all() and not red[:, 50:].any()
    assert np.array_equal(image.color_mask((0, 0, 255)), red)
    assert np.array_equal(image.color_mask(lower=(170, 100, 100), upper=(10, 255, 255)), red)  # wraps
    assert image.color_mask(lower=(50, 100, 100), upper=(70, 255, 255))[:, 50:80].all()
    assert np.array_equal(image.image, _swatches())  # not modified


def test_color_mask_ignores_transparency_and_reads_other_spaces():
    bgra = np.dstack([_swatches(), np.zeros((100, 100), np.uint8)])
    assert not Imazing(bgra).color_mask("red").any()
    assert Imazing(_swatches()).convert_color("HSV").color_mask("red")[:, :50].all()


def test_color_mask_handles_black_and_gray():
    image = np.zeros((10, 30, 3), np.uint8)
    image[:, :10] = (0, 0, 10)  # nearly black, but fully "saturated" in HSV
    image[:, 10:20] = 128
    image[:, 20:] = 255
    assert Imazing(image).color_mask((0, 0, 0))[0].tolist() == [255] * 10 + [0] * 20
    assert Imazing(image).color_mask("grey")[0].tolist() == [0] * 10 + [255] * 10 + [0] * 10


@pytest.mark.parametrize("kwargs", [{}, {"color": "mauve"}, {"color": (1, 2)}, {"lower": (0, 0, 0)},
                                    {"color": "red", "upper": (1, 1, 1)}])
def test_color_mask_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        Imazing(_swatches()).color_mask(**kwargs)


def test_dominant_colors_reports_shares_deterministically():
    colors = Imazing(_swatches()).dominant_colors(3)
    assert [c.bgr for c in colors] == [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    assert [round(c.share, 1) for c in colors] == [0.5, 0.3, 0.2]
    assert colors[0] == DominantColor((0, 0, 255), colors[0].share) and colors[0].hex == "#ff0000"
    assert colors == Imazing(_swatches()).dominant_colors(3)
    assert len(Imazing(_swatches()).dominant_colors(8)) == 3  # only 3 distinct colours exist
    with pytest.raises(ValueError):
        Imazing(_swatches()).dominant_colors(0)


def _textured():
    rng = np.random.default_rng(3)
    return cv2.resize(rng.integers(40, 216, (40, 40), dtype=np.uint8), (400, 400), interpolation=cv2.INTER_NEAREST)


def test_sharpness_and_noise_move_the_right_way():
    sharp = Imazing(_textured())
    soft = sharp.clone().blur("gaussian", ksize=21)
    assert sharp.sharpness() > 5 * soft.sharpness()
    assert soft.is_blurry() and not sharp.is_blurry()
    flat = Imazing(np.full((100, 100), 128, np.uint8))
    assert flat.noise_level() == 0
    assert flat.clone().add_noise(amount=0.001, seed=1).noise_level() == pytest.approx(8, rel=0.15)


def test_quality_report_names_the_problems():
    dark = Imazing(np.full((60, 60, 3), 10, np.uint8)).quality_report()
    assert dark["issues"] == ["blurry", "underexposed", "low_contrast"]
    assert "overexposed" in Imazing(np.full((60, 60), 250, np.uint8)).quality_report()["issues"]
    assert Imazing(_textured()).quality_report()["issues"] == []


def test_dataset_drops_blurry_and_badly_exposed():
    good = _textured()
    blurry = cv2.GaussianBlur(good, (31, 31), 0)
    dark = (good // 8).astype(np.uint8)
    data = Dataset.from_paths([good, blurry, dark])
    assert [np.array_equal(i.image.image, good) for i in data.drop_blurry(100)] == [True]
    assert len(data.drop_badly_exposed()) == 2
    with pytest.raises(ValueError):
        data.drop_badly_exposed(dark=200, bright=100)
