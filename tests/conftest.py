"""Shared pytest fixtures.

The original sdist shipped tests that depend on these fixtures but no
conftest.py, so ``pytest`` could not even collect them.
"""

import cv2
import numpy as np
import pytest


@pytest.fixture
def color_image():
    """120x160 BGR uint8 image: deterministic noise + a solid white rectangle.

    The rectangle sits away from [30:60, 40:70] so that region stays textured
    (template matching on a flat patch is undefined).
    """
    rng = np.random.default_rng(seed=1)
    img = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    cv2.rectangle(img, (100, 10), (150, 50), (255, 255, 255), -1)
    return img


@pytest.fixture
def gray_image(color_image):
    """The same scene as ``color_image``, as a 2-D uint8 array."""
    return cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)


@pytest.fixture
def bgra_image(color_image):
    """``color_image`` plus a non-uniform alpha channel (a horizontal ramp)."""
    h, w = color_image.shape[:2]
    alpha = np.tile(np.linspace(50, 255, w).astype(np.uint8), (h, 1))
    return np.dstack([color_image, alpha])


@pytest.fixture
def small_color_image():
    """20x20 BGR uint8 overlay-sized image."""
    rng = np.random.default_rng(seed=2)
    return (rng.random((20, 20, 3)) * 255).astype(np.uint8)
