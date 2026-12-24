"""Lay several images out in one labelled grid."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import Imazing


def _as_cell(source, width, height, background):
    """``source`` letterboxed into a BGR tile of exactly ``width`` x ``height``."""
    image = Imazing(source)
    pixels = image.to_numpy()
    if pixels.dtype == np.uint16:
        pixels = (pixels >> 8).astype(np.uint8)
    if image.color_space == "BGRA":  # show transparency against the background
        alpha = pixels[:, :, 3:].astype(np.float32) / 255.0
        pixels = (pixels[:, :, :3] * alpha + np.array(background, np.float32) * (1 - alpha)).astype(np.uint8)
    bgr = Imazing(pixels, color_space="BGR" if image.color_space == "BGRA" else image.color_space)
    bgr.convert_color("BGR")
    scale = min(width / bgr.shape[1], height / bgr.shape[0])
    bgr.resize(width=max(1, min(width, round(bgr.shape[1] * scale))),
               height=max(1, min(height, round(bgr.shape[0] * scale))))
    top, left = (height - bgr.shape[0]) // 2, (width - bgr.shape[1]) // 2
    bgr.pad(top, height - bgr.shape[0] - top, left, width - bgr.shape[1] - left, color=background)
    return bgr


def montage(images, cols=None, cell_size=None, labels=None, padding: int = 8,
            background=(30, 30, 30), label_color=(240, 240, 240)) -> Imazing:
    """A contact sheet of ``images`` (anything ``Imazing`` accepts).

    Each image keeps its aspect ratio inside its cell. ``cell_size`` is
    ``(width, height)``; by default it follows the first image, at most 400 px
    wide. ``cols`` defaults to a roughly square grid. ``labels`` puts one
    caption above each cell. Colours are BGR.
    """
    images = [Imazing(source) for source in images]  # load each (maybe a URL) once
    if not images:
        raise ValueError("montage() needs at least one image.")
    if labels is not None and len(labels) != len(images):
        raise ValueError(f"Got {len(labels)} labels for {len(images)} images.")
    if cols is None:
        cols = math.ceil(math.sqrt(len(images)))
    if cols < 1 or padding < 0:
        raise ValueError("cols must be >= 1 and padding >= 0.")
    cols = min(int(cols), len(images))
    if cell_size is None:
        first = images[0]
        width = min(400, first.shape[1])
        cell_size = (width, max(1, round(first.shape[0] * width / first.shape[1])))
    width, height = cell_size

    band = max(24, height // 10) if labels is not None else 0
    rows = math.ceil(len(images) / cols)
    sheet = np.empty((rows * (height + band) + (rows + 1) * padding,
                      cols * width + (cols + 1) * padding, 3), np.uint8)
    sheet[:] = background
    origins = []
    for index, source in enumerate(images):
        row, col = divmod(index, cols)
        x = padding + col * (width + padding)
        y = padding + row * (height + band + padding)
        sheet[y + band:y + band + height, x:x + width] = _as_cell(source, width, height, background).image
        origins.append((x, y))

    result = Imazing(sheet)
    if labels is not None:
        size = band / 40
        for (x, y), label in zip(origins, labels):
            text = str(label)
            while text and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0] > width - 8:
                text = text[:-1]
            result.draw_text(text, x + 4, y + band - band // 3, size=size, color=label_color)
    return result


def compare(before, after, labels=("before", "after"), cell_size=None) -> Imazing:
    """Two images side by side with captions."""
    return montage([before, after], cols=2, labels=list(labels), cell_size=cell_size)
