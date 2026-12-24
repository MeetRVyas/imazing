"""Region support shared by the same-shape image operations.

Not part of the public API. ``@regional`` adds four optional keyword
arguments -- ``region``, ``shape``, ``feather`` and ``expand`` -- to any
method that returns an image of the same size and channel count it was
given (blur, sharpen, denoise, pixelate, ...). With ``region=None`` the
method behaves exactly as before.

    im.blur("gaussian", 51, region=(x, y, w, h))                  # one rectangle
    im.pixelate(8, region=im.detect_faces(), shape="ellipse",     # every detected face,
                feather=0.25, expand=0.3)                         # soft oval, a bit larger
"""

from __future__ import annotations

import functools
import inspect

import numpy as np

from .annotations import AnnotationSet, BoundingBox, Polygon

_VALID_SHAPES = ("rect", "ellipse")


def normalize_regions(region, image_shape, expand: float = 0.0) -> list[tuple[int, int, int, int]]:
    """Turn any accepted ``region`` value into clipped integer ``(x, y, w, h)`` rects.

    Accepts a single ``(x, y, w, h)``, an ``(N, 4)`` array / list of them (e.g. the
    result of ``detect_faces()``), a ``BoundingBox`` or a list of ``BoundingBox``.
    Empty input (``()``, ``(0, 4)`` array, ``[]``) yields no rects, so
    ``im.blur(region=im.detect_faces())`` is a harmless no-op when nothing is found.
    Rects are grown by ``expand`` (a fraction of their size, per side), clipped to
    the image, and dropped if nothing is left.
    """
    if isinstance(region, AnnotationSet):
        # Boxes plus polygon outlines; an object described by both is processed once.
        region = list(region.boxes) + [p.bounding_box() for p in region.polygons if p.points]
        region = list({b.as_tuple(): b for b in region}.values())
        if not region:
            return []
    elif isinstance(region, (BoundingBox, Polygon)):
        region = [region]

    if isinstance(region, (list, tuple)) and region and all(isinstance(r, (BoundingBox, Polygon)) for r in region):
        raw = [(r if isinstance(r, BoundingBox) else r.bounding_box()).as_tuple() for r in region]
    else:
        try:
            arr = np.asarray(region, dtype=float)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.size == 0:
            return []
        if arr is not None and arr.ndim == 1 and arr.shape[0] == 4:
            arr = arr[None, :]
        if arr is None or arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(
                "region must be (x, y, w, h), an (N, 4) array of such rects "
                "(e.g. the result of detect_faces()), a BoundingBox, or a list of BoundingBox."
            )
        raw = arr.tolist()

    ih, iw = image_shape[:2]
    rects = []
    for x, y, w, h in raw:
        if not np.isfinite([x, y, w, h]).all():
            raise ValueError("region values must be finite numbers.")
        if w < 0 or h < 0:
            raise ValueError(f"region width and height must be non-negative, got w={w}, h={h}.")
        x0, y0 = x - w * expand, y - h * expand
        x1, y1 = x + w + w * expand, y + h + h * expand
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(iw, int(np.ceil(x1))), min(ih, int(np.ceil(y1)))
        if x1 > x0 and y1 > y0:
            rects.append((x0, y0, x1 - x0, y1 - y0))
    return rects


def build_mask(w: int, h: int, shape: str, feather: float) -> np.ndarray | None:
    """Blend weights in [0, 1] with shape ``(h, w)``; ``None`` means 'fully inside'.

    ``feather`` is the fraction of the region's half-size over which the edge fades:
    0 gives a hard edge, 0.3 a soft one, 1 fades from the centre outwards.
    """
    if shape == "rect":
        if feather <= 0:
            return None
        fw = max(feather * min(w, h) / 2.0, 1e-6)
        ax = np.minimum(np.arange(w) + 1, w - np.arange(w)) / fw
        ay = np.minimum(np.arange(h) + 1, h - np.arange(h)) / fw
        return np.clip(np.outer(np.clip(ay, 0, 1), np.clip(ax, 0, 1)), 0, 1).astype(np.float32)

    xs = ((np.arange(w) + 0.5) - w / 2.0) / (w / 2.0)
    ys = ((np.arange(h) + 0.5) - h / 2.0) / (h / 2.0)
    r = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)            # 0 at the centre, 1 on the ellipse
    if feather <= 0:
        return (r <= 1.0).astype(np.float32)
    return np.clip((1.0 - r) / feather, 0, 1).astype(np.float32)


def _blend(dst: np.ndarray, patch: np.ndarray, mask: np.ndarray | None) -> None:
    """Write ``patch`` into the ``dst`` view, weighted by ``mask`` (in place)."""
    if mask is None:
        dst[...] = patch
        return
    if dst.ndim == 3:
        mask = mask[..., None]
    mixed = patch.astype(np.float32) * mask + dst.astype(np.float32) * (1.0 - mask)
    if np.issubdtype(dst.dtype, np.integer):
        info = np.iinfo(dst.dtype)
        mixed = np.clip(np.rint(mixed), info.min, info.max)
    dst[...] = mixed.astype(dst.dtype)


def regional(method):
    """Give a same-shape ``Imazing`` method ``region`` / ``shape`` / ``feather`` / ``expand``.

    The method is run on a copy of just the region and the result is blended back,
    so neighbourhood operations (blur, morphology, denoise) only see pixels inside it.
    """
    sig = inspect.signature(method)

    @functools.wraps(method)
    def wrapper(self, *args, region=None, shape=None, feather=None, expand=None, **kwargs):
        if region is None:
            if shape is not None or feather is not None or expand is not None:
                raise ValueError("shape, feather and expand only apply together with region=.")
            return method(self, *args, **kwargs)

        shape = "rect" if shape is None else shape
        feather = 0.0 if feather is None else float(feather)
        expand = 0.0 if expand is None else float(expand)
        if shape not in _VALID_SHAPES:
            raise ValueError(f"Region shape '{shape}' is not supported. Valid shapes are: {', '.join(_VALID_SHAPES)}.")
        if not 0.0 <= feather <= 1.0:
            raise ValueError(f"feather must be between 0 and 1, got {feather}.")
        if expand < 0:
            raise ValueError(f"expand must be non-negative, got {expand}.")

        full_shape = self.image.shape
        for x, y, w, h in normalize_regions(region, full_shape, expand):
            sub = self.__class__()
            sub.image = self.image[y:y + h, x:x + w].copy()
            sub.source = getattr(self, "source", None)
            sub.color_space = self.color_space
            method(sub, *args, **kwargs)

            if sub.image.shape != (h, w) + full_shape[2:]:
                raise ValueError(
                    f"{method.__name__}() changes the image's size or channels, "
                    "so it can't be limited to a region."
                )
            _blend(self.image[y:y + h, x:x + w], sub.image, build_mask(w, h, shape, feather))
        return self

    extra = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
        for name in ("region", "shape", "feather", "expand")
    ]
    wrapper.__signature__ = sig.replace(parameters=list(sig.parameters.values()) + extra)
    wrapper.__doc__ = (method.__doc__ or "").rstrip() + (
        "\n\n        Region keywords (all optional): ``region`` limits the effect to a rectangle"
        "\n        ``(x, y, w, h)``, an ``(N, 4)`` array of them (e.g. ``detect_faces()``),"
        "\n        ``BoundingBox`` objects or an ``AnnotationSet`` (e.g. ``find_faces()``); ``shape`` is ``'rect'`` (default) or ``'ellipse'``;"
        "\n        ``feather`` (0-1) softens the edge; ``expand`` grows each region by a fraction"
        "\n        of its size on every side."
    )
    return wrapper
