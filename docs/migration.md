[← API reference](API.md)

# Upgrading from 1.0.1

What changes for code written against imazing 1.0.1. This applies to the first release after 1.0.1. For problems that are still open, see [Known issues](known-issues.md).

## Behavior changes

Check these first. Each one can change what code that ran without error before now produces.

| Area | In 1.0.1 | Now | What to do |
|---|---|---|---|
| `detect_faces()` result | An empty tuple `()` when no faces were found, otherwise an array. | Always an `int32` array of shape `(N, 4)`, and `(0, 4)` when empty. A bad `cascade_path` raises `FileNotFoundError` or `ImazingError` instead of `cv2.error`. | Test with `len(faces)`; `if faces:` isn't a valid test for an array. Catch the new exceptions. |
| `compute_hash()` | Shrank the image with OpenCV's default, `INTER_LINEAR`. | Shrinks with `INTER_AREA`, so hashes differ. `inspect()` reports and `Dataset.deduplicate()` change with it. | Recompute stored hashes, or pass `interpolation=cv2.INTER_LINEAR` to reproduce the old ones. |
| Gaussian noise | Variance fixed at 0.1 (about 81 levels), which wipes out most images. | Default variance 0.01 (about 25 levels), set with the new `amount`. The salt-and-pepper default is unchanged (4% of pixels). | Pass `amount=0.1` for the old strength. Noise from `augment_random()` is weaker too. |
| `adjust_brightness_contrast()` | Took an absolute value, so `10 - 100` gave 90. It always returned 8-bit and scaled the alpha channel. | Clips, so `10 - 100` gives 0. Keeps the data type and leaves BGRA alpha unchanged. | Nothing, unless you relied on the old results. |
| `detect_edges("sobel")` | Assumed BGR input and wrapped values above 255, so strong edges came out dark. | Uses the tracked `color_space` and clips at 255. | Expect brighter edges, and re-tune any threshold applied to old edge maps. |
| `load()` and `Imazing(source)` | A missing path or unsupported type silently kept the previous image. | Raises `ImageLoadError`, and the previous image, `source` and `color_space` stay intact. | Wrap loads that may fail in `try` / `except ImageLoadError`. |
| `metadata` | A stored dict that could go stale and could be assigned to. | A fresh snapshot on every access. Assigning to it raises `AttributeError`. | Stop assigning; read it again after changes. |
| `save()` | A missing folder raised `FileNotFoundError`, and a failed encode silently wrote nothing. | Creates missing parent folders. A failed encode raises `ImazingError`. | Remove code that existed only to dodge the old error. |

## New

- [Regional operations](API.md#regional-operations): `region`, `shape`, `feather` and `expand` on `blur`, `pixelate`, `sharpen`, `morphological`, `denoise`, `add_noise`, `adjust_brightness_contrast`, `invert` and `histogram_equalization`.
- `pixelate()`, a mosaic filter.
- `detect_faces()` tuning with `scale_factor`, `min_neighbors`, `min_size` and `max_size`, a per-thread cascade cache, and matching `--scale-factor`, `--min-neighbors` and `--min-size` options on `imazing faces`.
- `add_noise(amount=...)` and `compute_hash(interpolation=...)`.
- Loading from `pathlib.Path`, `bytearray` and `memoryview`. `save()` accepts `Path`, and `to_base64()` takes `quality`.
- `copy.copy()`, `copy.deepcopy()` and `pickle` work on `Imazing` and `AnnotatedImage`. A shallow copy shares the pixels; see [Copying and pickling](API.md#copying-and-pickling).

## Fixed

- `copy.copy()` and `pickle` raised `RecursionError`, and `copy.deepcopy()` returned a bare array.
- `metadata` was `None` after `load()` and stale after `resize()`, `crop()` or `convert_color()`.
- `pathlib.Path` sources were rejected.
- `detect_edges()` and `segment_threshold()` left `color_space` as BGR, so later analysis raised `cv2.error`.
- A negative `beta` brightened dark pixels.
- Strong Sobel edges wrapped around to dark.
