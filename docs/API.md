# imazing API reference

Version 1.0.0 · Python 3.10+ · [Repository](https://github.com/MeetRVyas/imazing)

## Contents

- [Installation](#installation)
- [Core concepts](#core-concepts)
- [Imazing](#imazing)
  - [Loading images](#loading-images)
  - [Output and copying](#output-and-copying)
  - [Attributes and properties](#attributes-and-properties)
  - [Geometry](#geometry)
  - [Color and tone](#color-and-tone)
  - [Filters and segmentation](#filters-and-segmentation)
  - [Detection and recognition](#detection-and-recognition)
  - [Drawing](#drawing)
  - [Analysis](#analysis)
- [VideoStream](#videostream)
- [Annotations](#annotations)
- [AnnotatedImage](#annotatedimage)
- [Pipelines](#pipelines)
- [Dataset](#dataset)
- [Exceptions and logging](#exceptions-and-logging)
- [Command-line interface](#command-line-interface)

---

## Installation

```bash
pip install imazing            # core library and CLI
pip install "imazing[full]"    # core plus every optional feature
```

| Extra | Adds | Enables | System requirement |
|---|---|---|---|
| `ocr` | `pytesseract` | `ocr_text()` | The [Tesseract](https://github.com/tesseract-ocr/tesseract) binary |
| `qr` | `pyzbar` | `decode_qr_barcode()` | The ZBar shared library (`libzbar0` on Debian/Ubuntu) |
| `desktop` | `pyautogui` | `Imazing.capture_screen()` | A desktop session |
| `full` | All of the above | | |

imazing depends on `opencv-contrib-python` (below 5.0). Avoid installing a second OpenCV package (such as `opencv-python`) in the same environment, because they all provide the same `cv2` module. On a minimal Linux server or container, `import cv2` may also need system libraries such as `libgl1` and `libglib2.0-0`.

---

## Core concepts

**Images are NumPy arrays in OpenCV's BGR order.** A loaded color image is `(height, width, 3)` in blue, green, red order. Color tuples passed to drawing and padding methods follow the image's channel order, so `(0, 0, 255)` is red.

**Methods modify the object in place.** Transform, filter and drawing methods return the same object, so calls can be chained. Use `clone()` to keep the original.

```python
from imazing import Imazing

original = Imazing("photo.jpg")
small_gray = original.clone().resize(width=400).convert_color("gray")
```

Methods that return information (`get_stats()`, `detect_faces()`, `ocr_text()` and so on) and output methods (`save()`, `to_base64()`) do **not** return the image, so they end a chain.

**`color_space` tracks the current format.** It is inferred from the channel count on load (`GRAY`, `BGR` or `BGRA`) and updated by `convert_color()`.

**Coordinates** are absolute pixels with the origin at the top left. Rectangles are `(x, y, width, height)`.

**"Known issue" boxes** in this document describe behavior that is likely to surprise you, along with a workaround.

---

## Imazing

```python
from imazing import Imazing
```

The main class: one image plus every operation that can be applied to it.

### Loading images

#### `Imazing(source=None)`

| `source` | Behavior |
|---|---|
| `str`: file path | Reads the file. Non-ASCII paths are supported. |
| `str`: `http://` or `https://` URL | Downloads with a 10 second timeout. |
| `str`: `data:image/...` URI | Decodes the base64 payload. |
| `bytes` | Decodes encoded image data (PNG, JPEG and so on). |
| `numpy.ndarray` | Stores a copy of the array. |
| `None` | Creates an empty object. Call `load()` before using it. |

Returns an `Imazing` instance. Raises [`ImageLoadError`](#exceptions-and-logging) if the source cannot be loaded.

Encoded images are decoded unchanged, so alpha channels and 16-bit depth are preserved. **EXIF orientation is not applied**, so some phone photos may appear rotated.

> **Known issue:** `pathlib.Path` objects, `bytearray` and `memoryview` are not accepted. Convert first: `Imazing(str(path))`.

> **Known issue:** URLs served with `Content-Encoding: gzip` fail to load. Download the bytes yourself and pass them in: `Imazing(requests.get(url, timeout=10).content)`.

> **Security:** a string source can read a local file or make a network request, and downloads have no size limit. Do not pass untrusted strings directly to `Imazing()`.

#### `load(source)`

Loads a new image into an existing object. Accepts the same sources as the constructor (except `None`) and returns `self`.

> **Known issue:** if the object already holds an image and `source` is an unsupported type, or a string that is not an existing file, URL or data URI (for example a mistyped path), no error is raised and the previous image is kept.

> **Known issue:** `load()` does not refresh `metadata`. After `Imazing().load(path)`, `metadata` is `None`, and `clone()` and `inspect()` raise `AttributeError`. Prefer `Imazing(path)`.

#### `Imazing.capture_screen(region=None)`

Class method. Captures the full screen, or the `(x, y, w, h)` region. Requires the `desktop` extra and raises `ImportError` without it.

#### `Imazing.from_clipboard()`

Class method. Returns the clipboard image, or `None` if the clipboard holds no image. On Linux, Pillow needs `xclip` or `wl-clipboard` installed.

#### `Imazing.capture_webcam(camera_index=0)`

Class method. Grabs one frame from a camera. Returns `None` if the camera cannot be opened or read.

### Output and copying

#### `save(path, quality=95)`

Writes the image to `path`. The file extension selects the format. Returns `None`.

- `quality` (0 to 100) applies to JPEG and WebP. PNG always uses maximum compression.
- Parent directories are not created (`FileNotFoundError`).
- A missing or unsupported extension raises `cv2.error`.

Channel values are written as they are. **Convert back to BGR before saving** an image that is in `RGB`, `HSV`, `LAB` or `YUV`, or the colors will be wrong.

#### `to_base64(format=".jpg")`

Returns a data URI string. `format` must include the leading dot.

The MIME type is taken from the extension, so the default produces `data:image/jpg`. Pass `".jpeg"` to get the standard `data:image/jpeg`.

#### `to_numpy()`

Returns a copy of the pixel array.

#### `clone()`

Returns an independent copy of the object.

#### `show(window_name="Imazing Preview", wait=True)`

Opens a GUI preview window. With `wait=True`, blocks until a key is pressed, then closes all OpenCV windows. With `wait=False`, you must run `cv2.waitKey()` yourself for the window to draw. Not usable on headless machines.

### Attributes and properties

| Name | Type | Description |
|---|---|---|
| `image` | `ndarray` or `None` | The pixel data. |
| `color_space` | `str` or `None` | `GRAY`, `BGR`, `RGB`, `HSV`, `LAB`, `BGRA` or `YUV`. |
| `source` | `str` | The path, URL or data URI, or `"bytes"` / `"np.ndarray"`. |
| `shape` | `tuple` | `(height, width)` or `(height, width, channels)`. |
| `ndim` | `int` | Number of array dimensions. |
| `channels` | `int` | 1, 3 or 4 for typical images. |
| `has_alpha` | `bool` | `True` for 4-channel images. |
| `metadata` | `dict` | `width`, `height`, `channels`, `color_space`, `dtype`, `has_alpha`. |

The properties raise `NoImageLoadedError` on an empty object. Other attribute lookups are forwarded to the array, so `img.dtype`, `img.size` and `img.mean()` work.

> **Known issue:** `metadata` is computed once, at construction. It is not updated by `resize()`, `crop()`, `convert_color()` or other changes. Use `shape`, `channels` and `color_space` for current values.

### Geometry

#### `resize(width=None, height=None, inter=None)`

Resizes the image. Give one dimension to keep the aspect ratio, or both to set the size exactly. With neither, nothing changes.

`inter` is an OpenCV interpolation flag. By default, `cv2.INTER_AREA` is used when the pixel count shrinks and `cv2.INTER_LINEAR` when it grows.

#### `crop(x, y, w, h)`

Keeps the given region. Regions extending past the right or bottom edge are trimmed. There is no bounds checking: negative `x` or `y` can produce an empty image.

#### `rotate(angle, scale=1.0)`

Rotates about the center by `angle` degrees, **counter-clockwise**. The canvas size stays the same, so corners may be cut off. Exposed areas are filled with zeros (black, or transparent on BGRA).

#### `flip(horizontal=True, vertical=False)`

| To get | Call |
|---|---|
| Horizontal (mirror) | `flip()` |
| Vertical | `flip(horizontal=False, vertical=True)` |
| Both | `flip(vertical=True)` |

> **Known issue:** because `horizontal` defaults to `True`, `flip(vertical=True)` flips **both** axes. `flip(horizontal=False, vertical=False)` flips vertically when you might expect no change.

#### `pad(top, bottom, left, right, color=(0, 0, 0))`

Adds a solid border of the given widths. On a BGRA image the default color is transparent; pass `(0, 0, 0, 255)` for opaque black.

#### `warp_perspective(src_points, dst_points, size)`

Applies a four-point perspective transform. `src_points` and `dst_points` are `float32` arrays of shape `(4, 2)`; `size` is the output `(width, height)`.

```python
import numpy as np

src = np.float32([[10, 10], [300, 20], [310, 200], [5, 190]])
dst = np.float32([[0, 0], [300, 0], [300, 200], [0, 200]])
Imazing("document.jpg").warp_perspective(src, dst, (300, 200)).save("flat.jpg")
```

#### `augment_random()`

Applies one randomly chosen augmentation: a random flip, a rotation of up to ±15°, a brightness shift between -30 and +30, or Gaussian noise. For reproducible results, call both `random.seed()` and `numpy.random.seed()`.

It inherits the behaviors of `flip()`, `adjust_brightness_contrast()` and `add_noise()` described in this document. For controlled augmentation, use [Pipelines](#pipelines).

### Color and tone

#### `convert_color(mode="GRAY")`

Converts from the current color space to `mode`: `GRAY`, `BGR`, `RGB`, `HSV`, `LAB`, `BGRA` or `YUV` (case-insensitive). Raises `ValueError` for other values.

Conversions go through BGR, so converting from BGRA to any other space discards alpha, and converting to BGRA adds an opaque alpha channel. HSV values use OpenCV's ranges (hue 0 to 179 for 8-bit images).

#### `adjust_brightness_contrast(alpha=1.0, beta=0)`

Computes `|alpha * pixel + beta|`, capped at 255. `alpha` controls contrast and `beta` brightness. The result is always 8-bit.

> **Known issue:** the absolute value means darkening can brighten dark pixels: with `beta=-100`, a value of 10 becomes 90, not 0. The alpha channel of BGRA images is also modified. For true clipping, use `numpy.clip(img.image.astype(float) * alpha + beta, 0, 255).astype("uint8")`.

#### `invert()`

Inverts every channel.

> **Known issue:** on BGRA images this includes alpha, so an opaque image becomes fully transparent.

#### `histogram_equalization()`

Improves contrast by equalizing luminance (or the single channel of a grayscale image). Alpha is preserved. Requires 8-bit input.

### Filters and segmentation

#### `blur(method="gaussian", ksize=5)`

| `method` | Notes |
|---|---|
| `gaussian` | Gaussian kernel of size `ksize`. |
| `median` | Good for salt-and-pepper noise. Sizes above 5 need 8-bit input. |
| `box` | Simple average. |
| `bilateral` | Edge-preserving. **Ignores `ksize`** (diameter 9, sigmas 75). |

An even `ksize` is increased by 1. Raises `ValueError` for an unknown method.

#### `sharpen()`

Applies a fixed 3×3 sharpening kernel.

#### `detect_edges(method="canny", t1=100, t2=200)`

Replaces the image with a single-channel edge map. `method` is `canny` or `sobel`; `t1` and `t2` are Canny's thresholds and are ignored by Sobel. Raises `ValueError` for an unknown method.

> **Known issue:** `color_space` is not updated to `GRAY`. See the fix under `segment_threshold()`.

> **Known issue:** Sobel magnitudes above 255 wrap around instead of saturating, so strong edges can appear dark.

#### `morphological(op="erode", ksize=3, iterations=1)`

Applies `erode`, `dilate`, `open` or `close` with a square `ksize` × `ksize` kernel. Raises `ValueError` for an unknown operation.

#### `denoise(strength=10)`

Non-local means denoising for 8-bit images. Alpha is preserved. Can be slow on large images.

#### `segment_threshold(type="otsu", val=127)`

Replaces the image with a black-and-white mask.

| `type` | Threshold |
|---|---|
| `otsu` | Chosen automatically. |
| `adaptive` | Local Gaussian-weighted (block size 11, constant 2). |
| `default` | Fixed at `val`. |

`val` is used only by `default`. Raises `ValueError` for an unknown type.

> **Known issue:** `color_space` stays at its old value after `segment_threshold()` and `detect_edges()`. On a color source, a following `detect_contours()`, `compute_hash()`, `ocr_text()` or `convert_color()` then raises `cv2.error`. Set it yourself:
>
> ```python
> img = Imazing("photo.jpg").segment_threshold()
> img.color_space = "GRAY"
> contours = img.detect_contours()
> ```

#### `remove_background_grabcut(rect)`

Runs GrabCut (5 iterations) with `rect = (x, y, w, h)` around the foreground object. Background pixels become black, not transparent. Requires an 8-bit, 3-channel image.

#### `add_noise(noise_type="gaussian")`

| `noise_type` | Effect |
|---|---|
| `gaussian` | Zero-mean noise with a fixed standard deviation of about 81 intensity levels. This is **very strong**. |
| `salt_pepper` | About 2% of pixels set to black and 2% to white. |

Uses NumPy's global random state. Raises `ValueError` for an unknown type.

### Detection and recognition

These methods return results and leave the image unchanged.

#### `detect_contours(min_area=100)`

Thresholds at a fixed value of 127 and returns the outer contours with an area greater than `min_area`, as a list of OpenCV contour arrays. It works best with bright objects on a dark background.

#### `match_template(template_img, threshold=0.8)`

Finds `template_img` (a **NumPy array** in the same color space) using normalized correlation. Returns a list of `(x, y)` top-left corners with a score of at least `threshold`.

One visual match usually produces several neighboring points, because no non-maximum suppression is applied. Pass `other.to_numpy()`, not an `Imazing` object.

#### `detect_faces(cascade_path=None)`

Haar cascade detection, using OpenCV's frontal-face model by default. Returns an array of `(x, y, w, h)` rows, or an empty tuple when nothing is found. An invalid `cascade_path` raises `cv2.error`.

```python
img = Imazing("group.jpg")
for x, y, w, h in img.detect_faces():
    img.draw_rect(x, y, w, h)
img.save("faces.jpg")
```

#### `decode_qr_barcode()`

Requires the `qr` extra and the ZBar library; raises `ImportError` if either is missing. Returns a list of dictionaries:

| Key | Value |
|---|---|
| `type` | Symbology, such as `"QRCODE"`. |
| `data` | Payload decoded as UTF-8 text. |
| `rect` | Named tuple `(left, top, width, height)`. |

#### `ocr_text(lang="eng")`

Applies Otsu thresholding, then returns the text found by Tesseract. Requires the `ocr` extra (`ImportError` without it) and the Tesseract binary (`pytesseract.TesseractNotFoundError` without it). `lang` is a Tesseract language code whose data must be installed.

### Drawing

Colors use the image's channel order. A color with too few values is padded with 255, and one with too many is cut short.

> **Known issue:** on grayscale images only the first value is used, so the default green `(0, 255, 0)` draws **black**. Pass a gray level such as `color=(255,)`.

#### `draw_rect(x, y, w, h, color=(0, 255, 0), thickness=2)`

Draws a rectangle. `thickness=-1` fills it.

#### `draw_circle(x, y, r, color=(0, 0, 255), thickness=-1)`

Draws a circle of radius `r`, filled by default.

#### `draw_text(text, x, y, size=1.0, color=(255, 255, 255), thickness=1)`

Draws a single line of text. `(x, y)` is the **bottom-left** corner of the text and `size` is a font scale. The Hershey font used by OpenCV cannot render most non-ASCII characters.

#### `overlay_image(overlay_img, x=0, y=0, alpha=0.5)`

Blends an `Imazing` object or array onto the image with its top-left corner at `(x, y)`. Parts outside the image are clipped. The overlay must have the same channel count and data type as the base image. Its alpha channel is not used as a mask. Raises `ValueError` if `alpha` is outside 0.0 to 1.0.

### Analysis

#### `get_stats()`

Returns `width`, `height`, `channels`, `mean`, `std`, `min` and `max`. The last four are NumPy scalars computed over all channels together.

#### `compute_hash(size=8)`

Returns an average hash (aHash) as an integer of `size * size` bits. Compare two hashes by Hamming distance:

```python
a = Imazing("a.jpg").compute_hash()
b = Imazing("b.jpg").compute_hash()
distance = bin(a ^ b).count("1")   # 0 means the hashes are identical
```

#### `inspect(out_dir="inspect")`

A visual debugging report. Creates `out_dir`, prints a summary, and writes:

| File | Contents |
|---|---|
| `report.json` | Source, statistics, color space, hash, OCR text, QR/barcodes, face count. |
| `gray.png` | Grayscale version. |
| `edges.png` | Canny edge map. |
| `annotated.png` | The image resized to 1200 px wide (nothing is drawn on it). |

Returns a tuple `(self, report)`. The image itself is not modified. If OCR is unavailable, `report["ocr"]` holds `available: False` and an `error` message.

---

## VideoStream

```python
from imazing import VideoStream
```

#### `VideoStream(source=0)`

Opens a camera index, video file or stream URL. It does not raise if opening fails, so check `stream.cap.isOpened()`.

Attributes: `cap` (`cv2.VideoCapture`), `fps`, `width`, `height`, `writer`.

#### `read_frame()`

Returns the next frame as an `Imazing`, or `None` when no frame is available.

#### `start_recording(filename, fps=None)`

Opens an MP4 (`mp4v`) writer at the source's frame size. `fps` defaults to the source rate, or 20 if unknown.

#### `write_frame(imazing_obj)`

Writes a frame. Does nothing if recording has not started.

> **Known issue:** frames whose size differs from the source, or that are not 3-channel, are **silently dropped**. Resize back and convert to BGR before writing.

#### `release()`

Releases the capture and writer. Always call it.

```python
from imazing import VideoStream

stream = VideoStream("input.mp4")
stream.start_recording("output.mp4")
try:
    while (frame := stream.read_frame()) is not None:
        frame.blur(ksize=7)          # size and channels unchanged
        stream.write_frame(frame)
finally:
    stream.release()
```

---

## Annotations

```python
from imazing import AnnotationSet, BoundingBox, Polygon, Keypoints, Mask, Label
```

All annotation types are dataclasses.

#### `BoundingBox(x, y, width, height, label=None, score=None)`

Axis-aligned box. Negative `width` or `height` raises `ValueError`.

| Member | Description |
|---|---|
| `x2`, `y2` | Right and bottom edges. |
| `area` | `width * height`. |
| `corners()` | `(4, 2)` array: top-left, top-right, bottom-right, bottom-left. |
| `clip(width, height)` | A new box limited to the frame, or `None` if nothing remains. |

#### `Polygon(points, label=None, score=None)`

`points` is a list of `(x, y)` tuples. `as_array()` returns an `(N, 2)` array. `bounding_box()` returns the enclosing `BoundingBox` with the same label (the score is not copied).

#### `Keypoints(points, names=None, label=None)`

`points` is a list of `(x, y, visible)` tuples, where `0` means not visible and any other value means visible. `as_array()` returns the `(x, y)` pairs as an `(N, 2)` array.

#### `Mask(data, label=None)`

A 2D array with the same height and width as its image. Raises `ValueError` if `data` is not 2D.

#### `Label(name, score=None)`

An image-level class label with no geometry.

#### `AnnotationSet(boxes=[], polygons=[], keypoints=[], masks=[], labels=[])`

All annotations for one image. Each instance gets its own lists.

| Method | Description |
|---|---|
| `add(annotation)` | Appends to the matching list and returns `self`. Raises `TypeError` for unsupported types. |
| `is_empty()` | `True` if every list is empty. |
| `copy()` | Deep copy. |

---

## AnnotatedImage

```python
from imazing import AnnotatedImage
```

#### `AnnotatedImage(image, annotations=None)`

Pairs an image with its annotations and keeps their coordinates in sync. `image` may be an `Imazing` or any source `Imazing` accepts. Raises `ValueError` if a mask's size does not match the image.

An `Imazing` or `AnnotationSet` passed in is used directly, not copied.

Attributes: `image` (the `Imazing`; pixels are at `image.image`) and `annotations`.

#### Synchronized methods

`resize`, `crop`, `flip`, `rotate`, `pad` and `warp_perspective` take the same arguments as on `Imazing` and return the `AnnotatedImage`.

| Annotation | After a geometry operation |
|---|---|
| Boxes | Transformed to the enclosing axis-aligned box, clipped to the frame, dropped if empty. |
| Polygons | Transformed, **not** clipped. |
| Keypoints | Transformed. Points outside the frame get `visible = 0`. |
| Masks | Warped with nearest-neighbor interpolation. |
| Labels | Unchanged. |

Rotated boxes grow, because the result must stay axis-aligned. Keep `crop()` regions inside the image so annotations and pixels use the same frame.

#### `clone()`

Deep copy of both the image and the annotations.

#### Other methods

All other `Imazing` attributes and methods are available and leave annotations untouched. Chainable ones return the `AnnotatedImage`. `save()` writes pixels only.

> **Known issue:** `augment_random()` may flip or rotate the pixels **without updating annotations**. Do not use it on annotated data. `flip(horizontal=False, vertical=False)` likewise flips the pixels vertically but leaves annotations unchanged.

```python
from imazing import AnnotatedImage, AnnotationSet, BoundingBox

sample = AnnotatedImage(
    "photo.jpg",
    AnnotationSet(boxes=[BoundingBox(40, 30, 120, 90, label="cat")]),
)
sample.resize(width=320).flip()
print(sample.annotations.boxes[0])
```

---

## Pipelines

```python
from imazing import Compose, OneOf, Transform, Uniform, RandInt, Choice
```

Sequence, randomize and reproduce calls to `Imazing` or `AnnotatedImage` methods.

#### `Transform(name, p=1.0, seed=None, **kwargs)`

Calls the method `name` with `kwargs`, with probability `p`. Any argument that has a `sample(rng)` method is sampled on each call. Arguments must be passed by keyword.

#### `Compose(transforms, seed=None)`

Applies the steps in order.

#### `OneOf(transforms, weights=None, p=1.0, seed=None)`

With probability `p`, applies exactly one step, optionally weighted. Weights are normalized and must match the number of steps.

A probability outside 0 to 1, or a wrong number of weights, raises `ValueError`.

#### Calling and reseeding

Every step is called as `step(image, rng=None)` and returns the result of the last method applied (or `image` if skipped). `reset_seed(seed=None)` restarts the step's random generator. When steps are nested, the outer step's generator is used and inner seeds are ignored.

#### Samplers

| Sampler | Value |
|---|---|
| `Uniform(low, high)` | Float in `[low, high)`. |
| `RandInt(low, high)` | Integer in `[low, high]`, both ends included. |
| `Choice(options)` | One item from a non-empty sequence. |

Any object with a `sample(rng)` method, where `rng` is a `numpy.random.Generator`, also works.

#### Example

```python
from imazing import (
    AnnotatedImage, AnnotationSet, BoundingBox,
    Choice, Compose, OneOf, Transform, Uniform,
)

augment = Compose(
    [
        Transform("flip", p=0.5),
        Transform("rotate", p=0.7, angle=Uniform(-15, 15)),
        OneOf(
            [Transform("blur", ksize=Choice([3, 5])), Transform("sharpen")],
            p=0.5,
        ),
    ],
    seed=42,
)

sample = AnnotatedImage(
    "photo.jpg",
    AnnotationSet(boxes=[BoundingBox(40, 30, 120, 90, label="cat")]),
)
result = augment(sample.clone())   # clone: transforms modify their input
```

**Reproducibility:** `seed` controls which steps run and which values are sampled. It does not control randomness inside `add_noise()` or `augment_random()`; seed NumPy (and `random`) for those.

---

## Dataset

```python
from imazing import Dataset
```

A lazy sequence of `(source, AnnotationSet)` pairs. Images are decoded when an item is accessed.

### Creating a dataset

#### `Dataset(items=None)`

From a list of `(source, AnnotationSet)` tuples.

#### `Dataset.from_paths(sources, annotations=None)`

From image sources (string paths, arrays or bytes), optionally with one `AnnotationSet` each. Raises `ValueError` if the lengths differ.

#### `Dataset.from_directory(directory, pattern=None, recursive=False, extensions=...)`

From image files in a folder, sorted by path. Default extensions: `.jpg .jpeg .png .bmp .webp .tif .tiff`. If `pattern` (a glob) is given, `extensions` is ignored. A missing directory gives an empty dataset.

#### `Dataset.from_class_folders(root, extensions=...)`

From a `root/<class_name>/<images>` layout. Each item gets `Label(name=<class_name>)`.

### Accessing items

| Expression | Result |
|---|---|
| `len(ds)` | Number of items. |
| `ds[i]` | A freshly loaded `AnnotatedImage`. |
| `ds[1:10]` | A new `Dataset`. |
| `for item in ds` | Items in order. A broken image raises when reached. |
| `ds.sources()` | The list of unloaded sources. |

**Edits to an item are not saved in the dataset.** To export modified images, build a new dataset from the results (this holds them in memory):

```python
resized = [item.resize(width=640) for item in ds]
processed = Dataset.from_paths(
    [item.image.image for item in resized],
    [item.annotations for item in resized],
)
```

### Batching, splitting and filtering

#### `batches(batch_size, shuffle=False, seed=None, drop_last=False)`

Yields lists of `AnnotatedImage`. The last batch may be smaller unless `drop_last=True`. A `batch_size` below 1 raises `ValueError` when iteration starts.

#### `subset(indices)`

New dataset with the given items, in the given order.

#### `split(train=0.8, val=0.1, test=0.1, seed=None)`

Shuffles and returns `(train, val, test)`. The fractions must sum to 1.0. Set `seed` for a repeatable split. Sizes are rounded and `test` gets the remainder, so small datasets may produce an empty part (5 items at the defaults gives 4, 0 and 1).

#### `filter(predicate)`

New dataset of items for which `predicate(annotated_image)` is true. Decodes every item.

### Cleaning and statistics

#### `validate()`

Tries to load every item and returns a `DatasetValidationReport`:

| Member | Description |
|---|---|
| `total` | Number of items checked. |
| `errors` | List of `(index, source, message)`. |
| `num_errors` | Number of failures. |
| `is_clean` | `True` if there are none. |

`DatasetValidationReport` can be imported from `imazing`.

#### `drop_invalid()`

New dataset without the items that fail to load.

#### `deduplicate(threshold=0)`

New dataset keeping the first of each group of similar images, based on `compute_hash()`. `0` removes identical hashes; larger values also remove hashes within that Hamming distance (quadratic time). Different images can share a hash, so review the result. Run `drop_invalid()` first.

#### `stats(sample=None, seed=None)`

Returns `DatasetStats` (also importable from `imazing`), optionally over a random `sample` of items.

| Field | Description |
|---|---|
| `num_items`, `num_sampled`, `num_corrupt` | Item counts. |
| `width_min`, `width_max`, `width_mean` | Widths, or `None` if nothing loaded. |
| `height_min`, `height_max`, `height_mean` | Heights, likewise. |
| `color_spaces`, `channel_counts`, `label_counts` | `collections.Counter` objects. |
| `box_count_total` | Number of bounding boxes. |
| `per_channel_mean`, `per_channel_std` | In channel order (BGR), over images with the most common channel count. |

`label_counts` counts every label on images, boxes, polygons and masks, so an object with both a box and a polygon counts twice.

### Import and export

| Format | Import | Export | Carried on export |
|---|---|---|---|
| COCO | `from_coco` | `to_coco` | Boxes, polygons |
| YOLO | `from_yolo` | `to_yolo` | Boxes |
| Pascal VOC | `from_voc` | `to_voc` | Boxes |
| Image/mask folders | `from_image_mask_folders` | `to_image_mask_folders` | First mask per image |
| Class folders | `from_class_folders` | `to_class_folders` | First image label |

Exports rename images to `000000`, `000001` and so on, and overwrite files with those names. All except the mask format re-encode as JPEG, which is lossy and drops alpha. Annotation scores are not exported.

> **Known issue:** with `copy_images=False`, COCO, YOLO and VOC annotations still refer to the new numbered names, so they no longer match your original files. Keep the default `copy_images=True`.

#### `Dataset.from_coco(images_dir, annotation_file)`

Reads boxes and polygon segmentations. Category names become labels. RLE masks are ignored.

#### `to_coco(output_dir, annotation_file="annotations.json", copy_images=True)`

Writes images and the JSON file into `output_dir`, and returns the JSON path. Unlabeled objects use the category `unlabeled`.

> **Known issue:** importing an object that has both `bbox` and `segmentation` creates a box **and** a polygon, and exporting writes each as a separate annotation. Every COCO round trip therefore duplicates boxes. Clear `item.annotations.polygons` or `.boxes` before re-exporting.

#### `Dataset.from_yolo(images_dir, labels_dir, classes_file)`

Reads YOLO detection labels (`class cx cy w h`, normalized). `classes_file` has one name per line. Every file in `images_dir` is treated as an image, so keep other files out. Images with a label file are decoded during import. Segmentation labels are not supported.

#### `to_yolo(output_dir, class_names, copy_images=True)`

Writes `images/`, `labels/` and `classes.txt`, and returns the output path. Boxes whose label is not in `class_names` are **silently skipped**.

#### `Dataset.from_voc(images_dir, annotations_dir)`

Reads every `.xml` file in `annotations_dir`.

#### `to_voc(output_dir, copy_images=True)`

Writes `JPEGImages/` and `Annotations/`, with coordinates rounded to integers. Returns the output path.

#### `Dataset.from_image_mask_folders(images_dir, masks_dir)`

Pairs files by name without extension. Color masks are converted to grayscale. Palette (indexed) PNG masks therefore **lose their class indices**; convert them to single-channel first. Mask labels are not stored in this format.

#### `to_image_mask_folders(output_dir)`

Writes `images/` and `masks/` as PNG and returns the output path. Only the first mask per image is written.

#### `to_class_folders(output_dir)`

Writes each image into `output_dir/<first label>/` (or `unlabeled/`) and returns the output path. Label names become folder names, so check them if they come from untrusted data.

---

## Exceptions and logging

```
Exception
└── ImazingError
    ├── ImageLoadError        (also a ValueError)
    └── NoImageLoadedError    (also a RuntimeError)
```

| Exception | Raised when |
|---|---|
| `ImazingError` | Base class for the two below. |
| `ImageLoadError` | A source cannot be fetched or decoded. |
| `NoImageLoadedError` | An operation needs an image and none is loaded. |

Not every failure is an `ImazingError`: invalid arguments raise `ValueError`, missing extras raise `ImportError`, and unsupported image types can raise `cv2.error`.

```python
from imazing import Imazing, ImageLoadError

try:
    img = Imazing("missing.jpg")
except ImageLoadError as exc:
    print(exc)
```

imazing logs under the `imazing` logger and is silent by default. Enable output with `logging.basicConfig()`.

---

## Command-line interface

```bash
imazing [--verbose|-v] COMMAND [ARGS]...
imazing --version
imazing COMMAND --help
```

| Command | Arguments | Options (default) |
|---|---|---|
| `info` | `INPUT` | |
| `resize` | `INPUT OUTPUT` | `--width`, `--height` (at least one) |
| `convert` | `INPUT OUTPUT` | `--mode` (required) |
| `rotate` | `INPUT OUTPUT ANGLE` | `--scale` (1.0) |
| `blur` | `INPUT OUTPUT` | `--method` (gaussian), `--ksize` (5) |
| `edges` | `INPUT OUTPUT` | `--method` (canny), `--t1` (100), `--t2` (200) |
| `faces` | `INPUT OUTPUT` | `--cascade` |
| `ocr` | `INPUT` | `--lang` (eng) |
| `qr` | `INPUT` | |
| `inspect` | `INPUT OUTPUT_DIR` | |

```bash
imazing info photo.jpg
imazing resize photo.jpg small.jpg --width 800
imazing convert photo.jpg gray.jpg --mode gray
imazing rotate photo.jpg turned.jpg 90
imazing rotate --scale 0.8 photo.jpg turned.jpg -- -90   # negative angle needs --
imazing edges photo.jpg edges.png
imazing inspect photo.jpg report/
```

`INPUT` must be a local file. `convert` writes raw channel values, so `hsv`, `lab` and `rgb` output will look wrong in an image viewer.

**Exit codes:** `0` on success, `2` for usage errors (including a missing input file), and `1` for other failures. Some invalid values, such as an unknown `--method`, print a Python traceback.
