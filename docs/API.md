# imazing API reference

Version 1.4.0 · Python 3.10+ · [Repository](https://github.com/MeetRVyas/imazing)

This page covers the core `Imazing` class. Each larger topic has its own guide.

| Guide | Covers |
|---|---|
| [Annotations](guides/annotations.md) | `BoundingBox`, `Polygon`, `Keypoints`, `Mask`, `Label`, `AnnotationSet`, `AnnotatedImage` |
| [Pipelines](guides/pipelines.md) | `Compose`, `Transform`, `OneOf`, `Uniform`, `RandInt`, `Choice` |
| [Datasets](guides/datasets.md) | `Dataset`, statistics, COCO/YOLO/VOC/mask/class-folder formats |
| [Video](guides/video.md) | `VideoStream` |
| [Command line](guides/cli.md) | The `imazing` command |

See also [Known issues](known-issues.md) for the current release.

## Contents

- [Installation](#installation)
- [Conventions](#conventions)
- [Loading](#loading)
- [Output and copying](#output-and-copying)
- [Properties](#properties)
- [Geometry](#geometry)
- [Regional operations](#regional-operations)
- [Color and tone](#color-and-tone)
- [Filters and segmentation](#filters-and-segmentation)
- [Detection and recognition](#detection-and-recognition)
- [Finding things](#finding-things)
- [Drawing](#drawing)
- [Analysis](#analysis)
- [Color tools](#color-tools)
- [Quality](#quality)
- [Apps](guides/apps.md)
- [Exceptions and logging](#exceptions-and-logging)
- [Limitations](#limitations)

## Installation

```bash
pip install imazing            # core library and CLI
pip install "imazing[full]"    # every optional feature
```

| Extra | Enables | Also needs |
|---|---|---|
| `ocr` | `ocr_text()` | The [Tesseract](https://github.com/tesseract-ocr/tesseract) program |
| `qr` | `decode_qr_barcode()` | The ZBar library (`libzbar0` on Debian/Ubuntu) |
| `desktop` | `Imazing.capture_screen()` | A desktop session |
| `full` | All of the above | |

imazing depends on `opencv-contrib-python` below 5.0. Don't install a second OpenCV package alongside it, since they provide the same `cv2` module. Minimal Linux systems may also need `libgl1` and `libglib2.0-0`.

## Conventions

- Color images are NumPy arrays in **BGR** order, so `(0, 0, 255)` is red.
- Coordinates are integer pixels from the top left. Rectangles are `(x, y, width, height)`.
- Methods that return `Imazing` **modify the object in place** and can be chained. Call `clone()` first to keep the original.
- Filters that keep the image size and channel count can be limited to part of the image with `region=`. See [Regional operations](#regional-operations).
- `color_space` records the current format. It is set on load and updated by `convert_color()`, `detect_edges()` and `segment_threshold()`.
- Every method that works on pixels raises `NoImageLoadedError` when no image is loaded. This is not repeated below.

Examples on this page assume this setup, with any image saved as `photo.jpg`:

```python
from imazing import Imazing

img = Imazing("photo.jpg")
```

## Loading

### `Imazing(source=None)`

Create an image object.

**Parameters**

- `source` (`str, bytes, ndarray or None`, default `None`): A file path, an `http(s)` URL (10 second timeout), a `data:image/...` URI, encoded image bytes, or a pixel array (copied). `None` creates an empty object.

**Returns**

`Imazing`. Alpha channels and 16-bit depth are kept when decoding.

**Raises**

`ImageLoadError` if the source can't be fetched or decoded.

**Example**

```python
from_file = Imazing("photo.jpg")
from_array = Imazing(from_file.to_numpy())
with open("photo.jpg", "rb") as f:
    from_bytes = Imazing(f.read())
```

### `load(source, color_space=None, apply_exif=True)`

Replace the current image with a new one.

Photos with an EXIF orientation tag are turned upright. Pass `apply_exif=False` (also accepted by `Imazing()`) to keep the pixels as stored, for example to match annotations drawn on them that way.

**Parameters**

- `source` (`str, bytes or ndarray`, required): Any source the constructor accepts, except `None`.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ImageLoadError` if downloading or decoding fails.

**Example**

```python
img.load("photo.jpg")
```

### `Imazing.capture_screen(region=None)`

Class method. Take a screenshot. Needs the `desktop` extra.

**Parameters**

- `region` (`tuple or None`, default `None`): `(x, y, width, height)` to capture. `None` captures the full screen.

**Returns**

A new `Imazing` in BGR.

**Raises**

`ImportError` if `pyautogui` is unavailable.

**Example**

```python
shot = Imazing.capture_screen(region=(0, 0, 400, 300))
shot.save("shot.png")
```

### `Imazing.from_clipboard()`

Class method. Read an image from the clipboard. On Linux, install `xclip` or `wl-clipboard`.

**Parameters**

None.

**Returns**

A new `Imazing`, or `None` if the clipboard holds no image.

**Raises**

`ImportError` if Pillow is unavailable.

**Example**

```python
pasted = Imazing.from_clipboard()
if pasted is not None:
    pasted.save("pasted.png")
```

### `Imazing.capture_webcam(camera_index=0)`

Class method. Grab one frame from a camera.

**Parameters**

- `camera_index` (`int`, default `0`): OpenCV camera index.

**Returns**

A new `Imazing`, or `None` if the camera can't be opened or read.

**Raises**

Nothing specific to this method.

**Example**

```python
frame = Imazing.capture_webcam()
if frame is not None:
    frame.save("frame.jpg")
```

## Output and copying

### `save(path, quality=95)`

Write a BGR, BGRA or grayscale image to a file. For other color spaces, call `convert_color("bgr")` first.

**Parameters**

- `path` (`str or Path`, required): Destination. The extension selects the format. Parent folders must exist.
- `quality` (`int`, default `95`): 0 to 100, for JPEG and WebP. PNG always uses maximum compression.

**Returns**

`None`. Put `save()` last in a chain.

**Raises**

`FileNotFoundError` for a missing folder. `cv2.error` for a missing or unsupported extension.

**Example**

```python
img.save("copy.png")
```

### `to_base64(format='.jpg', quality=None)`

Encode the image as a data URI.

**Parameters**

- `format` (`str`, default `'.jpg'`): File extension, including the dot.

**Returns**

`str`, such as `data:image/png;base64,...`.

**Raises**

`cv2.error` for an unsupported format.

**Example**

```python
uri = img.to_base64(".png")
```

### `to_numpy()`

Get the pixels as an array.

**Parameters**

None.

**Returns**

`numpy.ndarray`, an independent copy.

**Raises**

Nothing specific to this method.

**Example**

```python
pixels = img.to_numpy()
```

### `clone()`

Copy the image object.

**Parameters**

None.

**Returns**

A new, independent `Imazing`.

**Raises**

Nothing specific to this method.

**Example**

```python
thumb = img.clone().resize(width=100)   # img is unchanged
```

### `show(window_name='Imazing Preview', wait=True)`

Open a preview window. Needs a graphical desktop.

**Parameters**

- `window_name` (`str`, default `'Imazing Preview'`): Window title.
- `wait` (`bool`, default `True`): Block until a key is pressed, then close all OpenCV windows. With `False`, call `cv2.waitKey()` yourself.

**Returns**

`None`.

**Raises**

Nothing catchable. On Linux without a display, the whole Python process can abort, so don't call this on servers.

**Example**

```python
img.show("Preview")
```

## Properties

| Name | Type | Description |
|---|---|---|
| `shape` | `tuple` | `(height, width)` or `(height, width, channels)` |
| `ndim` | `int` | Array dimensions |
| `channels` | `int` | Usually 1, 3 or 4 |
| `has_alpha` | `bool` | `True` for 4-channel images |
| `metadata` | `dict` | `width`, `height`, `channels`, `color_space`, `dtype`, `has_alpha`. For values that reflect later changes, use the properties above. |

Public attributes are `image` (the array), `color_space` and `source`. Other attribute lookups are forwarded to the array, so `img.dtype` and `img.mean()` work.

```python
print(img.shape, img.channels, img.color_space, img.dtype)
```

## Geometry

### `resize(width=None, height=None, inter=None)`

Change the image size. Give one dimension to keep the aspect ratio.

**Parameters**

- `width` (`int or None`, default `None`): Target width.
- `height` (`int or None`, default `None`): Target height. With neither, nothing changes.
- `inter` (`int or None`, default `None`): OpenCV interpolation flag. `None` picks `INTER_AREA` to shrink and `INTER_LINEAR` to enlarge.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` if a dimension works out to zero or less.

**Example**

```python
img.resize(width=640)
```

### `crop(x, y, w, h)`

Keep a rectangular region. Regions past the right or bottom edge are trimmed. Keep `x` and `y` non-negative.

**Parameters**

- `x` (`int`, required): Left edge in pixels.
- `y` (`int`, required): Top edge in pixels.
- `w` (`int`, required): Width.
- `h` (`int`, required): Height.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.crop(10, 10, 100, 80)
```

### `rotate(angle, scale=1.0)`

Rotate about the center. The canvas size is unchanged, so corners can be cut off, and exposed areas are filled with zeros.

**Parameters**

- `angle` (`float`, required): Degrees, counter-clockwise.
- `scale` (`float`, default `1.0`): Zoom applied during rotation.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.rotate(15)
```

### `flip(horizontal=True, vertical=False)`

Mirror the image. `horizontal` is on by default, so pass `horizontal=False` for a vertical-only flip.

**Parameters**

- `horizontal` (`bool`, default `True`): Mirror left to right.
- `vertical` (`bool`, default `False`): Mirror top to bottom.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.flip()                                    # left-right
img.flip(horizontal=False, vertical=True)     # top-bottom
```

### `pad(top, bottom, left, right, color=(0, 0, 0))`

Add a solid border.

**Parameters**

- `top` (`int`, required): Pixels above.
- `bottom` (`int`, required): Pixels below.
- `left` (`int`, required): Pixels to the left.
- `right` (`int`, required): Pixels to the right.
- `color` (`tuple`, default `(0, 0, 0)`): Border color in the image's channel order. For BGRA, give four values, or the border is transparent.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.pad(10, 10, 10, 10, color=(255, 255, 255))
```

### `warp_perspective(src_points, dst_points, size)`

Apply a four-point perspective transform, for example to straighten a photographed page.

**Parameters**

- `src_points` (`ndarray (4, 2), float32`, required): Corners in the current image.
- `dst_points` (`ndarray (4, 2), float32`, required): Where those corners should go.
- `size` (`tuple`, required): Output `(width, height)`.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for malformed points.

**Example**

```python
import numpy as np

src = np.float32([[10, 10], [300, 20], [310, 200], [5, 190]])
dst = np.float32([[0, 0], [300, 0], [300, 200], [0, 200]])
img.warp_perspective(src, dst, (300, 200))
```

### `augment_random()`

Apply one random change: a flip, a rotation of up to ±15°, a brightness shift or Gaussian noise. It is for plain images; for annotated data use [Pipelines](guides/pipelines.md). Seed both `random` and `numpy.random` to repeat a result.

**Parameters**

None.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
import random
import numpy as np

random.seed(0)
np.random.seed(0)
img.augment_random()
```

## Regional operations

Nine methods can be limited to part of the image:

- Filters: `blur`, `pixelate`, `sharpen`, `morphological`, `denoise`, `add_noise`
- Color and tone: `adjust_brightness_contrast`, `invert`, `histogram_equalization`

Each takes four extra keyword arguments, all optional. Without `region` the method works on the whole image, exactly as before. Methods that change the image size or channel count, such as `resize()`, `convert_color()`, `detect_edges()` and `segment_threshold()`, don't accept them and raise `TypeError`.

### Region keywords

**Parameters**

- `region` (`tuple, ndarray, list, BoundingBox, Polygon, AnnotationSet or None`, default `None`): The area to change. An `AnnotationSet` (from any `find_*` method) selects its boxes and polygon outlines. It can be one `(x, y, width, height)` rectangle, an `(N, 4)` array or list of rectangles (the result of `detect_faces()` fits directly), a `BoundingBox`, or a list of `BoundingBox` objects. `None` means the whole image.
- `shape` (`str`, default `'rect'`): `rect` or `ellipse`. An ellipse is inscribed in each rectangle, and the corners are left untouched.
- `feather` (`float`, default `0.0`): Edge softness from 0 (hard edge) to 1. The effect fades in over this fraction of the region's half-size (its shorter half-side, for rectangles), so 1 fades from the edge all the way to the center.
- `expand` (`float`, default `0.0`): Zero or more. Grows each rectangle by this fraction of its width and height on every side, before clipping. `0.2` on a 100 × 50 region adds 20 pixels left and right and 10 pixels above and below.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` if `shape`, `feather` or `expand` is given without `region`, if `shape` isn't `rect` or `ellipse`, if `feather` is outside 0 to 1, if `expand` is negative, or if `region` isn't one of the accepted forms, has a negative width or height, or holds non-finite numbers.

**How regions behave**

- An empty region (`()`, `[]` or an array of shape `(0, 4)`) does nothing, so `img.blur(region=img.detect_faces())` is safe when no face is found.
- Each rectangle is clipped to the image. One that lies entirely outside it is ignored.
- The method runs on a copy of just that rectangle, and the result is blended back. Neighborhood filters (blur, sharpen, morphology, denoise) therefore never sample pixels outside the rectangle, which can look slightly different near its border from filtering the whole image and masking afterwards.
- Several rectangles are processed in order. Where they overlap, a later one sees the result of the earlier ones.
- Coordinates refer to the image as it is when the call runs.
- On an `AnnotatedImage` the same keywords work, and `region=pair.annotations.boxes` selects every box.

**Example**

```python
from imazing import BoundingBox

img.blur("gaussian", 31, region=(40, 30, 120, 90))              # one rectangle
img.pixelate(8, region=img.detect_faces(),                      # every detected face,
             shape="ellipse", feather=0.25, expand=0.3)         # soft oval, a bit larger
img.adjust_brightness_contrast(beta=-40, region=[BoundingBox(0, 0, 80, 60)])
```

## Color and tone

### `convert_color(mode='GRAY')`

Convert from the current color space to another. Converting from BGRA drops alpha; converting to BGRA adds an opaque one.

**Parameters**

- `mode` (`str`, default `'GRAY'`): `GRAY`, `BGR`, `RGB`, `HSV`, `LAB`, `BGRA` or `YUV`, in any case.

**Returns**

`Imazing`: this object, modified in place. `color_space` is updated.

**Raises**

`ValueError` for an unknown mode.

**Example**

```python
img.convert_color("gray")
```

### `adjust_brightness_contrast(alpha=1.0, beta=0)`

Compute `alpha * pixel + beta` for 8-bit images, capped at 255.

**Parameters**

- `alpha` (`float`, default `1.0`): Contrast gain, typically 1.0 to 3.0.
- `beta` (`float`, default `0`): Brightness offset, typically 0 to 100.

**Returns**

`Imazing`: this object, modified in place. The result is 8-bit.

**Raises**

Nothing specific to this method.

**Example**

```python
img.adjust_brightness_contrast(alpha=1.2, beta=15)
```

### `invert()`

Invert the pixel values, producing a negative.

**Parameters**

None.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.invert()
```

### `histogram_equalization()`

Improve contrast by equalizing brightness. Color is preserved, and so is alpha.

**Parameters**

None.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for images that aren't 8-bit.

**Example**

```python
img.histogram_equalization()
```

## Filters and segmentation

### `blur(method='gaussian', ksize=5)`

Smooth the image.

**Parameters**

- `method` (`str`, default `'gaussian'`): `gaussian`, `median`, `box`, or `bilateral` (keeps edges; ignores `ksize`).
- `ksize` (`int`, default `5`): Kernel size. Even values are raised by one. Median above 5 needs 8-bit.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` for an unknown method.

**Example**

```python
img.blur(method="median", ksize=5)
```

### `pixelate(blocks=12)`

Apply a mosaic effect: shrink the image to a few blocks, then enlarge it back with hard edges.

**Parameters**

- `blocks` (`int`, default `12`): Number of blocks across the width. The number of block rows follows the aspect ratio, so blocks stay roughly square. Must be at least 1, and a value above the width in pixels leaves the image unchanged. Non-integers are truncated.
- `region`, `shape`, `feather`, `expand` (optional): See [Regional operations](#regional-operations). With `region=`, `blocks` applies to each rectangle on its own, so the same value gives the same coarseness on a small face and a large one.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` if `blocks` is below 1.

**Example**

```python
img.pixelate(10)                              # the whole image
img.pixelate(8, region=img.detect_faces())    # each face, 8 blocks wide
```

### `sharpen()`

Apply a 3×3 sharpening filter.

**Parameters**

None.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
img.sharpen()
```

### `detect_edges(method='canny', t1=100, t2=200)`

Replace the image with a single-channel edge map.

**Parameters**

- `method` (`str`, default `'canny'`): `canny` or `sobel`.
- `t1` (`int`, default `100`): Canny's lower threshold.
- `t2` (`int`, default `200`): Canny's upper threshold.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` for an unknown method.

**Example**

```python
img.detect_edges(t1=50, t2=150)
```

### `morphological(op='erode', ksize=3, iterations=1)`

Erode, dilate, open or close with a square kernel.

**Parameters**

- `op` (`str`, default `'erode'`): `erode`, `dilate`, `open` or `close`.
- `ksize` (`int`, default `3`): Kernel side length.
- `iterations` (`int`, default `1`): Times to apply.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` for an unknown operation.

**Example**

```python
img.morphological(op="close", ksize=5)
```

### `denoise(strength=10)`

Remove noise with non-local means. Slow on large images. Alpha is preserved.

**Parameters**

- `strength` (`int`, default `10`): Filter strength. Higher removes more detail.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for images that aren't 8-bit.

**Example**

```python
img.denoise(strength=7)
```

### `segment_threshold(type='otsu', val=127)`

Replace the image with a single-channel black-and-white mask.

**Parameters**

- `type` (`str`, default `'otsu'`): `otsu` (automatic), `adaptive` (local, block 11, constant 2) or `default` (fixed).
- `val` (`int`, default `127`): Threshold, used only by `default`.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` for an unknown type.

**Example**

```python
img.segment_threshold(type="default", val=100)
```

### `remove_background_grabcut(rect)`

Black out the background with GrabCut. Needs an 8-bit, 3-channel image.

**Parameters**

- `rect` (`tuple`, required): `(x, y, width, height)` around the foreground object.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for other image types.

**Example**

```python
img.remove_background_grabcut((20, 20, 200, 160))
```

### `add_noise(noise_type='gaussian', amount=None, seed=None, rng=None)`

Add random noise, using NumPy's global random state.

**Parameters**

- `noise_type` (`str`, default `'gaussian'`): `gaussian` or `salt_pepper`.
- `amount` (`float or None`, default `None`): Strength. `None` uses the default for the noise type.
  - `gaussian`: the noise **variance** on a 0 to 1 intensity scale, so the standard deviation is `sqrt(amount)` of the full range. The default `0.01` is about 25 levels on an 8-bit image. Use `0.1` for the very strong noise of earlier versions (about 81 levels before clipping). Any value of 0 or more is accepted.
  - `salt_pepper`: the **total fraction of pixels** set to black or white, split evenly between the two. The default `0.04` gives about 2% black and 2% white. The range is 0 to 1.
- `region`, `shape`, `feather`, `expand` (optional): See [Regional operations](#regional-operations).

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` for an unknown type.

**Example**

```python
img.add_noise("salt_pepper")
```

## Detection and recognition

These return results and leave the image unchanged.

### `detect_contours(min_area=100)`

Threshold at 127 and find the outer contours. Works best with bright objects on a dark background.

**Parameters**

- `min_area` (`float`, default `100`): Only contours with a larger area are returned.

**Returns**

`list` of OpenCV contour arrays.

**Raises**

Nothing specific to this method.

**Example**

```python
contours = img.detect_contours(min_area=200)
```

### `match_template(template_img, threshold=0.8)`

Find a smaller image inside this one.

**Parameters**

- `template_img` (`ndarray`, required): Template in the same color space, no larger than the image. Pass `other.to_numpy()`, not an `Imazing`.
- `threshold` (`float`, default `0.8`): Minimum normalized correlation.

**Returns**

`list` of `(x, y)` top-left corners. One visual match usually gives several neighboring points.

**Raises**

Nothing specific to this method.

**Example**

```python
template = img.clone().crop(50, 40, 60, 60).to_numpy()
points = img.match_template(template, threshold=0.9)
```

### `detect_faces(cascade_path=None, scale_factor=1.1, min_neighbors=4, min_size=None, max_size=None)`

Find faces with a Haar cascade.

**Parameters**

- `cascade_path` (`str or None`, default `None`): Cascade XML file. `None` uses OpenCV's frontal-face model.

**Returns**

Array of `(x, y, width, height)` rows, or an empty tuple if none are found.

**Raises**

`cv2.error` if the cascade can't be loaded.

**Example**

```python
for x, y, w, h in img.detect_faces():
    img.draw_rect(x, y, w, h)
```

### `decode_qr_barcode()`

Read QR codes and barcodes. Needs the `qr` extra.

**Parameters**

None.

**Returns**

`list` of dicts with `type` (such as `"QRCODE"`), `data` (`str`) and `rect` (`left`, `top`, `width`, `height`).

**Raises**

`ImportError` if pyzbar or ZBar is unavailable.

**Example**

```python
for code in img.decode_qr_barcode():
    print(code["type"], code["data"])
```

### `ocr_text(lang='eng')`

Read text with Tesseract, after automatic thresholding. Needs the `ocr` extra.

**Parameters**

- `lang` (`str`, default `'eng'`): Tesseract language code. Its data must be installed.

**Returns**

`str`.

**Raises**

`ImportError` without `pytesseract`; `pytesseract.TesseractNotFoundError` without the program.

**Example**

```python
text = img.ocr_text()
```

## Finding things

Each `find_*` method returns an `AnnotationSet`, so results work directly with `draw()`, `region=` and `Dataset`. The older `detect_*` methods are unchanged.

```python
faces = img.find_faces()
img.clone().draw(faces).save("boxed.png")
img.pixelate(8, region=faces)
```

| Method | Returns |
|---|---|
| `find_faces(**options)` | Boxes labelled `face`. Options as for `detect_faces()`. |
| `find_codes()` | Boxes labelled by symbology; `box.text` is the payload. Needs `qr`. |
| `find_text(lang='eng', min_confidence=60)` | One box per word: `text` and `score`. Needs `ocr`. |
| `find_contours(min_area=100, threshold=127)` | A box and a polygon per bright region. |
| `find_template(template, threshold=0.8, scales=(1.0,), iou_threshold=0.3)` | Scored boxes, overlapping hits merged. |
| `find_color(color=None, tolerance=10, min_area=100, lower=None, upper=None)` | A box and a polygon per blob, largest first. |

`BoundingBox` also has `center`, `as_tuple()`, `iou(other)` and an optional `text`. `non_max_suppression(boxes, iou_threshold=0.5)` merges overlapping boxes. `len()`, iteration and truth testing work on `AnnotationSet`.

## Drawing

### `draw(annotations, color=None, thickness=None, labels=True, mask_alpha=0.4)`

Render an `AnnotationSet`, one annotation, or a list of them. Each label gets its own color unless `color` is given, and line width follows the image size. `AnnotatedImage.draw()` renders its own annotations.

### `draw_line(x1, y1, x2, y2, color=(0, 255, 0), thickness=2)`

### `draw_polygon(points, color=(0, 255, 0), thickness=2, closed=True)`

`thickness=-1` fills the polygon.

Colors follow the image's channel order. Short colors are padded with 255 and long ones are cut, so on grayscale images pass one value, such as `color=(255,)`.

### `draw_rect(x, y, w, h, color=(0, 255, 0), thickness=2)`

Draw a rectangle.

**Parameters**

- `x` (`int`, required): Left edge in pixels.
- `y` (`int`, required): Top edge in pixels.
- `w` (`int`, required): Width.
- `h` (`int`, required): Height.
- `color` (`tuple`, default `(0, 255, 0)`): Color in the image's channel order.
- `thickness` (`int`, default `2`): Line width. `-1` fills.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for non-integer coordinates.

**Example**

```python
img.draw_rect(20, 20, 100, 60)
```

### `draw_circle(x, y, r, color=(0, 0, 255), thickness=-1)`

Draw a circle.

**Parameters**

- `x` (`int`, required): Center x.
- `y` (`int`, required): Center y.
- `r` (`int`, required): Radius.
- `color` (`tuple`, default `(0, 0, 255)`): Color in the image's channel order.
- `thickness` (`int`, default `-1`): Line width. `-1` fills.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for non-integer coordinates.

**Example**

```python
img.draw_circle(60, 60, 25, thickness=2)
```

### `draw_text(text, x, y, size=1.0, color=(255, 255, 255), thickness=1)`

Draw one line of text. Most non-ASCII characters can't be rendered.

**Parameters**

- `text` (`str`, required): Text to draw.
- `x` (`int`, required): Left edge of the text.
- `y` (`int`, required): Baseline (bottom) of the text.
- `size` (`float`, default `1.0`): Font scale.
- `color` (`tuple`, default `(255, 255, 255)`): Color in the image's channel order.
- `thickness` (`int`, default `1`): Stroke width.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`cv2.error` for non-integer coordinates.

**Example**

```python
img.draw_text("Hello", 20, 40, size=1.2)
```

### `overlay_image(overlay_img, x=0, y=0, alpha=0.5)`

Blend another image on top. Parts outside the base image are clipped.

**Parameters**

- `overlay_img` (`Imazing or ndarray`, required): Same channel count and data type as the base.
- `x` (`int`, default `0`): Left edge.
- `y` (`int`, default `0`): Top edge.
- `alpha` (`float`, default `0.5`): Overlay opacity, 0.0 to 1.0.

**Returns**

`Imazing`: this object, modified in place.

**Raises**

`ValueError` if `alpha` is out of range. `cv2.error` if channels or types differ.

**Example**

```python
logo = img.clone().resize(width=80)
img.overlay_image(logo, x=10, y=10, alpha=0.7)
```

## Analysis

### `get_stats()`

Summarize the pixel values.

**Parameters**

None.

**Returns**

`dict` with `width`, `height`, `channels`, `mean`, `std`, `min`, `max`. The last four are NumPy numbers over all channels.

**Raises**

Nothing specific to this method.

**Example**

```python
print(img.get_stats()["mean"])
```

### `compute_hash(size=8)`

Average hash, for finding near-duplicates.

**Parameters**

- `size` (`int`, default `8`): Hash grid side; the hash has `size * size` bits.

**Returns**

`int`.

**Raises**

Nothing specific to this method.

**Example**

```python
other = img.clone().adjust_brightness_contrast(beta=5)
distance = bin(img.compute_hash() ^ other.compute_hash()).count("1")
```

### `inspect(out_dir='inspect')`

Write a debugging report and print a summary. The image is not modified.

**Parameters**

- `out_dir` (`str`, default `'inspect'`): Folder for `report.json`, `gray.png`, `edges.png` and `annotated.png` (a copy resized to 1200 px wide).

**Returns**

Tuple `(self, report)`, where `report` is a `dict`. If OCR fails, `report["ocr"]` holds the error.

**Raises**

`OSError` if the folder can't be created.

**Example**

```python
_, report = img.inspect("report")
print(report["faces"])
```

## Color tools

`color_mask(color=None, tolerance=10, lower=None, upper=None)` returns a 0/255 array of matching pixels without changing the image. `color` is a name (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `white`, `gray`, `black`) or a `(b, g, r)` triple; `lower`/`upper` are OpenCV HSV bounds.

`dominant_colors(k=5, seed=0)` returns up to `k` `DominantColor` objects (`bgr`, `hex`, `share`), largest first.

```python
img.dominant_colors(3)[0].hex
img.find_color("red", min_area=500)
```

## Quality

`sharpness()`, `brightness()`, `contrast()` and `noise_level()` return floats. `is_blurry(threshold=100)` compares sharpness. `quality_report()` returns all of them plus an `issues` list (`blurry`, `underexposed`, `overexposed`, `low_contrast`).

On datasets, `drop_blurry(threshold=100)` and `drop_badly_exposed(dark=50, bright=205)` return filtered copies. Thresholds depend on your images, so check a few reports first.

## Exceptions and logging

| Exception | Base classes | Raised when |
|---|---|---|
| `ImazingError` | `Exception` | Base class for the two below. |
| `ImageLoadError` | `ImazingError`, `ValueError` | A source can't be fetched or decoded. |
| `NoImageLoadedError` | `ImazingError`, `RuntimeError` | An operation needs an image and none is loaded. |

Invalid arguments raise `ValueError`, missing extras raise `ImportError`, and unsupported image data can raise `cv2.error`.

```python
from imazing import ImageLoadError

try:
    Imazing("missing.jpg")
except ImageLoadError as exc:
    print(exc)
```

imazing logs under the `imazing` logger and is silent until you configure logging.

## Limitations

These are deliberate or inherent. Bugs are listed separately in [Known issues](known-issues.md).

- EXIF orientation is applied to JPEG, WebP and PNG, not to TIFF.
- A string source can read a local file or request any URL, and downloads have no size limit. Don't pass untrusted strings to `Imazing()`.
- Equalization, denoising, thresholding and GrabCut expect 8-bit images.
- Contour detection uses a fixed threshold of 127.
- Template matching is not rotation invariant (see `imazing.apps.find_object`).
- Noise strength isn't configurable.
- Text drawing uses OpenCV's Hershey fonts.
- Preview windows, screen capture and webcam capture depend on your hardware and desktop.
