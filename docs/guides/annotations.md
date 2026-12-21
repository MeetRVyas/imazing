[← API reference](../API.md)

# Annotations

Annotation types describe what is in an image. `AnnotatedImage` keeps their coordinates in step with the pixels.

Examples assume this setup:

```python
import numpy as np
from imazing import (AnnotatedImage, AnnotationSet, BoundingBox,
                     Keypoints, Label, Mask, Polygon)

pair = AnnotatedImage(
    "photo.jpg",
    AnnotationSet(boxes=[BoundingBox(40, 30, 120, 90, label="cat")]),
)
```

## Annotation types

All are dataclasses.

### `BoundingBox(x, y, width, height, label=None, score=None)`

An axis-aligned box. It has `x2`, `y2` and `area` properties.

**Parameters**

- `x` (`float`, required): Left edge.
- `y` (`float`, required): Top edge.
- `width` (`float`, required): Width.
- `height` (`float`, required): Height.
- `label` (`str or None`, default `None`): Class name.
- `score` (`float or None`, default `None`): Confidence.

**Returns**

`BoundingBox`.

**Raises**

`ValueError` for a negative width or height.

**Example**

```python
box = BoundingBox(10, 20, 50, 40, label="dog")
print(box.x2, box.y2, box.area)
```

### `corners()`

Get the four corners.

**Parameters**

None.

**Returns**

`(4, 2)` array: top-left, top-right, bottom-right, bottom-left.

**Raises**

Nothing specific to this method.

**Example**

```python
BoundingBox(0, 0, 10, 5).corners()
```

### `clip(width, height)`

Limit the box to a frame.

**Parameters**

- `width` (`float`, required): Frame width.
- `height` (`float`, required): Frame height.

**Returns**

A new `BoundingBox`, or `None` if nothing lies inside. The original is unchanged.

**Raises**

Nothing specific to this method.

**Example**

```python
BoundingBox(-5, 0, 20, 20).clip(100, 100)
```

### `Polygon(points, label=None, score=None)`

A closed outline.

**Parameters**

- `points` (`list of (x, y)`, required): Vertices in order.
- `label` (`str or None`, default `None`): Class name.
- `score` (`float or None`, default `None`): Confidence.

**Returns**

`Polygon`.

**Raises**

Nothing specific to this method.

**Example**

```python
Polygon([(0, 0), (10, 0), (5, 8)], label="roof")
```

### `as_array()`

Get the vertices as an array.

**Parameters**

None.

**Returns**

`(N, 2)` float array.

**Raises**

Nothing specific to this method.

**Example**

```python
Polygon([(0, 0), (10, 0), (5, 8)]).as_array()
```

### `bounding_box()`

Get the enclosing box.

**Parameters**

None.

**Returns**

A new `BoundingBox` with the same label. The score is not copied.

**Raises**

`ValueError` for an empty polygon.

**Example**

```python
Polygon([(0, 0), (10, 0), (5, 8)]).bounding_box()
```

### `Keypoints(points, names=None, label=None)`

Named or unnamed points, such as a pose skeleton.

**Parameters**

- `points` (`list of (x, y, visible)`, required): `visible` is 0 for hidden or unlabeled, anything else for visible.
- `names` (`list of str or None`, default `None`): One name per point.
- `label` (`str or None`, default `None`): Class name.

**Returns**

`Keypoints`.

**Raises**

Nothing specific to this method.

**Example**

```python
Keypoints([(10, 10, 1), (20, 15, 0)], names=["left_eye", "right_eye"])
```

### `as_array()`

Get the positions without visibility flags.

**Parameters**

None.

**Returns**

`(N, 2)` float array.

**Raises**

Nothing specific to this method.

**Example**

```python
Keypoints([(10, 10, 1)]).as_array()
```

### `Mask(data, label=None)`

A per-pixel mask the same size as its image.

**Parameters**

- `data` (`2D array`, required): Mask values.
- `label` (`str or None`, default `None`): Class name.

**Returns**

`Mask`.

**Raises**

`ValueError` if `data` isn't 2D.

**Example**

```python
Mask(np.zeros((240, 360), np.uint8), label="road")
```

### `Label(name, score=None)`

A label for the whole image.

**Parameters**

- `name` (`str`, required): Class name.
- `score` (`float or None`, default `None`): Confidence.

**Returns**

`Label`.

**Raises**

Nothing specific to this method.

**Example**

```python
Label("outdoor", score=0.9)
```

## AnnotationSet

### `AnnotationSet(boxes=[], polygons=[], keypoints=[], masks=[], labels=[])`

All annotations for one image, as lists named `boxes`, `polygons`, `keypoints`, `masks` and `labels`.

**Parameters**

- `boxes` (`list`, default empty): Bounding boxes.
- `polygons` (`list`, default empty): Polygons.
- `keypoints` (`list`, default empty): Keypoint sets.
- `masks` (`list`, default empty): Masks.
- `labels` (`list`, default empty): Image labels.

**Returns**

`AnnotationSet`.

**Raises**

Nothing specific to this method.

**Example**

```python
annotations = AnnotationSet(labels=[Label("cat")])
```

### `add(annotation)`

Append an annotation to the matching list.

**Parameters**

- `annotation` (`annotation object`, required): Any of the five types above.

**Returns**

The same `AnnotationSet`, so calls can be chained.

**Raises**

`TypeError` for other types.

**Example**

```python
AnnotationSet().add(BoundingBox(0, 0, 5, 5)).add(Label("cat"))
```

### `is_empty()`

Check for any annotations.

**Parameters**

None.

**Returns**

`bool`.

**Raises**

Nothing specific to this method.

**Example**

```python
AnnotationSet().is_empty()
```

### `copy()`

Deep copy the set.

**Parameters**

None.

**Returns**

A new `AnnotationSet`.

**Raises**

Nothing specific to this method.

**Example**

```python
other = pair.annotations.copy()
```

## AnnotatedImage

It has two attributes: `image` (an `Imazing`; the array is `image.image`) and `annotations`.

The geometry methods below transform both together:

| Annotation | Effect |
|---|---|
| Boxes | Become the enclosing axis-aligned box, clipped to the frame; dropped if empty. |
| Polygons | Transformed, not clipped. |
| Keypoints | Transformed; points outside the frame become not visible (except after `pad`, which only enlarges it). |
| Masks | Transformed with nearest-neighbor sampling. `flip()` and `resize()` can misalign them with the pixels (see [Known issues](../known-issues.md)). |
| Labels | Unchanged. |

Every other `Imazing` method is also available and leaves the annotations alone. Chainable ones return the `AnnotatedImage`; `save()` writes pixels only. That includes the [region-aware filters](../API.md#regional-operations), whose `region=` takes pixel coordinates of the current image (for example `pair.annotations.boxes`), and `augment_random()`, which moves pixels without moving the annotations.

### `AnnotatedImage(image, annotations=None)`

Pair an image with its annotations.

**Parameters**

- `image` (`Imazing, str, Path, ndarray or bytes`, required): An `Imazing` is used directly, not copied.
- `annotations` (`AnnotationSet or None`, default `None`): Used directly, not copied. `None` starts empty.

**Returns**

`AnnotatedImage`.

**Raises**

`ImageLoadError` for a bad source. `ValueError` if a mask's size differs from the image.

**Example**

```python
sample = AnnotatedImage("photo.jpg", AnnotationSet())
```

### `clone()`

Copy the image and annotations.

**Parameters**

None.

**Returns**

A new, independent `AnnotatedImage`.

**Raises**

Nothing specific to this method.

**Example**

```python
copy = pair.clone().flip()
```

### `resize(width=None, height=None, inter=None)`

Resize, scaling the annotations to match.

**Parameters**

- `width` (`int or None`, default `None`): Target width.
- `height` (`int or None`, default `None`): Target height. Give one to keep the aspect ratio.
- `inter` (`int or None`, default `None`): OpenCV interpolation flag for the image.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

`cv2.error` for a zero-sized result.

**Example**

```python
pair.resize(width=320)
```

### `crop(x, y, w, h)`

Crop, shifting and clipping the annotations. Keep the region inside the image.

**Parameters**

- `x` (`int`, required): Left edge.
- `y` (`int`, required): Top edge.
- `w` (`int`, required): Width.
- `h` (`int`, required): Height.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
pair.crop(20, 20, 200, 160)
```

### `flip(horizontal=True, vertical=False)`

Mirror. Pass `horizontal=False` for a vertical-only flip.

**Parameters**

- `horizontal` (`bool`, default `True`): Mirror left to right.
- `vertical` (`bool`, default `False`): Mirror top to bottom.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
pair.flip(horizontal=False, vertical=True)
```

### `rotate(angle, scale=1.0)`

Rotate about the center. Boxes grow, because they stay axis-aligned.

**Parameters**

- `angle` (`float`, required): Degrees, counter-clockwise.
- `scale` (`float`, default `1.0`): Zoom factor.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
pair.rotate(10)
```

### `pad(top, bottom, left, right, color=(0, 0, 0))`

Add a border and shift the annotations.

**Parameters**

- `top` (`int`, required): Pixels above.
- `bottom` (`int`, required): Pixels below.
- `left` (`int`, required): Pixels left.
- `right` (`int`, required): Pixels right.
- `color` (`tuple`, default `(0, 0, 0)`): Border color.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

Nothing specific to this method.

**Example**

```python
pair.pad(10, 10, 10, 10)
```

### `warp_perspective(src_points, dst_points, size)`

Apply a perspective transform to pixels and annotations.

**Parameters**

- `src_points` (`ndarray (4, 2), float32`, required): Source corners.
- `dst_points` (`ndarray (4, 2), float32`, required): Destination corners.
- `size` (`tuple`, required): Output `(width, height)`.

**Returns**

`AnnotatedImage`: this object, with pixels and annotations modified in place.

**Raises**

`cv2.error` for malformed points.

**Example**

```python
src = np.float32([[0, 0], [359, 0], [359, 239], [0, 239]])
dst = np.float32([[20, 0], [339, 0], [359, 239], [0, 239]])
pair.warp_perspective(src, dst, (360, 240))
```

## Limitations

- Polygons are not clipped to the frame.
- `flip()` moves masks one pixel too far (a mask in the first column disappears), and enlarging with `resize()` leaves gaps in them.
- Masks pass through 8-bit arrays during geometry operations, so values above 255 wrap around (300 becomes 44).
- Rotated boxes are looser than the original object.
- A box and a polygon for the same object are stored separately, with no link between them.
