[← API reference](../API.md)

# Datasets

`Dataset` is a lazy list of `(source, AnnotationSet)` pairs. Images are decoded when you access them.

| Expression | Result |
|---|---|
| `len(ds)` | Number of items |
| `ds[i]` | A freshly loaded `AnnotatedImage` |
| `ds[1:10]` | A new `Dataset` |
| `for item in ds` | Items in order; a broken image raises when reached |

**Changes to an item are not saved in the dataset.** To export edited images, build a new dataset from the results:

```python
resized = [item.resize(width=640) for item in ds]
edited = Dataset.from_paths([i.image.image for i in resized], [i.annotations for i in resized])
```

Examples assume this setup:

```python
from imazing import AnnotationSet, BoundingBox, Dataset

ds = Dataset.from_paths(
    ["images/1.jpg", "images/2.jpg"],
    [AnnotationSet(boxes=[BoundingBox(10, 10, 50, 40, label="cat")]) for _ in range(2)],
)
```

## Creating

### `Dataset(items=None)`

Create a dataset from pairs.

**Parameters**

- `items` (`list of (source, AnnotationSet) or None`, default `None`): `None` creates an empty dataset.

**Returns**

`Dataset`.

**Raises**

Nothing specific to this method.

**Example**

```python
Dataset([("images/1.jpg", AnnotationSet())])
```

### `Dataset.from_paths(sources, annotations=None)`

From a list of sources.

**Parameters**

- `sources` (`iterable of str, Path, ndarray or bytes`, required): Image sources.
- `annotations` (`iterable of AnnotationSet or None`, default `None`): One per source.

**Returns**

A new `Dataset`.

**Raises**

`ValueError` if the lengths differ.

**Example**

```python
Dataset.from_paths(["images/1.jpg", "images/2.jpg"])
```

### `Dataset.from_directory(directory, pattern=None, recursive=False, extensions=...)`

From the images in a folder, without annotations.

**Parameters**

- `directory` (`str or Path`, required): Folder to read.
- `pattern` (`str or None`, default `None`): Glob such as `"*.png"`. Overrides `extensions`.
- `recursive` (`bool`, default `False`): Include subfolders.
- `extensions` (`sequence of str`, default `DEFAULT_IMAGE_EXTENSIONS`): Accepted suffixes: jpg, jpeg, png, bmp, webp, tif, tiff.

**Returns**

A new `Dataset`, sorted by path.

**Raises**

Nothing specific to this method.

**Example**

```python
Dataset.from_directory("images", recursive=True)
```

### `Dataset.from_class_folders(root, extensions=...)`

From `root/<class>/<image>` folders.

**Parameters**

- `root` (`str or Path`, required): Folder of class folders.
- `extensions` (`sequence of str`, default `DEFAULT_IMAGE_EXTENSIONS`): Accepted suffixes.

**Returns**

A new `Dataset`; each item has `Label(<class>)`.

**Raises**

`FileNotFoundError` if `root` is missing.

**Example**

```python
Dataset.from_class_folders("classes")
```

## Working with items

### `sources()`

List the unloaded sources.

**Parameters**

None.

**Returns**

`list`, in order.

**Raises**

Nothing specific to this method.

**Example**

```python
ds.sources()
```

### `batches(batch_size, shuffle=False, seed=None, drop_last=False)`

Iterate in groups.

**Parameters**

- `batch_size` (`int`, required): Items per batch, at least 1.
- `shuffle` (`bool`, default `False`): Randomize order.
- `seed` (`int or None`, default `None`): Seed for shuffling.
- `drop_last` (`bool`, default `False`): Skip a short final batch.

**Returns**

Generator of `list[AnnotatedImage]`.

**Raises**

`ValueError` for `batch_size < 1`, when iteration starts.

**Example**

```python
for batch in ds.batches(2, shuffle=True, seed=0):
    print(len(batch))
```

### `subset(indices)`

Select items by position.

**Parameters**

- `indices` (`iterable of int`, required): Positions, in the order wanted.

**Returns**

A new `Dataset`.

**Raises**

`IndexError` for a bad index.

**Example**

```python
ds.subset([1, 0])
```

### `split(train=0.8, val=0.1, test=0.1, seed=None)`

Shuffle and split three ways. Fractions must be non-negative and sum to 1. Sizes are rounded and `test` takes the remainder.

**Parameters**

- `train` (`float`, default `0.8`): Training fraction.
- `val` (`float`, default `0.1`): Validation fraction.
- `test` (`float`, default `0.1`): Test fraction.
- `seed` (`int or None`, default `None`): Set it for a repeatable split.

**Returns**

Tuple of three `Dataset`s.

**Raises**

`ValueError` if the sum isn't 1.

**Example**

```python
train, val, test = ds.split(0.5, 0.5, 0.0, seed=42)
```

### `filter(predicate)`

Keep items that pass a test. Loads every item.

**Parameters**

- `predicate` (`function(AnnotatedImage) -> bool`, required): Return `True` to keep.

**Returns**

A new `Dataset`.

**Raises**

Load errors and anything the predicate raises.

**Example**

```python
with_boxes = ds.filter(lambda item: len(item.annotations.boxes) > 0)
```

## Cleaning and statistics

### `validate()`

Try to load every item.

**Parameters**

None.

**Returns**

`DatasetValidationReport` with `total`, `errors` (tuples of index, source, message), `num_errors` and `is_clean`.

**Raises**

Nothing specific to this method.

**Example**

```python
report = ds.validate()
print(report.is_clean, report.num_errors)
```

### `drop_invalid()`

Remove items that fail to load.

**Parameters**

None.

**Returns**

A new `Dataset`.

**Raises**

Nothing specific to this method.

**Example**

```python
clean = ds.drop_invalid()
```

### `deduplicate(threshold=0)`

Remove near-duplicates by average hash, keeping the first. Different images can share a hash, so review the result. Hashes come from `compute_hash()` at its defaults, which changed after 1.0.1, so the images kept can differ from older runs (see [Upgrading](../migration.md)).

**Parameters**

- `threshold` (`int`, default `0`): Maximum differing bits counted as a duplicate. Above 0, time grows quadratically.

**Returns**

A new `Dataset`.

**Raises**

`ImageLoadError` for a broken item; run `drop_invalid()` first.

**Example**

```python
unique = ds.deduplicate(threshold=2)
```

### `stats(sample=None, seed=None)`

Summarize sizes, channels, labels and pixel values.

**Parameters**

- `sample` (`int or None`, default `None`): Use this many random items.
- `seed` (`int or None`, default `None`): Seed for sampling.

**Returns**

`DatasetStats`: `num_items`, `num_sampled`, `num_corrupt`; `width_min/max/mean`, `height_min/max/mean`; `color_spaces`, `channel_counts`, `label_counts` (counters); `box_count_total`; `per_channel_mean/std` (BGR order, over the most common channel count).

**Raises**

Nothing specific to this method.

**Example**

```python
stats = ds.stats()
print(stats.width_mean, stats.label_counts)
```

## Import and export

| Format | Import | Export | Exported |
|---|---|---|---|
| COCO | `from_coco` | `to_coco` | Boxes, polygons |
| YOLO | `from_yolo` | `to_yolo` | Boxes |
| Pascal VOC | `from_voc` | `to_voc` | Boxes |
| Image/mask folders | `from_image_mask_folders` | `to_image_mask_folders` | First mask per image |
| Class folders | `from_class_folders` | `to_class_folders` | First image label |

Exporters name images `000000`, `000001` and so on, and replace existing files. **Always export into a new, empty folder.**

### `Dataset.from_coco(images_dir, annotation_file)`

Read COCO boxes and polygon segmentations. Category names become labels.

**Parameters**

- `images_dir` (`str or Path`, required): Folder of images.
- `annotation_file` (`str or Path`, required): COCO JSON.

**Returns**

A new `Dataset`.

**Raises**

`OSError`, `json.JSONDecodeError` or `KeyError` for missing or malformed files.

**Example**

```python
Dataset.from_coco("images", "annotations.json")
```

### `to_coco(output_dir, annotation_file='annotations.json', copy_images=True)`

Write JPEG images and a COCO JSON file. Unlabeled objects get the category `unlabeled`.

**Parameters**

- `output_dir` (`str or Path`, required): Destination folder, created if needed.
- `annotation_file` (`str`, default `'annotations.json'`): JSON file name.
- `copy_images` (`bool`, default `True`): Write the images too. Keep `True`.

**Returns**

`Path` of the JSON file.

**Raises**

`OSError` if writing fails.

**Example**

```python
path = ds.to_coco("out_coco")
```

### `Dataset.from_yolo(images_dir, labels_dir, classes_file)`

Read YOLO detection labels (`class cx cy w h`, normalized). Put only images in `images_dir`.

**Parameters**

- `images_dir` (`str or Path`, required): Folder of images.
- `labels_dir` (`str or Path`, required): Folder of `.txt` labels.
- `classes_file` (`str or Path`, required): One class name per line.

**Returns**

A new `Dataset`.

**Raises**

`OSError` for missing files; `ValueError` for non-numeric values.

**Example**

```python
Dataset.from_yolo("yolo_in/images", "yolo_in/labels", "yolo_in/classes.txt")
```

### `to_yolo(output_dir, class_names, copy_images=True)`

Write `images/`, `labels/` and `classes.txt`. Boxes whose label isn't listed are skipped.

**Parameters**

- `output_dir` (`str or Path`, required): Destination folder, created if needed.
- `class_names` (`sequence of str`, required): Order defines class ids.
- `copy_images` (`bool`, default `True`): Write the images too. Keep `True`.

**Returns**

`Path` of the output folder.

**Raises**

`OSError` if writing fails.

**Example**

```python
ds.to_yolo("out_yolo", class_names=["cat"])
```

### `Dataset.from_voc(images_dir, annotations_dir)`

Read Pascal VOC XML files.

**Parameters**

- `images_dir` (`str or Path`, required): Folder of images.
- `annotations_dir` (`str or Path`, required): Folder of `.xml` files.

**Returns**

A new `Dataset`.

**Raises**

`xml.etree.ElementTree.ParseError` for bad XML.

**Example**

```python
Dataset.from_voc("voc_in/JPEGImages", "voc_in/Annotations")
```

### `to_voc(output_dir, copy_images=True)`

Write `JPEGImages/` and `Annotations/`. Coordinates are rounded to integers.

**Parameters**

- `output_dir` (`str or Path`, required): Destination folder, created if needed.
- `copy_images` (`bool`, default `True`): Write the images too. Keep `True`.

**Returns**

`Path` of the output folder.

**Raises**

`OSError` if writing fails.

**Example**

```python
ds.to_voc("out_voc")
```

### `Dataset.from_image_mask_folders(images_dir, masks_dir)`

Pair images and masks by file name. Use single-channel masks; color masks become grayscale.

**Parameters**

- `images_dir` (`str or Path`, required): Folder of images.
- `masks_dir` (`str or Path`, required): Folder of masks.

**Returns**

A new `Dataset`.

**Raises**

`ImageLoadError` for an unreadable mask.

**Example**

```python
Dataset.from_image_mask_folders("seg_in/images", "seg_in/masks")
```

### `to_image_mask_folders(output_dir)`

Write `images/` and `masks/` as PNG, one mask per image, with class ids up to 255.

**Parameters**

- `output_dir` (`str or Path`, required): Destination folder, created if needed.

**Returns**

`Path` of the output folder.

**Raises**

`OSError` if writing fails.

**Example**

```python
ds.to_image_mask_folders("out_masks")
```

### `to_class_folders(output_dir)`

Write each image into a folder named after its first label, or `unlabeled`. Check labels from untrusted data, since they become folder names.

**Parameters**

- `output_dir` (`str or Path`, required): Destination folder, created if needed.

**Returns**

`Path` of the output folder.

**Raises**

`OSError` if writing fails.

**Example**

```python
ds.to_class_folders("out_classes")
```

## Limitations

- COCO run-length (RLE) masks are ignored, and annotation scores are not imported or exported.
- YOLO segmentation labels are not supported.
- Exports other than the mask format re-encode as JPEG, which is lossy and drops alpha.
