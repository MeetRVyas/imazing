[← API reference](API.md)

# Known issues in 1.0.1

Workarounds for problems that can lose data, give wrong results or crash in ordinary use. Each row will be removed once fixed.

| Issue | Workaround |
|---|---|
| Exporting a dataset into its source folder can overwrite images. | Export into a new, empty folder. |
| `AnnotatedImage.flip()` and `resize()` misalign masks. | Transform masks yourself with `cv2.flip` or `cv2.resize` (`INTER_NEAREST`). |
| Mask class ids above 255 are corrupted by geometry operations and export. | Keep ids between 0 and 255. |
| `AnnotatedImage.augment_random()` moves pixels but not annotations. | Use a [pipeline](guides/pipelines.md) with `flip` and `rotate`. |
| COCO category ids can differ between exported splits. | Remap ids by category name after exporting. |
| COCO export after import duplicates objects that have a box and a polygon. | If every object has a polygon, export polygons only (see below). |
| `copy.copy()` and `pickle` raise `RecursionError`; `copy.deepcopy()` returns an array. | Use `.clone()`, and send arrays between processes. |
| After `detect_edges()` or `segment_threshold()`, later analysis raises `cv2.error`. | Set `img.color_space = "GRAY"`. |
| `VideoStream.write_frame()` silently drops resized or grayscale frames. | Resize to the source size and convert to BGR first. |
| 16-bit images saturate in noise, brightness and JPEG operations. | Scale to 8-bit first. |
| `load()` can leave stale `metadata` or keep the old image. | Create a new `Imazing(path)` instead. |
| `pathlib.Path` sources are rejected. | Pass `str(path)`. |
| Gzip-encoded URLs fail to load. | Pass `requests.get(url, timeout=10).content`. |
| `save()` and `to_base64()` swap or garble colors after `convert_color()`. | Call `convert_color("bgr")` first. |
| Colored QR codes may not be found. | Decode `img.clone().convert_color("gray")`. |
| A negative `beta` brightens dark pixels. | Clip with `numpy.clip` yourself. |

Exporting polygons only:

```python
from imazing import AnnotationSet, Dataset

ds = Dataset.from_coco("images", "annotations.json")
polygons_only = Dataset.from_paths(
    ds.sources(),
    [AnnotationSet(polygons=item.annotations.polygons) for item in ds],
)
polygons_only.to_coco("clean_coco")
```
