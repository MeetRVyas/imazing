[← API reference](API.md)

# Known issues

Workarounds for problems that can lose data, give wrong results or crash in ordinary use. Each row will be removed once fixed. They apply to this unreleased version; [Upgrading from 1.0.1](migration.md) lists what has been fixed since that release.

| Issue | Workaround |
|---|---|
| Exporting a dataset into its source folder can overwrite images. | Export into a new, empty folder. |
| `AnnotatedImage.flip()` and `resize()` misalign masks. | Transform masks yourself with `cv2.flip` or `cv2.resize` (`INTER_NEAREST`). |
| Mask class ids above 255 are corrupted by geometry operations and export. | Keep ids between 0 and 255. |
| `AnnotatedImage.augment_random()` moves pixels but not annotations. | Use a [pipeline](guides/pipelines.md) with `flip` and `rotate`. |
| `flip(horizontal=False, vertical=False)` flips top to bottom instead of doing nothing, and `AnnotatedImage.flip()` leaves the annotations where they were. | Skip the call when neither direction is wanted. |
| COCO category ids can differ between exported splits. | Remap ids by category name after exporting. |
| COCO export after import duplicates objects that have a box and a polygon. | If every object has a polygon, export polygons only (see below). |
| With `copy_images=False`, exported annotations name files (`000000.jpg` and so on) that don't match your original file names. | Keep `copy_images=True`. |
| `VideoStream.write_frame()` silently drops resized or grayscale frames. | Resize to the source size and convert to BGR first. |
| `add_noise("gaussian")` reduces 16-bit images to 8-bit, and saving a 16-bit image as JPEG saturates it. | Scale to 8-bit first, or save as PNG. |
| `invert()` and `add_noise()` also change the alpha channel of BGRA images. | Restore the alpha afterwards (see below). |
| Gzip-encoded URLs fail to load. | Pass `requests.get(url, timeout=10).content`. |
| Colored QR codes may not be found. | Decode `img.clone().convert_color("gray")`. |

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

Keeping the alpha channel of a BGRA image through `invert()` (the same works for `add_noise()`). Converting to BGR drops alpha and converting back adds an opaque one, so the original is saved and restored:

```python
alpha = img.image[:, :, 3].copy()
img.convert_color("BGR").invert().convert_color("BGRA")
img.image[:, :, 3] = alpha
```

## Not bugs

These are deliberate or inherent, so they aren't in the table. Each is also listed under [Limitations](API.md#limitations).

- RGB, HSV, LAB and YUV channel values are written as stored by `save()`, `to_base64()` and `imazing convert`. Convert back to BGR first to get an ordinary picture.
- EXIF orientation is not applied, so some phone photos load rotated.
- Text drawing uses OpenCV's Hershey fonts, which can't render most non-ASCII characters.
- Template matching doesn't apply non-maximum suppression, so one match gives several neighboring points.
- Equalization, denoising, thresholding and GrabCut need 8-bit input, as does median blur above a kernel size of 5.
