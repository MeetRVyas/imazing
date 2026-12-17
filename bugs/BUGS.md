# imazing 1.0.1 bug report

44 bugs: **10 high**, 22 medium, 12 low. Checked against the 1.0.1 release on PyPI, whose code matches `main` at `71acc5a` apart from where the version string is defined. The existing 185 tests pass, so none of these are covered by them.

**High** means lost or corrupted data, or a crash in ordinary use. **Medium** means wrong results or a failure with a workaround. **Low** means edge cases and polish.

## Using the tests

Copy `test_known_bugs.py` into `tests/`. Each test is named after its bug and asserts the correct behavior, so it doubles as the reproduction.

```bash
pytest tests/test_known_bugs.py --runxfail -k b07   # see one bug fail
pytest tests/test_known_bugs.py                     # CI-safe: known failures
```

The tests are strict xfails: after a fix, that test reports `XPASS` and fails the run until you delete its `@bug` line. Where more than one fix is reasonable (raise, or handle it), the test accepts either.

## Where to start

1. **B01, B02, B03, B04** can ruin a training set without any error.
2. **B07, B08, B09** are crashes or losses that new users are likely to hit.
3. **B05, B06** break COCO workflows.
4. Quick wins of a line or two: B08, B14, B16, B18, B23, B27.

## Summary

| ID | Severity | Bug |
|---|---|---|
| B01 | High | Exporting into a dataset's own folder destroys images |
| B02 | High | Masks move differently from the image |
| B03 | High | Mask class ids above 255 are corrupted |
| B04 | High | `augment_random()` leaves annotations behind |
| B05 | High | COCO category ids change between exports |
| B06 | High | COCO round trips duplicate objects |
| B07 | High | `copy` and `pickle` are broken |
| B08 | High | `color_space` is stale after edge detection and thresholding |
| B09 | High | Video output is silently lost |
| B10 | High | 16-bit images are reduced to 8-bit and saturated |
| B11 | Medium | `load()` leaves `metadata` empty or stale |
| B12 | Medium | `load()` can silently keep the previous image |
| B13 | Medium | `pathlib.Path` is rejected |
| B14 | Medium | URL loading fails on gzip and leaks `urllib3` errors |
| B15 | Medium | Cropping past the edge desyncs annotations |
| B16 | Medium | `flip(horizontal=False, vertical=False)` flips vertically |
| B17 | Medium | Alpha channel gets damaged |
| B18 | Medium | Sobel output wraps around |
| B19 | Medium | Darkening can brighten |
| B20 | Medium | `save()` and `to_base64()` ignore `color_space` |
| B21 | Medium | Drawing rejects the library's own coordinates |
| B22 | Medium | Transparent overlays crash on color images |
| B23 | Medium | Colored QR codes are missed |
| B24 | Medium | `to_coco()` crashes on NumPy numbers |
| B25 | Medium | COCO polygon `area` is the box area |
| B26 | Medium | `copy_images=False` writes unusable annotations |
| B27 | Medium | Masks are missed for names with brackets |
| B28 | Medium | Palette PNG masks lose their class ids |
| B29 | Medium | `split()` sizes can be wrong |
| B30 | Medium | The pipeline seed doesn't cover noise |
| B31 | Medium | `to_class_folders()` can write outside the output folder |
| B32 | Medium | `from_yolo()` silently misreads input |
| B33 | Low | Bad input raises the wrong exception |
| B34 | Low | Default drawing color is black on grayscale |
| B35 | Low | `report.json` stores numbers as strings |
| B36 | Low | Oversized templates return nonsense |
| B37 | Low | GrabCut fails on BGRA |
| B38 | Low | Comparing masks raises |
| B39 | Low | VOC `depth` doesn't match the file |
| B40 | Low | A missing folder gives an empty dataset |
| B41 | Low | Some clipboard image modes fail |
| B42 | Low | Geometry is strict about inputs |
| B43 | Low | The CLI prints tracebacks for bad options |
| B44 | Low | Non-standard MIME type |

## High

### B01: Exporting into a dataset's own folder destroys images

**Where:** `dataset_formats.py:74`

Images are read lazily while files named `000000.jpg`, `000001.jpg`… are written. Reorder or filter a dataset, export it into its source folder, and unread originals get overwritten. In a two-image test both files ended up identical. The other exporters use the same numbered names.

**Fix:** Before writing anything, raise if a target path is one of the dataset's sources, or export to a temporary folder and move the files afterwards.

### B02: Masks move differently from the image

**Where:** `annotated.py:125`, `annotated.py:160`

`flip()` shifts the mask by one pixel and loses a column. Upscaling an all-ones 4×4 mask to 40×40 keeps only 1225 of 1600 pixels. The matrices use continuous coordinates, which suit boxes but not pixel indices.

**Fix:** In `flip()` and `resize()`, transform masks with `cv2.flip` and `cv2.resize(..., interpolation=cv2.INTER_NEAREST)`.

### B03: Mask class ids above 255 are corrupted

**Where:** `annotated.py:156`, `dataset_formats.py:293`

Class 300 silently becomes 44 after any geometry operation or mask export.

**Fix:** Warp in `uint16` and save 16-bit PNG. Raise for values outside that range.

### B04: `augment_random()` leaves annotations behind

**Where:** `annotated.py:173`, `geometry.py:90`

`AnnotatedImage` doesn't override it, so it is delegated to the plain image. Pixels flip or rotate while boxes, polygons, keypoints and masks stay put. This silently poisons training data.

**Fix:** Implement `augment_random()` on `AnnotatedImage` using its own `flip()` and `rotate()`.

### B05: COCO category ids change between exports

**Where:** `dataset_formats.py:83`

Ids follow the order labels are first seen, so the same class can get a different id in `train` and `val`.

**Fix:** Keep a category map on the `Dataset` and carry it through `subset`/`split`/`filter`, or accept `class_names=` in `to_coco()`.

### B06: COCO round trips duplicate objects

**Where:** `dataset_formats.py:49`, `dataset_formats.py:94`

An annotation with `bbox` and `segmentation` becomes a box and a polygon, and each is exported as its own object. Multi-part polygons multiply further.

**Fix:** Keep one object as one unit (for example, a shared object id) and write one COCO annotation per object. YOLO and VOC export must still get a box.

### B07: `copy` and `pickle` are broken

**Where:** `core.py:180`, `annotated.py:173`

`copy.copy()` and pickling raise `RecursionError`, so images can't be sent to worker processes. `copy.deepcopy()` is worse: it silently returns a bare NumPy array.

**Fix:** In both `__getattr__` methods, raise `AttributeError` for names starting with `__`, and read `self.__dict__.get("image")`.

### B08: `color_space` is stale after edge detection and thresholding

**Where:** `filters.py:102`, `filters.py:140`

The image becomes single-channel but stays marked `BGR`, so a following `detect_contours()`, `compute_hash()`, `ocr_text()` or `convert_color()` raises `cv2.error`.

**Fix:** Set `self.color_space = "GRAY"` in both. Also make `_apply_sobel` use `as_gray()` instead of assuming BGR.

### B09: Video output is silently lost

**Where:** `video.py:27`, `video.py:22`

Resized or grayscale frames are discarded without an error, leaving an empty video. An unwritable path is also ignored.

**Fix:** Raise if the frame shape isn't `(height, width, 3)`, and check `writer.isOpened()`.

### B10: 16-bit images are reduced to 8-bit and saturated

**Where:** `filters.py:59`, `color.py:34`, `core.py:140`

A mid-gray 16-bit image turns pure white after `add_noise()`, `adjust_brightness_contrast()` (even with defaults) or saving as JPEG.

**Fix:** Clip to `np.iinfo(dtype).max`. When saving to a format without 16-bit support, scale down explicitly or raise.

## Medium

### B11: `load()` leaves `metadata` empty or stale

**Where:** `core.py:49`

`Imazing().load(path).metadata` is `None`, so `clone()` and `inspect()` crash. After `resize()` or other changes it reports old values.

**Fix:** Make `metadata` a property computed on each access.

### B12: `load()` can silently keep the previous image

**Where:** `core.py:53`

Loading a mistyped path or unsupported type into an object that already has an image raises nothing.

**Fix:** Decode into a local variable and assign it only on success; otherwise raise.

### B13: `pathlib.Path` is rejected

**Where:** `core.py:58`

`Imazing(Path("a.png"))` raises, and so does every item of `Dataset.from_paths(Path(...).glob("*.jpg"))`.

**Fix:** Convert `os.PathLike` with `os.fspath()` first.

### B14: URL loading fails on gzip and leaks `urllib3` errors

**Where:** `core.py:85`

Gzip-encoded responses can't be decoded, and a dropped connection raises `urllib3.exceptions.ProtocolError` instead of `ImageLoadError`.

**Fix:** Use `resp.content`. It fixes both.

### B15: Cropping past the edge desyncs annotations

**Where:** `annotated.py:81`

Boxes are clipped to the requested size, not the real one, so they extend outside the image. A mask keeps the requested size and `clone()` then raises.

**Fix:** Use the cropped image's actual shape. Reject negative `x`/`y`, which currently yield empty images.

### B16: `flip(horizontal=False, vertical=False)` flips vertically

**Where:** `geometry.py:65`

The pixels flip although nothing was requested. On `AnnotatedImage`, annotations don't move. `augment_random()` can draw this combination.

**Fix:** Return early when both are `False`.

### B17: Alpha channel gets damaged

**Where:** `color.py:39`, `filters.py:61`

`invert()` makes opaque images fully transparent. Both noise types punch transparent pixels into BGRA images.

**Fix:** Process only the first three channels and reattach alpha.

### B18: Sobel output wraps around

**Where:** `filters.py:38`

Magnitudes above 255 wrap modulo 256, so strong edges can come out black.

**Fix:** `np.clip(img, 0, 255).astype(np.uint8)`.

### B19: Darkening can brighten

**Where:** `color.py:34`

Negative results are mirrored: with `beta=-100`, 10 becomes 90. `augment_random()` passes negative values. Alpha is scaled too.

**Fix:** Use a saturating operation that keeps the dtype, such as `cv2.addWeighted(img, alpha, img, 0, beta)`, on color channels only.

### B20: `save()` and `to_base64()` ignore `color_space`

**Where:** `core.py:128`, `core.py:146`

After `convert_color("rgb")`, red and blue are swapped in the file. `imazing convert --mode rgb|hsv|lab` writes wrong colors.

**Fix:** Convert back to BGR/BGRA before encoding.

### B21: Drawing rejects the library's own coordinates

**Where:** `draw.py:31`

`BoundingBox` values are floats after transforms or imports. `draw_rect`, `draw_circle` and `draw_text` raise `cv2.error`; `overlay_image` raises `TypeError`.

**Fix:** Round to `int` inside each drawing method.

### B22: Transparent overlays crash on color images

**Where:** `draw.py:75`

A BGRA logo on a BGR photo raises `cv2.error`.

**Fix:** Match the channel counts, and use the overlay's alpha as a per-pixel mask.

### B23: Colored QR codes are missed

**Where:** `features.py:73`

pyzbar receives the BGR image and reads only the first (blue) channel. A blue-on-white code isn't found, although it decodes from grayscale.

**Fix:** Pass `as_gray(self.image, self.color_space)`.

### B24: `to_coco()` crashes on NumPy numbers

**Where:** `dataset_formats.py:115`

Boxes built from `detect_faces()` or model outputs raise `TypeError`, leaving a truncated JSON file behind.

**Fix:** Cast to `float`, and build the whole JSON string before opening the file.

### B25: COCO polygon `area` is the box area

**Where:** `dataset_formats.py:103`

A triangle of area 50 is written as 100, which skews COCO's small/medium/large metrics.

**Fix:** Use `cv2.contourArea()` on the polygon.

### B26: `copy_images=False` writes unusable annotations

**Where:** `dataset_formats.py:62`, `dataset_formats.py:156`, `dataset_formats.py:218`

COCO, YOLO and VOC annotations name `000000.jpg`, which doesn't exist.

**Fix:** Keep the original file names when not copying.

### B27: Masks are missed for names with brackets

**Where:** `dataset_formats.py:265`

`img[1].png` is treated as a glob pattern, so its mask is silently not loaded.

**Fix:** `glob.escape(image_path.stem)`.

### B28: Palette PNG masks lose their class ids

**Where:** `dataset_formats.py:268`

OpenCV expands the palette to colors, so class 1 can load as 38.

**Fix:** Read masks with Pillow, which keeps the indices.

### B29: `split()` sizes can be wrong

**Where:** `dataset.py:173`

`split(0.5, 0.5, 0.0)` on 5 items puts one in `test`. The default split gives 5 items as 4/0/1. Negative fractions are accepted.

**Fix:** Validate each fraction, never give a zero fraction any items, and allocate remainders by largest fraction.

### B30: The pipeline seed doesn't cover noise

**Where:** `pipeline.py:113`, `filters.py:57`

`Compose([Transform("add_noise")], seed=1)` gives different pixels each run.

**Fix:** Let random image methods accept an `rng` and have `Transform` pass its own.

### B31: `to_class_folders()` can write outside the output folder

**Where:** `dataset_formats.py:306`

A label such as `../escaped` creates files outside `output_dir`.

**Fix:** Reject labels that contain path separators or are `..`.

### B32: `from_yolo()` silently misreads input

**Where:** `dataset_formats.py:146`, `dataset_formats.py:131`

Segmentation lines are read as boxes (one test gave `x=-21`). Every file in the images folder, such as `notes.txt`, becomes an item.

**Fix:** Reject lines with extra fields, and filter files by image extension.

## Low

### B33: Bad input raises the wrong exception

**Where:** `core.py:67`, `core.py:98`

Empty bytes or files raise `cv2.error`; bad base64 raises `binascii.Error`.

**Fix:** Catch these and raise `ImageLoadError`.

### B34: Default drawing color is black on grayscale

**Where:** `draw.py:9`

`(0, 255, 0)` is cut to its first value, `0`.

**Fix:** Convert the BGR color to a gray level.

### B35: `report.json` stores numbers as strings

**Where:** `analysis.py:80`

`min` and `max` are saved as `"100"`.

**Fix:** Cast statistics to `int`/`float`.

### B36: Oversized templates return nonsense

**Where:** `features.py:42`

A template larger than the image returns matches instead of failing.

**Fix:** Check the sizes and raise.

### B37: GrabCut fails on BGRA

**Where:** `filters.py:157`

Raises `cv2.error`.

**Fix:** Run it on the color channels and keep alpha.

### B38: Comparing masks raises

**Where:** `annotations.py:100`

`mask_a == mask_b` raises `ValueError` because the dataclass compares arrays.

**Fix:** Define `__eq__` using `np.array_equal`.

### B39: VOC `depth` doesn't match the file

**Where:** `dataset_formats.py:228`

A BGRA source writes `depth` 4 next to a 3-channel JPEG.

**Fix:** Write the exported file's channel count.

### B40: A missing folder gives an empty dataset

**Where:** `dataset.py:84`

A typo in `from_directory()` goes unnoticed.

**Fix:** Raise if the path isn't a directory.

### B41: Some clipboard image modes fail

**Where:** `core.py:114`

Palette images get wrong colors; `LA` and 1-bit images raise.

**Fix:** Call `img.convert("RGB")` first.

### B42: Geometry is strict about inputs

**Where:** `geometry.py:86`, `geometry.py:32`

`float64` corner points raise, and very thin images resize to zero height.

**Fix:** Cast points to `float32`; use `max(1, ...)`.

### B43: The CLI prints tracebacks for bad options

**Where:** `cli.py:128`

For example `--method nope`.

**Fix:** Catch `ValueError` and `cv2.error`, print a message and exit 1.

### B44: Non-standard MIME type

**Where:** `core.py:150`

The default URI starts `data:image/jpg`.

**Fix:** Map `jpg` to `jpeg`.

## Your call (design choices, not bugs)

| Behavior | Why you might change it |
|---|---|
| `flip(vertical=True)` flips both axes, because `horizontal` defaults to `True`. | It surprises people. `horizontal` could default to `False` when only `vertical` is given. |
| Gaussian noise has a fixed standard deviation of about 81 out of 255. | Very strong for augmentation. A `sigma` argument would help. |
| EXIF orientation is ignored. | Phone photos can load rotated, and boxes drawn in EXIF-aware tools won't line up. |
| `save()` returns `None`. | The README says every call returns the same object. |
| String sources can read local files or fetch any URL, with no size limit. | Matters if imazing handles untrusted input, such as in a web service. |
| Flat images all hash alike, so `deduplicate()` treats solid black and solid white as duplicates. | This is inherent to average hashing. Comparing mean brightness as well would separate them. |

## Release and PyPI page

- **Broken images and links on PyPI.** The published README uses relative paths for the banner, demos and `LICENSE`, and its Mermaid diagram shows as source. The updated README in the docs zip uses absolute URLs. A PyPI page only changes when you publish a new release.
- **Stale claims in the README:** "v1.0.0", "137 passing tests" (185 pass), "changelog" (there is none in the repo), and "every call returns the same object".
- **`click>=8.1,<8.2`** stops anyone who needs a newer Click from installing imazing alongside it. Re-test and relax the cap if you can.
- **Fixes will change behavior** for 1.0.1 users. Bump the version and add a changelog.
- Already done since my first look: `setup.py` and the Python 3.9 classifier are gone.

## Limits of this check

I read every module and tested on Python 3.13 and Linux. I did not test Python 3.10 to 3.12, Windows, macOS, or a real camera, screen or preview window. This is what I found, not proof that nothing else is there.
