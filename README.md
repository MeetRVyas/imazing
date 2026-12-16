<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="imazing: one chainable API for OpenCV workflows" src="assets/banner-light.svg" width="100%">
</picture>

**load → transform → detect → save, one call each, no boilerplate glue in between.**

<div align = "center">

[![PyPI](https://img.shields.io/pypi/v/imazing?style=for-the-badge&logo=pypi&logoColor=white&labelColor=000000&color=ffffff)](https://pypi.org/project/imazing/) [![Python versions](https://img.shields.io/pypi/pyversions/imazing?style=for-the-badge&logo=python&logoColor=white&labelColor=000000&color=ffffff)](https://pypi.org/project/imazing/) [![CI](https://img.shields.io/github/actions/workflow/status/MeetRVyas/imazing/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI&labelColor=000000)](https://github.com/MeetRVyas/imazing/actions/workflows/ci.yml)

[![License: MIT](https://img.shields.io/github/license/MeetRVyas/imazing?style=for-the-badge&logo=opensourceinitiative&logoColor=white&label=License&labelColor=000000&color=ffffff)](LICENSE) [![OpenCV](https://img.shields.io/badge/OpenCV-000000?style=for-the-badge&logo=opencv&logoColor=ffffff)](https://opencv.org/)

imazing is a computer-vision toolkit built on OpenCV and NumPy. It puts loading, transforms, filters, detection, OCR, drawing, annotation-aware augmentation and dataset conversion behind one chainable API, with a command-line tool for quick jobs.

**[Full API reference](docs/API.md)**

</div>

## Why this exists

OpenCV workflows tend to accumulate the same handful of steps: load an image, transform it, filter it, run some detection, pull the result back out. Doing that in raw OpenCV means rewriting loader boilerplate and re-wiring the same four or five calls in every script. Imazing wraps those steps behind one object with a chainable API, so a five-step pipeline reads as one expression.

## Features

- **Chainable by design.** Every call returns the same object, so `resize().blur().adjust_brightness_contrast().save()` reads like a pipeline, not a script.
- **Loads from anywhere.** Local files, URLs, raw bytes, base64 data URIs, or NumPy arrays, with Unicode paths handled.
- **Detection built in.** Haar-cascade face detection, contour detection, template matching, and QR/barcode decoding, no extra wiring.
- **OCR through Tesseract.** Pull text off an image with one call, once the `ocr` extra is installed.
- **Annotation-aware geometry.** Boxes, polygons, keypoints and masks move with the image.
- **Reproducible pipelines.** Compose random augmentations with a seed.
- **Dataset tools.** Validate, deduplicate, split, and convert between COCO, YOLO, Pascal VOC, mask folders and class folders.
- **A CLI for the quick jobs.** `imazing resize`, `convert`, `blur`, `edges`, `faces`, `ocr`, and `qr` cover the cases where a whole Python file feels like overkill.

## Supported operations

| Category | Capabilities |
|---|---|
| **Image loading** | Local files, URLs, raw bytes, base64 data URIs, and NumPy arrays |
| **Transformations** | Resize, rotate, blur, brightness/contrast adjustment, and color-space conversion |
| **Image analysis** | Edge detection, contour detection, and template matching |
| **Object detection** | Haar-cascade face detection |
| **Decoding** | QR code and barcode decoding |
| **Text extraction** | OCR using Tesseract |
| **Capture** | Screen, clipboard, and webcam capture |
| **Export** | Save processed images and convert image formats |

Optional capabilities can be installed independently using extras:

- `ocr` — Tesseract-based text extraction
- `qr` — QR code and barcode decoding
- `desktop` — Desktop capture functionality
- `full` — All optional capabilities

## Quick start

```bash
pip install imazing
```

Optional extras (`ocr`, `qr`, `desktop`, or `full` for all of them):

```bash
pip install "imazing[full]"
```

```python
from imazing import Imazing

(
    Imazing("photo.jpg")
    .resize(width=800)
    .blur(method="gaussian", ksize=5)
    .adjust_brightness_contrast(alpha=1.1, beta=10)
    .save("photo_edited.jpg")
)
```

Detect faces and outline them:

```python
from imazing import Imazing

img = Imazing("group.jpg")
for x, y, w, h in img.detect_faces():
    img.draw_rect(x, y, w, h)
img.save("faces.jpg")
```

Augment an image while keeping its boxes aligned:

```python
from imazing import AnnotatedImage, AnnotationSet, BoundingBox, Compose, Transform, Uniform

sample = AnnotatedImage(
    "photo.jpg",
    AnnotationSet(boxes=[BoundingBox(40, 30, 120, 90, label="cat")]),
)
augment = Compose(
    [Transform("flip", p=0.5), Transform("rotate", angle=Uniform(-15, 15))],
    seed=42,
)
result = augment(sample.clone())
```

Convert a dataset from COCO to YOLO:

```python
from imazing import Dataset

dataset = Dataset.from_coco("images/", "annotations.json").drop_invalid()
train, val, test = dataset.split(0.8, 0.1, 0.1, seed=42)
train.to_yolo("yolo/train", class_names=["cat", "dog"])
```

```bash
imazing info photo.jpg
imazing resize photo.jpg out.jpg --width 800
imazing faces group.jpg faces.jpg
imazing ocr screenshot.png      # needs the ocr extra
imazing qr ticket.png           # needs the qr extra
imazing --help
```

For development: `pip install -e ".[dev]"`, then `pytest -q`.

## How it fits together

```mermaid
flowchart LR
    A[image: file, URL, bytes, base64, or array] --> B(Imazing)
    B --> C[chain transforms]
    C --> D[detect and analyze]
    D --> E[save or export]
```

One object, one entry point. What happens between B and E is just method calls, in whatever order the pipeline needs.

### Image processing

**Input → Rotation → HSV conversion → Edge detection**

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/image.webp" width="100%" alt="Original input image">
      <br><sub>1. Input</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/output-rotate.webp" width="100%" alt="Rotated image">
      <br><sub>2. Rotation</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/output-color.webp" width="100%" alt="Image converted to HSV">
      <br><sub>3. HSV conversion</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/output-edges.webp" width="100%" alt="Edge detection result">
      <br><sub>4. Edge detection</sub>
    </td>
  </tr>
</table>

### OCR

Extract text from images with a single call:

<table>
  <tr>
    <td align="center" bgcolor="#161b22">
      <img src="assets/ocr.webp"
           width="560"
           alt="Imazing OCR demonstration">
    </td>
  </tr>
</table>

## Good to know

- Images use OpenCV's **BGR** channel order, so `(0, 0, 255)` is red.
- Methods modify the image **in place**. Call `clone()` to keep the original.
- Pass file paths as strings: `Imazing(str(path))`.
- `flip(vertical=True)` flips both axes. For vertical only, use `flip(horizontal=False, vertical=True)`.
- After `segment_threshold()` or `detect_edges()`, set `img.color_space = "GRAY"` before further analysis.

The [API reference](docs/API.md) documents these and other edge cases.

## Tech stack

Python 3.10+, built on OpenCV and NumPy. Requests for network loading, Typer for the CLI. Optional: Tesseract OCR, pyzbar (QR/barcode), PyAutoGUI (screen, clipboard, webcam capture), Pillow. Tested with pytest.

## Status

Stable, v1.0.0. Packaged library and CLI, CI across Python 3.10 to 3.12, full docs and changelog, 137 passing tests.

---

<table>
  <tr>
    <td align="center">
      <img src="assets/qr-repo.svg" height="140" alt="QR code linking to the imazing GitHub repository">
      <br>
      <sub>QR code</sub>
    </td>
    <td align="center">
      <img src="assets/qr-decoded.webp" height="140" alt="Image decoded from the QR code">
      <br>
      <sub>Decoded image</sub>
    </td>
  </tr>
</table>

That QR code decodes just like any other: `imazing qr screenshot.png`.

---

## Development

```bash
git clone https://github.com/MeetRVyas/imazing
cd imazing
pip install -e ".[dev,full]"
pytest -q
```

## Contributing

Issues and PRs welcome. Run `pytest -q` before opening one.

## License

MIT. See [LICENSE](LICENSE).
