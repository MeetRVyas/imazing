<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="imazing: a chainable API for Python computer vision" src="assets/banner-light.svg" width="100%">
</picture>

<p align="center">
**load → transform → detect → save, one call each, no boilerplate glue in between.**
</p>

<div align = "center">

[![PyPI](https://img.shields.io/pypi/v/imazing?style=for-the-badge&logo=pypi&logoColor=white&labelColor=000000&color=ffffff)](https://pypi.org/project/imazing/) [![Python versions](https://img.shields.io/pypi/pyversions/imazing?style=for-the-badge&logo=python&logoColor=white&labelColor=000000&color=ffffff)](https://pypi.org/project/imazing/) [![CI](https://img.shields.io/github/actions/workflow/status/MeetRVyas/imazing/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI&labelColor=000000)](https://github.com/MeetRVyas/imazing/actions/workflows/ci.yml)

[![License: MIT](https://img.shields.io/github/license/MeetRVyas/imazing?style=for-the-badge&logo=opensourceinitiative&logoColor=white&label=License&labelColor=000000&color=ffffff)](LICENSE) [![OpenCV](https://img.shields.io/badge/OpenCV-000000?style=for-the-badge&logo=opencv&logoColor=ffffff)](https://opencv.org/)

[Quick start](#quick-start) · [Demos](#demos) · [API reference](docs/API.md) · [Guides](docs/guides/)

</div>

`imazing` is a Python computer-vision library built on OpenCV and NumPy. It brings image loading, transformations, filtering, detection, analysis, annotations, augmentation, datasets and video into a consistent API, with a CLI for common jobs.

The goal is simple: **load an image once, compose operations, and get the result without repeatedly wiring OpenCV calls together.**

## Quick start

```bash
pip install imazing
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

Operations that transform or draw on an image modify it **in place** and return the same object, so they can be chained. Use `clone()` when you need to preserve the original. Methods that return results or write output, such as `detect_faces()`, `ocr_text()` and `save()`, end the chain.

### Region-aware processing

Apply supported filters and adjustments only to selected regions. Regions can be rectangles or ellipses, with optional feathering and expansion.

```python
from imazing import Imazing

image = Imazing("group.jpg")
faces = image.detect_faces()

if len(faces):
    image.pixelate(
        9,
        region=faces,
        shape="ellipse",
        feather=0.25,
        expand=0.28,
    )

image.save("anonymized.jpg")
```

### Whole tasks in one line

```python
from imazing.apps import anonymize_video, detect_motion, scan_document, stitch

scan_document("receipt.jpg", mode="bw").save("flat.png")
anonymize_video("street.mp4", "safe.mp4")
stitch(["left.jpg", "right.jpg"]).save("wide.jpg")
events = detect_motion("cctv.mp4")
```

Also: screenshot diffs, contact sheets, ArUco markers, camera calibration, colour finding and blur filtering for datasets. See the [apps guide](docs/guides/apps.md).

## Demos

These examples show the library at two levels: individual image operations and complete applications built by composing them.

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

## Documentation

| Page | Covers |
|---|---|
| [API reference](https://github.com/MeetRVyas/imazing/blob/main/docs/API.md) | Loading, transforms, filters, detection, drawing, analysis |
| [Apps](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/apps.md) | Scanner, anonymizer, diff, motion, panorama, markers, calibration |
| [Annotations](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/annotations.md) | Boxes, polygons, keypoints, masks, `AnnotatedImage` |
| [Pipelines](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/pipelines.md) | Reproducible random augmentation |
| [Datasets](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/datasets.md) | COCO, YOLO, Pascal VOC, mask and class folders |
| [Video](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/video.md) | Reading and writing frames |
| [Command line](https://github.com/MeetRVyas/imazing/blob/main/docs/guides/cli.md) | The `imazing` command |

Images use OpenCV's **BGR** channel order, and methods modify the image **in place**. Call `clone()` to keep the original.

## Tech stack

Python 3.10+, built on OpenCV and NumPy. Requests for network loading, Typer for the CLI. Optional: Tesseract OCR, pyzbar (QR/barcode), PyAutoGUI (screen, clipboard, webcam capture), Pillow. Tested with pytest.

## Status

Stable, v1.4.0. Packaged library and CLI, CI across Python 3.10 to 3.12.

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