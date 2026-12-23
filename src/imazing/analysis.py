from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from ._validation import as_gray, positive_int, requires_image

logger = logging.getLogger(__name__)


def _py(value):
    """NumPy scalar -> plain Python number (so reports are JSON-serialisable)."""
    return value.item() if isinstance(value, np.generic) else value


class AnalysisMixin:
    """Handles Statistics and Metadata"""

    @requires_image
    def get_stats(self):
        """Returns basic statistics as plain Python numbers (JSON-serialisable)."""
        return {
            "width": int(self.image.shape[1]),
            "height": int(self.image.shape[0]),
            "channels": int(self.channels),
            "mean": float(np.mean(self.image)),
            "std": float(np.std(self.image)),
            "min": _py(np.min(self.image)),
            "max": _py(np.max(self.image)),
        }

    @requires_image
    def compute_hash(self, size=8, interpolation=cv2.INTER_AREA):
        """Perceptive hash for duplicate detection (aHash).

        The image is shrunk with area averaging so the hash describes the
        whole picture and stays stable across resolutions (point-sampling a
        large image down to 8x8 reads only a handful of pixels, so a resized
        copy of the same picture would hash differently). Pass
        ``interpolation=cv2.INTER_LINEAR`` to reproduce hashes made by 1.0.1.
        """
        size = positive_int(size, "size")
        resized = cv2.resize(self.image, (size, size), interpolation=interpolation)
        gray = as_gray(resized, self.color_space)
        avg = gray.mean()
        diff = gray > avg
        return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

    @requires_image
    def inspect(self, out_dir: str = "inspect", verbose: bool = True):
        """Writes a diagnostics bundle to ``out_dir`` and returns ``(self, report)``.

        Files: ``report.json`` (stats, hash, OCR text, codes, face count),
        ``gray.png``, ``edges.png`` and ``annotated.png`` (faces and codes
        outlined; downscaled to 1200px wide if larger). With ``verbose=False``
        nothing is printed.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        report = {
            "source": self.source,
            **self.get_stats(),
            "color_space": self.color_space,
            "hash": self.compute_hash(),
        }

        # OCR: useful for checking whether expected UI text exists.
        try:
            text = self.ocr_text()
            report["ocr"] = {
                "text": text,
                "characters": len(text),
            }
        except Exception as exc:
            logger.debug("inspect(): OCR unavailable", exc_info=True)
            report["ocr"] = {
                "available": False,
                "error": str(exc),
            }

        # QR/barcode detection.
        try:
            codes = self.decode_qr_barcode()
            report["codes"] = [
                {**c, "rect": list(c["rect"])} for c in codes
            ]
        except Exception:
            logger.debug("inspect(): code detection unavailable", exc_info=True)
            codes = []
            report["codes"] = []

        # Face detection, useful when validating screenshots/profile pages.
        try:
            faces = self.detect_faces()
            report["faces"] = len(faces)
        except Exception:
            logger.debug("inspect(): face detection unavailable", exc_info=True)
            faces = []
            report["faces"] = None

        # Machine-readable report
        (out / "report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )

        # Original diagnostics
        self.clone().convert_color("gray").save(out / "gray.png")
        self.clone().detect_edges(method="canny").save(out / "edges.png")

        # Annotated overview: outline what was detected.
        annotated = self.clone()
        if annotated.color_space not in ("BGR", "BGRA"):
            annotated.convert_color("BGR")  # so the coloured outlines are visible
        for (x, y, w, h) in faces:
            annotated.draw_rect(x, y, w, h, color=(0, 255, 0), thickness=2)
        for code in codes:
            left, top, width, height = code["rect"]
            annotated.draw_rect(left, top, width, height, color=(0, 0, 255), thickness=2)
        if annotated.image.shape[1] > 1200:
            annotated.resize(width=1200)
        annotated.save(out / "annotated.png")

        if verbose:
            print("\n=== IMAZING VISUAL DEBUGGER ===")
            print(f"File:       {self.source}")
            print(f"Channels:   {report['channels']}")
            print(f"Faces:      {report['faces']}")
            print(f"QR/Codes:   {len(report['codes'])}")
            print(f"OCR chars:  {report['ocr'].get('characters', 0)}")
            print(f"Hash:       {report['hash']}")

            print(f"\nDiagnostics written to: {str(out)}/")

        return self, report
