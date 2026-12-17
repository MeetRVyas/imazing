from __future__ import annotations

import cv2
import numpy as np

from ._validation import requires_image, as_gray


class AnalysisMixin:
    """Handles Statistics and Metadata"""

    @requires_image
    def get_stats(self):
        """Returns basic statistics."""
        return {
            "width": self.image.shape[1],
            "height": self.image.shape[0],
            "channels": self.channels,
            "mean": np.mean(self.image),
            "std": np.std(self.image),
            "min": np.min(self.image),
            "max": np.max(self.image)
        }

    @requires_image
    def compute_hash(self, size=8, interpolation=cv2.INTER_AREA):
        """Perceptive hash for duplicate detection (aHash).

        The image is shrunk to ``size`` x ``size`` with area averaging, which is what keeps the
        hash stable under small rotations, resizes and recompression. Pass
        ``interpolation=cv2.INTER_LINEAR`` to reproduce hashes made by imazing <= 1.0.1, which
        sampled the image sparsely and drifted far more.
        """
        resized = cv2.resize(self.image, (size, size), interpolation=interpolation)
        gray = as_gray(resized, self.color_space)
        avg = gray.mean()
        diff = gray > avg
        return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

    @requires_image
    def inspect(self, out_dir : str = "inspect"):
        from pathlib import Path
        out = Path(out_dir)
        out.mkdir(parents = True, exist_ok = True)

        # stats = self.get_stats()
        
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
            report["ocr"] = {
                "available": False,
                "error": str(exc),
            }

        # QR/barcode detection.
        try:
            codes = self.decode_qr_barcode()
            report["codes"] = codes
        except Exception:
            report["codes"] = []

        # Face detection, useful when validating screenshots/profile pages.
        try:
            faces = self.detect_faces()
            report["faces"] = len(faces)
        except Exception:
            report["faces"] = None

        import json
    
        # Machine-readable report
        (out / "report.json").write_text(
            json.dumps(report, indent=2, default=str)
        )

        # Original diagnostics
        self.clone().convert_color("gray").save(out / "gray.png")
        self.clone().detect_edges(method="canny").save(out / "edges.png")
        self.clone().resize(width=1200).save(out / "annotated.png")

        print("\n=== IMAZING VISUAL DEBUGGER ===")
        print(f"File:       {self.source}")
        print(f"Channels:   {report['channels']}")
        print(f"Faces:      {report['faces']}")
        print(f"QR/Codes:   {len(report['codes'])}")
        print(f"OCR chars:  {report['ocr'].get('characters', 0)}")
        print(f"Hash:       {report['hash']}")

        print(f"\nDiagnostics written to: {str(out)}/")

        return self, report