#!/usr/bin/env python3
"""
Builds three test specimens for autopsy.py, using imazing for every image operation.

    pip install imazing
    python make_specimens.py          # writes ./specimens/{clean,damaged,badge}

  clean    the untouched public-domain NASA photo (loaded straight from a URL)
  damaged  the same photo, deliberately made sick: dim, flat, out of focus and over-compressed
  badge    a composite with a face, printed text and a QR code in one frame
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from imazing import Imazing

PHOTO_URL = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/"
    "v0.22.0/skimage/data/astronaut.png"
)
REPO_URL = "https://github.com/MeetRVyas/imazing"
INK = (143, 62, 74)  # BGR


def make_badge(photo: Imazing) -> Imazing:
    qr = cv2.QRCodeEncoder.create().encode(REPO_URL)
    qr = cv2.resize(qr, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    code = Imazing(qr).convert_color("BGR").pad(24, 24, 24, 24, color=(255, 255, 255))

    badge = Imazing(np.full((640, 1100, 3), 244, np.uint8))
    badge.draw_rect(10, 10, 1080, 620, color=INK, thickness=4)
    badge.overlay_image(photo.clone().resize(width=480), x=40, y=80, alpha=1.0)
    badge.draw_text("FIELD BADGE 0042", 540, 120, size=1.4, color=INK, thickness=3)
    badge.draw_text("Role: Flight Engineer", 540, 190, size=0.9, color=(40, 40, 40), thickness=2)
    badge.draw_text("Clearance: ALPHA", 540, 235, size=0.9, color=(40, 40, 40), thickness=2)
    badge.draw_text("Valid thru: 2026-12-31", 540, 280, size=0.9, color=(40, 40, 40), thickness=2)
    badge.overlay_image(code, x=560, y=330, alpha=1.0)
    return badge


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "specimens")
    out.mkdir(parents=True, exist_ok=True)

    photo = Imazing(PHOTO_URL)  # the URL loader does the download
    photo.clone().save(out / "clean.png")

    (
        photo.clone()
        .adjust_brightness_contrast(alpha=0.45, beta=-5)   # underexposed and flat
        .blur("gaussian", ksize=9)                          # out of focus
        .save(out / "damaged.jpg", quality=30)              # blocky compression on top
    )

    make_badge(photo).save(out / "badge.png")
    print(f"Wrote clean.png, damaged.jpg and badge.png to {out.resolve()}")


if __name__ == "__main__":
    main()
