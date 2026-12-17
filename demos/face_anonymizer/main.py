#!/usr/bin/env python3
"""
imazing · face-aware photo anonymization demo (v2: region-aware API)
=============================================

    pip install imazing scikit-image pillow
    python main.py                       # built-in NASA sample
    python main.py --sample crowd        # multi-face stress test
    python main.py --sample crowd --min-neighbors 8   # drop Haar false positives
    python main.py --image group.jpg --mode pixelate

What it does
------------
1. Loads a photo                         -> Imazing(...)
2. Finds every face (Haar cascade)       -> Imazing.detect_faces()
3. Wraps the rectangles as annotations   -> BoundingBox / AnnotationSet / AnnotatedImage
4. Anonymizes each face four ways        -> blur / pixelate / ... with region=, draw_circle
5. Re-scans its own output               -> proves how many faces are still detectable
6. Sweeps blur strength                  -> shows how weak blur fails
7. Exports: anonymized photo, contact sheet, animated "scan -> dissolve" GIF

scikit-image is only used for the built-in sample photo, Pillow only for the GIF.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from imazing import AnnotatedImage, AnnotationSet, BoundingBox, Imazing

Rect = tuple[int, int, int, int]  # x, y, w, h  (what detect_faces() returns per face)

# BGR colours
GREEN, RED, AMBER, WHITE, INK = (96, 220, 110), (70, 70, 240), (40, 190, 255), (245, 245, 245), (26, 24, 22)


# --------------------------------------------------------------------------- #
#  Detection -> annotations
# --------------------------------------------------------------------------- #
_TUNING: dict = {}    # filled from the command line, e.g. {"min_neighbors": 8}


def detect(im: Imazing, tuned: bool = False) -> list[Rect]:
    """detect_faces() always returns an (N, 4) array now -- (0, 4) when nothing is found.

    `tuned` applies the command-line tuning. Re-scans of anonymized output deliberately use the
    library defaults instead: a privacy check should never be *less* sensitive than the first pass.
    """
    rects = [tuple(int(v) for v in r) for r in im.detect_faces(**(_TUNING if tuned else {}))]
    return sorted(rects, key=lambda r: (r[0], r[1]))


def to_annotations(rects: list[Rect]) -> AnnotationSet:
    aset = AnnotationSet()
    for i, (x, y, w, h) in enumerate(rects, 1):
        aset.add(BoundingBox(x, y, w, h, label=f"FACE #{i}"))
    return aset


# --------------------------------------------------------------------------- #
#  Anonymizing: one region-aware imazing call per style
# --------------------------------------------------------------------------- #
MODES = ("gaussian", "pixelate", "blackout", "smiley")
SOFT = dict(shape="ellipse", feather=0.25, expand=0.28)   # soft oval, a bit bigger than Haar's tight box
EXPAND = SOFT["expand"]


def odd(n: float) -> int:
    n = int(n)
    return n if n % 2 else n + 1


def anonymize(im: Imazing, rects: list[Rect], mode: str = "gaussian", ksize: int | None = None) -> Imazing:
    """Return a copy of `im` with every face in `rects` anonymized.

    Every style is a single call thanks to the region= keyword: no cropping, no masks, no blending.
    """
    out = im.clone()
    if mode == "pixelate":
        out.pixelate(9, region=rects, **SOFT)                      # blocks are relative to each face
    elif mode == "gaussian":
        for r in rects:                                            # kernel scaled to each face's size
            out.blur("gaussian", odd(max(9, r[2] * 0.95)), region=r, **SOFT)
    elif mode == "naive":                                          # fixed kernel, same for every face
        out.blur("gaussian", ksize, region=rects, **SOFT)
    elif mode == "blackout":
        out.adjust_brightness_contrast(alpha=0, beta=0, region=rects, expand=EXPAND)   # alpha=0 -> pure black
    elif mode == "smiley":
        for x, y, w, h in rects:                                   # drawn straight onto the photo
            _draw_smiley(out, x + w // 2, y + h // 2, max(4, int(max(w, h) * 0.62)))
    else:
        raise ValueError(mode)
    return out


def _draw_smiley(im: Imazing, cx: int, cy: int, r: int) -> None:
    im.draw_circle(cx, cy, r, color=(0, 205, 255), thickness=-1)                       # face
    im.draw_circle(cx, cy, r, color=(20, 90, 150), thickness=max(1, r // 16))          # rim
    for sx in (-1, 1):                                                                 # eyes
        im.draw_circle(cx + sx * int(r * 0.37), cy - int(r * 0.22), max(2, r // 8), (35, 30, 30), -1)
    for t in np.linspace(math.radians(25), math.radians(155), 26):                     # smile (dots on an arc)
        im.draw_circle(cx + int(r * 0.56 * math.cos(t)), cy + int(r * 0.12 + r * 0.46 * math.sin(t)),
                       max(1, r // 15), (35, 30, 30), -1)


# --------------------------------------------------------------------------- #
#  Sample photos
# --------------------------------------------------------------------------- #
def astronaut_bgr() -> np.ndarray:
    try:
        from skimage import data
    except ImportError:
        sys.exit("The built-in sample needs scikit-image (pip install scikit-image),\n"
                 "or pass your own photo with --image PATH_OR_URL.")
    return np.ascontiguousarray(data.astronaut()[:, :, ::-1])  # RGB -> BGR


def build_crowd(src: np.ndarray) -> np.ndarray:
    """Synthetic multi-face scene: the same NASA photo tiled at different scales/positions."""
    H, W = 640, 1100
    grad = np.linspace(0, 1, H)[:, None, None]
    canvas = np.broadcast_to(np.array([62, 42, 28]) * (1 - grad) + np.array([150, 118, 78]) * grad,
                             (H, W, 3)).astype(np.uint8).copy()
    tiles = [(1.00, 10, 40, False, 1.0), (0.72, 470, 20, True, 0.92), (0.55, 820, 60, False, 1.08),
             (0.60, 330, 380, False, 0.95), (0.45, 700, 400, True, 1.05), (0.50, 940, 330, False, 0.9)]
    for scale, x, y, flip, gain in tiles:
        t = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        t = cv2.convertScaleAbs(t[:, ::-1] if flip else t, alpha=gain)
        h, w = t.shape[:2]
        x1, y1 = min(W, x + w), min(H, y + h)
        canvas[y:y1, x:x1] = t[: y1 - y, : x1 - x]
    return canvas


def load_input(args, out_dir: Path) -> tuple[Imazing, str]:
    if args.image:
        return Imazing(args.image), args.image            # file path, URL, base64... all fine
    src = astronaut_bgr()
    frame, name = (build_crowd(src), "crowd") if args.sample == "crowd" else (src, "astronaut")
    path = out_dir / f"sample_{name}.png"
    Imazing(frame).save(str(path))
    return Imazing(str(path)), str(path)


# --------------------------------------------------------------------------- #
#  Contact sheet
# --------------------------------------------------------------------------- #
def text_width(text: str, size: float) -> int:
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]


def make_panel(img: Imazing, aset: AnnotationSet, title: str, verdict: str, verdict_color,
               box_color=None, width: int = 460) -> Imazing:
    # AnnotatedImage keeps every box aligned with the pixels through resize() and pad().
    ann = AnnotatedImage(img.clone(), aset.copy()).resize(width=width)
    if box_color is not None:
        for b in ann.annotations.boxes:
            ann.draw_rect(int(b.x), int(b.y), int(b.width), int(b.height), color=box_color, thickness=2)
    ann.pad(top=36, bottom=0, left=0, right=0, color=INK)
    ann.draw_text(title, 10, 24, size=0.58, color=WHITE)
    ann.draw_text(verdict, ann.shape[1] - text_width(verdict, 0.5) - 10, 24, size=0.5, color=verdict_color)
    return ann.image.pad(3, 3, 3, 3, color=INK)


def make_contact_sheet(original, rects, results, remaining, naive, naive_remaining, out_path: Path,
                       emoji_hit: bool = False):
    aset = to_annotations(rects)
    verdict = lambda n: (f"re-scan: {n} face{'s' * (n != 1)}", GREEN if n == 0 else AMBER)
    panels = [make_panel(original, aset, "ORIGINAL | detect_faces()", f"{len(rects)} found", AMBER, GREEN)]
    for mode, img in results.items():
        v = ("re-scan: the emoji itself", AMBER) if (mode == "smiley" and emoji_hit) else verdict(remaining[mode])
        panels.append(make_panel(img, aset, f"{mode.upper()}", *v))
    panels.append(make_panel(naive, to_annotations(detect(naive)), "NAIVE | blur(ksize=5)",
                             f"re-scan: {naive_remaining} still found", RED if naive_remaining else GREEN,
                             box_color=RED))
    cols = 3
    while len(panels) % cols:
        panels.append(Imazing(np.full_like(panels[0].image, INK)))
    rows = [np.hstack([p.image for p in panels[i:i + cols]]) for i in range(0, len(panels), cols)]
    sheet = Imazing(np.vstack(rows)).pad(top=58, bottom=0, left=0, right=0, color=INK)
    sheet.draw_text("imazing  /  face-aware anonymization", 18, 38, size=0.9, color=WHITE, thickness=2)
    sub = "load > detect_faces > blur / pixelate / blackout / draw > re-scan > save"
    sheet.draw_text(sub, sheet.shape[1] - text_width(sub, 0.5) - 18, 36, size=0.5, color=(170, 170, 170))
    sheet.save(str(out_path))


# --------------------------------------------------------------------------- #
#  Animated GIF: scan -> lock -> dissolve
# --------------------------------------------------------------------------- #
def make_gif(original: Imazing, rects, anon: Imazing, mode: str, remaining: int, out_path: Path, width: int = 460):
    try:
        from PIL import Image
    except ImportError:
        print("  (skipping GIF: pip install pillow)")
        return

    base = AnnotatedImage(original.clone(), to_annotations(rects)).resize(width=width)
    after = anon.clone().resize(width=width)
    boxes, (H, W) = base.annotations.boxes, base.image.shape[:2]

    def boxed(frame: Imazing, which) -> Imazing:
        for b in which:
            frame.draw_rect(int(b.x), int(b.y), int(b.width), int(b.height), color=GREEN, thickness=2)
            frame.draw_text(b.label, int(b.x), max(14, int(b.y) - 6), size=0.45, color=GREEN)
        return frame

    def caption(frame: Imazing, text: str, color=WHITE) -> Imazing:
        frame.pad(0, 42, 0, 0, color=INK)
        frame.draw_text(text, 14, frame.shape[0] - 15, size=0.58, color=color)
        return frame

    frames: list[tuple[Imazing, int]] = []
    for _ in range(5):
        frames.append((caption(base.image.clone(), "1/4  Imazing(photo)  ->  loaded"), 90))

    for sx in np.linspace(0, W, 16):                                    # the scanner sweep
        f = base.image.clone()
        seen = [b for b in boxes if b.x + b.width / 2 <= sx]
        boxed(f, seen)
        trail = f.clone().draw_rect(int(sx) - 34, 0, 34, H, color=(255, 200, 0), thickness=-1)
        f.overlay_image(trail, 0, 0, alpha=0.22).draw_rect(int(sx) - 1, 0, 3, H, color=(255, 230, 120), thickness=-1)
        frames.append((caption(f, f"2/4  detect_faces()  ->  {len(seen)} found"), 55))

    locked = boxed(base.image.clone(), boxes)
    for _ in range(6):
        frames.append((caption(locked.clone(), f"2/4  {len(boxes)} face(s) locked  (Haar cascade)", GREEN), 90))

    for a in np.linspace(0.12, 1.0, 8):                                 # dissolve into the anonymized frame
        frames.append((caption(locked.clone().overlay_image(after, 0, 0, alpha=float(a)),
                               f"3/4  anonymizing  ({mode})", AMBER), 70))

    ok = remaining == 0
    for _ in range(14):
        frames.append((caption(after.clone(), f"4/4  re-scan  ->  {remaining} face(s) detected" + ("   OK" if ok else ""),
                               GREEN if ok else AMBER), 110))

    pil = [Image.fromarray(np.ascontiguousarray(f.image[:, :, ::-1])).quantize(
        colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f, _ in frames]
    pil[0].save(out_path, save_all=True, append_images=pil[1:], duration=[d for _, d in frames],
                loop=0, optimize=True, disposal=2)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def bar(n: int, total: int) -> str:
    return "█" * max(0, min(24, round(24 * n / max(total, 1)))) or "·"


def main():
    p = argparse.ArgumentParser(description="Face-aware photo anonymization, powered by imazing.")
    p.add_argument("--image", help="path or URL of your own photo")
    p.add_argument("--sample", choices=["astronaut", "crowd"], default="astronaut",
                   help="built-in photo when --image is omitted (crowd = multi-face stress test)")
    p.add_argument("--mode", choices=list(MODES), default="gaussian", help="style of the final saved photo")
    p.add_argument("--out", default="demo_output", help="output folder")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--min-neighbors", type=int, help="detector strictness (default 4); raise to cut false positives")
    p.add_argument("--min-size", type=int, help="ignore faces smaller than this many pixels")
    args = p.parse_args()
    _TUNING.update({k: v for k, v in (("min_neighbors", args.min_neighbors), ("min_size", args.min_size)) if v is not None})

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    im, src = load_input(args, out)
    im.convert_color("BGR")                                   # normalise gray / BGRA inputs
    h, w = im.shape[:2]
    print(f"\n  imazing face-anonymizer demo\n  {'-' * 52}\n  input   {src}  ({w}x{h})")

    t0 = time.perf_counter()
    rects = detect(im, tuned=True)
    print(f"  detect  {len(rects)} face(s) in {(time.perf_counter() - t0) * 1000:.0f} ms"
          + (f"   (tuning: {_TUNING})" if _TUNING else ""))
    for i, (x, y, fw, fh) in enumerate(rects, 1):
        print(f"            #{i}  x={x:<5} y={y:<5} w={fw:<4} h={fh}")
    if not rects:
        print("\n  No faces found - nothing to anonymize. Try a clearer, front-facing photo.\n")
        return

    results = {name: anonymize(im, rects, name) for name in MODES}
    naive = anonymize(im, rects, "naive", ksize=5)
    pads = [(x - w * EXPAND, y - h * EXPAND, w * (1 + 2 * EXPAND), h * (1 + 2 * EXPAND)) for x, y, w, h in rects]
    on_region = lambda d: any(px <= d[0] + d[2] / 2 <= px + pw and py <= d[1] + d[3] / 2 <= py + ph
                              for px, py, pw, ph in pads)

    def rescan(img: Imazing) -> tuple[int, int]:
        """(detections at the anonymized spots, detections elsewhere), at library-default sensitivity."""
        found = detect(img)
        inside = sum(1 for d in found if on_region(d))
        return inside, len(found) - inside

    scans = {name: rescan(img) for name, img in results.items()}
    remaining = {name: s[0] for name, s in scans.items()}
    elsewhere = {name: s[1] for name, s in scans.items()}
    naive_remaining = rescan(naive)[0]

    print(f"\n  re-scan of each anonymized image  (started with {len(rects)})")
    emoji_hit = remaining["smiley"] > 0          # `remaining` only counts detections at the anonymized spots
    for name, n in remaining.items():
        note = "OK" if n == 0 else "<-- something still looks like a face"
        if elsewhere[name]:
            note += f"   (+{elsewhere[name]} elsewhere, outside the anonymized areas - not counted)"
        if name == "smiley" and emoji_hit:
            note = "<-- the hit sits on the emoji (Haar reads it as a face); the real face is gone"
        print(f"    {name:<10} {n} face(s) detected   {note}")
    print(f"    {'blur k=5':<10} {naive_remaining} face(s) detected   {'OK' if naive_remaining == 0 else '<-- naive blur does not hide faces'}")

    print("\n  blur-strength sweep (fixed gaussian kernel on every face)")
    for k in (3, 5, 9, 15, 25, 41, 61, 91):
        n = rescan(anonymize(im, rects, "naive", ksize=k))[0]
        print(f"    ksize {k:>3}   {bar(n, len(rects)):<24} {n} detected")

    final = results[args.mode]
    photo, sheet, gif = out / "anonymized.jpg", out / "contact_sheet.png", out / "anonymize_demo.gif"
    final.save(str(photo), quality=95)
    make_contact_sheet(im, rects, results, remaining, naive, naive_remaining, sheet, emoji_hit)
    if not args.no_gif:
        make_gif(im, rects, final, args.mode, remaining[args.mode], gif)

    print(f"\n  saved   {photo}\n          {sheet}" + ("" if args.no_gif else f"\n          {gif}") + "\n")


if __name__ == "__main__":
    main()
