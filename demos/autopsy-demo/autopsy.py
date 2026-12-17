#!/usr/bin/env python3
"""
Image Autopsy: one image in, one case file out.

Runs seven analysis passes over an arbitrary image using the published `imazing`
package for every image operation (numpy/OpenCV only do the arithmetic), then writes
a self-contained HTML report plus a JSON dump of every number in it.

    pip install "imazing[ocr,qr]"
    python autopsy.py                       # built-in sample, loaded from a URL
    python autopsy.py photo.jpg --open      # any local file
    python autopsy.py https://example.com/pic.png

OCR needs the Tesseract binary and QR/barcodes need zbar; a pass that can't run
is reported as unavailable instead of stopping the autopsy.
"""
from __future__ import annotations

import argparse
import colorsys
import functools
import html
import inspect
import json
import math
import re
import sys
import tempfile
import time
import webbrowser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import imazing
from imazing import (AnnotatedImage, AnnotationSet, BoundingBox, Compose,
                     Imazing, ImazingError, Transform)

DEFAULT_SOURCE = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/"
    "v0.22.0/skimage/data/astronaut.png"
)
PINK = (126, 69, 214)    # BGR of the report's accent colour
CALLS: Counter = Counter()
TIMINGS: dict[str, float] = {}


# ----------------------------------------------------------------- plumbing

def instrument() -> None:
    """Count every public Imazing call, so the report can show how much work the library did."""
    for name, fn in inspect.getmembers(Imazing, inspect.isfunction):
        if name.startswith("_"):
            continue

        def wrap(fn=fn, name=name):
            @functools.wraps(fn)
            def inner(self, *a, **k):
                CALLS[name] += 1
                return fn(self, *a, **k)
            return inner

        setattr(Imazing, name, wrap())


@contextmanager
def timed(name: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        TIMINGS[name] = time.perf_counter() - t


def encode(img: Imazing, fmt: str = ".webp", quality: int = 72) -> str:
    """Data URI via Imazing's own exporter. Newer imazing accepts `quality`, which keeps the
    report a third of the size; 1.0.1 doesn't, so fall back to its encoder default."""
    try:
        return img.to_base64(fmt, quality=quality)
    except TypeError:
        return img.to_base64(fmt)


def thumb(arr: np.ndarray, width: int, fmt: str = ".webp") -> str:
    """Any array -> small data URI."""
    return encode(Imazing(arr).resize(width=width), fmt)


def heavy_noise(img: Imazing) -> Imazing:
    """Gaussian noise strong enough to hurt. Newer imazing defaults to a moderate 0.01 variance
    and takes `amount`; 1.0.1 had no parameter and always used 0.1, so this is the same there."""
    try:
        return img.add_noise("gaussian", amount=0.1)
    except TypeError:
        return img.add_noise("gaussian")


def heat_overlay(base: np.ndarray, field: np.ndarray, cmap: int, alpha: float = 0.62) -> np.ndarray:
    """Colour-map a coarse 2-D field and blend it over a dimmed copy of the image."""
    h, w = base.shape[:2]
    f = cv2.resize(field.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    f = np.clip((f - f.min()) / (np.ptp(f) + 1e-6) * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(f, cmap)
    return (Imazing(base).adjust_brightness_contrast(alpha=0.55)
            .overlay_image(heat, 0, 0, alpha=alpha).to_numpy())


def words_in(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text)


# -------------------------------------------------------------------- intake

def load_specimen(source: str, max_edge: int):
    raw = Imazing(source)                      # path, URL, data URI, bytes: imazing sorts it out
    meta = dict(raw.metadata)
    arr = raw.to_numpy()
    if arr.dtype != np.uint8:                  # 16-bit TIFF/PNG and friends
        arr = cv2.convertScaleAbs(arr, alpha=255.0 / max(1, int(arr.max())))
    specimen = Imazing(arr)
    if specimen.color_space != "BGR":          # GRAY / BGRA -> BGR so every pass sees 3 channels
        specimen.convert_color("BGR")
    work = specimen.clone()
    h, w = work.shape[:2]
    if max(h, w) > max_edge:
        work.resize(width=max(1, int(w * max_edge / max(h, w))))
    return meta, specimen, work


# -------------------------------------------------------------------- passes

def pass_vitals(C):
    sp, meta = C["specimen"], C["meta"]
    st, hv = sp.get_stats(), sp.compute_hash()
    w, h = meta["width"], meta["height"]
    g = math.gcd(w, h)
    aspect = f"{w // g}:{h // g}" if max(w, h) // g <= 32 else f"{w / h:.2f}:1"
    size = None
    if not C["source"].startswith(("http://", "https://", "data:")):
        try:
            size = Path(C["source"]).stat().st_size
        except OSError:
            pass
    return dict(width=w, height=h, megapixels=round(w * h / 1e6, 2), aspect=aspect,
                channels=meta["channels"], color_space=meta["color_space"], dtype=meta["dtype"],
                has_alpha=meta["has_alpha"], file_bytes=size,
                mean=round(float(st["mean"]), 1), std=round(float(st["std"]), 1),
                min=int(st["min"]), max=int(st["max"]), hash=hv, hash_hex=f"{hv:016x}")


def pass_color(C):
    work, gray = C["work"], C["gray"]
    bgr = work.to_numpy()
    hsv = work.clone().convert_color("HSV").to_numpy()
    lab = work.clone().convert_color("LAB").to_numpy()

    lightness = float(lab[..., 0].mean() / 2.55)
    p1, p99 = (float(v) for v in np.percentile(gray, [1, 99]))
    b, g, r = (c.astype(np.float32) for c in cv2.split(bgr))
    rg, yb = r - g, 0.5 * (r + g) - b          # Hasler & Suesstrunk colourfulness
    colorful = math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean())

    px = work.clone().resize(width=64).to_numpy().reshape(-1, 3).astype(np.float32)
    k = min(6, len(px))
    cv2.setRNGSeed(7)
    _, labels, centers = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                    3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    palette = [dict(hex="#%02x%02x%02x" % tuple(int(v) for v in centers[i][::-1]),
                    share=round(float(counts[i] / counts.sum()), 4)) for i in np.argsort(-counts)]

    def hist64(ch):
        return np.bincount(ch.ravel(), minlength=256).astype(np.float32).reshape(64, 4).sum(1)
    hists = {"b": hist64(bgr[..., 0]), "g": hist64(bgr[..., 1]), "r": hist64(bgr[..., 2]), "l": hist64(gray)}
    top = max(float(np.percentile(v, 98)) for v in hists.values()) or 1.0
    hists = {n: np.minimum(v / top, 1.0).round(3).tolist() for n, v in hists.items()}

    weight = (hsv[..., 1] / 255.0) * (hsv[..., 2] / 255.0)   # ignore greys when counting hues
    hue = np.bincount((hsv[..., 0] // 5).ravel(), weights=weight.ravel(), minlength=36)[:36]
    hue = (hue / (hue.max() or 1)).round(3).tolist()

    mosaic = {"Hue": cv2.normalize(hsv[..., 0], None, 0, 255, cv2.NORM_MINMAX),
              "Saturation": hsv[..., 1], "Value": hsv[..., 2], "Lightness": lab[..., 0]}
    return dict(lightness=round(lightness, 1), p1=round(p1), p99=round(p99),
                contrast=round(float(gray.std()), 1),
                clip_low=round(float((gray <= 3).mean() * 100), 2),
                clip_high=round(float((gray >= 252).mean() * 100), 2),
                saturation=round(float(hsv[..., 1].mean() / 2.55), 1),
                colorfulness=round(colorful, 1), warmth=round(float(r.mean() - b.mean()), 1),
                palette=palette, hists=hists, hue=hue,
                mosaic={n: thumb(a, 220) for n, a in mosaic.items()})


def pass_structure(C):
    work, gray = C["work"], C["gray"]
    h, w = gray.shape
    med = float(np.median(gray))
    lo, hi = int(np.clip(0.66 * med, 20, 120)), int(np.clip(1.33 * med, 60, 250))
    canny = work.clone().blur("median", ksize=3).blur("gaussian", ksize=3).detect_edges("canny", lo, hi).to_numpy()
    density = float((canny > 0).mean() * 100)

    otsu = work.clone().segment_threshold("otsu").to_numpy()
    # imazing <= 1.0.1 leaves `color_space == "BGR"` after single-channel ops, so re-wrap before
    # chaining on. Harmless on newer versions, which track it correctly.
    closed = Imazing(otsu).morphological("close", ksize=5)
    contours = closed.detect_contours(min_area=0.002 * h * w)
    rects = sorted((cv2.boundingRect(c) for c in contours), key=lambda r: -r[2] * r[3])
    shapes = work.clone().adjust_brightness_contrast(alpha=0.45)
    for x, y, rw, rh in rects[:80]:
        shapes.draw_rect(x, y, rw, rh, color=PINK, thickness=2)

    edges = Imazing(canny).morphological("dilate", ksize=2).to_numpy()
    edge_layer = np.zeros((h, w, 3), np.uint8)
    edge_layer[edges > 0] = (255, 200, 170)

    # Laplacian variance rewards noise as much as detail, so sharpness is measured on the despeckled copy
    g512 = C["gray_med"] if w <= 512 else work.clone().blur("median", ksize=3).resize(width=512).convert_color("GRAY").to_numpy()
    sharp = float(cv2.Laplacian(g512, cv2.CV_64F).var())
    lap = cv2.Laplacian(C["gray_med"], cv2.CV_32F)
    gx = 28
    gy = max(4, round(gx * h / w))
    field = np.log1p(cv2.resize(lap * lap, (gx, gy), interpolation=cv2.INTER_AREA))
    in_focus = float((field >= 0.7 * field.max()).mean() * 100)

    C["layers"] += [
        ("edges", "Edges", f"Canny edges, thresholds {lo}/{hi} tuned to the median brightness.", edge_layer),
        ("shapes", "Shapes", "Regions found by an Otsu threshold, a morphological close, then detect_contours().",
         shapes.to_numpy()),
        ("threshold", "Threshold", "Otsu threshold. imazing's OCR step reads from this same binary view.",
         Imazing(otsu).convert_color("BGR").to_numpy()),
        ("focus", "Focus", "Local sharpness. Bright areas are in focus, dark areas are soft.",
         heat_overlay(work.to_numpy(), field, cv2.COLORMAP_INFERNO)),
    ]
    return dict(edge_density=round(density, 2), canny=[lo, hi], foreground=round(float((otsu > 0).mean() * 100), 1),
                regions=len(contours), largest_region=round(
                    max((cv2.contourArea(c) for c in contours), default=0) / (h * w) * 100, 1),
                sharpness=round(sharp, 1), in_focus=round(in_focus, 1))


def pass_forensics(C):
    work, gray = C["work"], C["gray"]
    h, w = gray.shape
    # Immerkaer's fast noise estimate (sigma in grey levels)
    kern = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, kern, borderType=cv2.BORDER_REFLECT)
    sigma = math.sqrt(math.pi / 2) * float(np.abs(conv[1:-1, 1:-1]).sum()) / (6 * (w - 2) * (h - 2))

    resid = cv2.absdiff(gray, C["gray_med"])
    noise_layer = cv2.cvtColor(np.clip(resid.astype(np.int32) * 8, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Error level analysis: re-save at JPEG q90 through imazing and see which pixels move most
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ela.jpg"
        work.save(p, quality=90)
        again = Imazing(str(p)).to_numpy()
    diff = cv2.absdiff(work.to_numpy(), again).astype(np.float32).max(axis=2)
    scale = 255.0 / max(float(np.percentile(diff, 99.5)), 1.0)
    ela_layer = cv2.applyColorMap(np.clip(diff * scale, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    blocks = cv2.resize(diff, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    spread = float(np.percentile(blocks, 95) / max(float(np.median(blocks)), 0.05))

    C["layers"] += [
        ("ela", "Recompression", "Error level analysis: where re-saving at JPEG q90 changes pixels the most.", ela_layer),
        ("noise", "Noise", "What a 3 px median filter removes, amplified 8x.", noise_layer),
    ]
    return dict(noise_sigma=round(sigma, 2), ela_mean=round(float(diff.mean()), 2), ela_spread=round(spread, 1))


def pass_detection(C):
    work = C["work"]
    out = dict(faces=[], codes=[], text="", words=0, ocr_error=None, qr_error=None)

    for x, y, w, h in work.detect_faces():
        x, y, w, h = int(x), int(y), int(w), int(h)
        out["faces"].append(dict(x=x, y=y, w=w, h=h,
                                 thumb=thumb(work.clone().crop(x, y, w, h).to_numpy(), 112)))
    try:
        for c in work.decode_qr_barcode():
            r = c["rect"]
            out["codes"].append(dict(type=c["type"], data=c["data"], x=r.left, y=r.top, w=r.width, h=r.height))
    except Exception as e:  # ImportError when the extra isn't installed, OSError when libzbar is missing
        out["qr_error"] = f"{type(e).__name__}: {e}".splitlines()[0]
    try:
        text = work.ocr_text()
        out["words"] = len(words_in(text))
        out["text"] = "\n".join(l.strip() for l in text.splitlines() if l.strip())[:700] if out["words"] >= 2 else ""
    except Exception as e:
        out["ocr_error"] = f"{type(e).__name__}: {e}".splitlines()[0]

    # Every finding goes into one AnnotationSet; AnnotatedImage keeps the boxes aligned when the
    # image is resized to display size, so detection runs at full working resolution but is drawn small.
    notes = AnnotationSet()
    for f in out["faces"]:
        notes.add(BoundingBox(f["x"], f["y"], f["w"], f["h"], label="face"))
    for c in out["codes"]:
        notes.add(BoundingBox(c["x"], c["y"], c["w"], c["h"], label=c["type"].lower()))
    if not notes.is_empty():
        view = AnnotatedImage(work.clone(), notes).resize(width=C["disp_w"])
        for b in view.annotations.boxes:
            col = PINK if b.label == "face" else (110, 160, 30)
            view.draw_rect(int(b.x), int(b.y), int(b.width), int(b.height), color=col, thickness=3)
            view.draw_text(b.label, int(b.x), max(18, int(b.y) - 8), size=0.7, color=col, thickness=2)
        C["layers"].insert(0, ("detections", "Detections",
                               "Faces and codes found by detect_faces() and decode_qr_barcode(), drawn through AnnotatedImage.",
                               view.image.to_numpy()))
    return out


STRESSES = [
    ("JPEG quality 25", "jpeg"),
    ("Shrunk to 30%", lambda i: i.resize(width=max(32, int(i.shape[1] * 0.3)))),
    ("Gaussian blur, 9 px", lambda i: i.blur("gaussian", ksize=9)),
    ("Salt-and-pepper noise", lambda i: i.add_noise("salt_pepper")),
    ("Heavy gaussian noise", heavy_noise),
    ("Rotated 8 degrees", lambda i: i.rotate(8)),
    ("Dimmed and flattened", lambda i: i.adjust_brightness_contrast(alpha=0.5, beta=-10)),
    ("Mirrored", lambda i: i.flip()),
]


def probe(img: Imazing, have_ocr: bool, have_qr: bool) -> dict:
    r = dict(hash=img.compute_hash(), faces=len(img.detect_faces()), codes=None, words=None)
    if have_qr:
        try:
            r["codes"] = len(img.decode_qr_barcode())
        except Exception:
            pass
    if have_ocr:
        try:
            r["words"] = set(w.lower() for w in words_in(img.ocr_text()))
        except Exception:
            pass
    return r


def pass_stress(C):
    small = C["work"].clone()
    if small.shape[1] > 800:
        small.resize(width=800)
    have_ocr, have_qr = C["R"]["detection"]["ocr_error"] is None, C["R"]["detection"]["qr_error"] is None
    base = probe(small.clone(), have_ocr, have_qr)
    rows = []
    for name, op in STRESSES:
        victim = small.clone()
        if op == "jpeg":
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "q.jpg"
                victim.save(p, quality=25)
                victim = Imazing(str(p))
        else:
            victim = op(victim)
        m = probe(victim, have_ocr, have_qr)
        kept = None
        if base["words"]:
            kept = round(100 * len(base["words"] & m["words"]) / len(base["words"])) if m["words"] is not None else None
        rows.append(dict(name=name, thumb=thumb(victim.to_numpy(), 120), drift=bin(base["hash"] ^ m["hash"]).count("1"),
                         faces=m["faces"], codes=m["codes"], text_kept=kept))
    return dict(base=dict(faces=base["faces"], codes=base["codes"], words=len(base["words"] or ()),
                          thumb=thumb(small.to_numpy(), 120)), rows=rows,
                have_text=bool(base["words"]), have_codes=bool(base["codes"]))


def build_plan(R) -> list[tuple[str, dict]]:
    """Turn the measurements into a repeatable imazing recipe."""
    c, s, f = R["color"], R["structure"], R["forensics"]
    plan: list[tuple[str, dict]] = []
    if c["lightness"] > 78:
        plan.append(("adjust_brightness_contrast", dict(alpha=0.9, beta=-20)))
    elif c["lightness"] < 30 or c["contrast"] < 35:
        plan.append(("histogram_equalization", {}))
    if f["noise_sigma"] > 3.5:
        plan.append(("blur", dict(method="median", ksize=3)))
    if s["sharpness"] < 80 and f["noise_sigma"] <= 8:   # sharpening noise only makes it worse
        plan.append(("sharpen", {}))
    return plan


def measure(img: Imazing) -> dict:
    gray = img.clone().convert_color("GRAY").to_numpy()
    lab = img.clone().convert_color("LAB").to_numpy()
    despeckled = img.clone().blur("median", ksize=3)
    g512 = despeckled.clone().convert_color("GRAY").to_numpy()
    if g512.shape[1] > 512:
        g512 = despeckled.resize(width=512).convert_color("GRAY").to_numpy()
    kern = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32), -1, kern, borderType=cv2.BORDER_REFLECT)
    return dict(lightness=round(float(lab[..., 0].mean() / 2.55), 1), contrast=round(float(gray.std()), 1),
                sharpness=round(float(cv2.Laplacian(g512, cv2.CV_64F).var()), 1),
                noise=round(math.sqrt(math.pi / 2) * float(np.abs(conv[1:-1, 1:-1]).sum()) / (6 * (w - 2) * (h - 2)), 2))


def pass_treatment(C):
    R, work = C["R"], C["work"]
    plan = build_plan(R)
    if not plan:
        return dict(steps=[], code="", before=None, after=None)
    recipe = Compose([Transform(n, **kw) for n, kw in plan])
    treated = recipe(work.clone())
    args = lambda kw: ", ".join(f"{k}={v!r}" for k, v in kw.items())
    code = "(\n    Imazing(\"input.jpg\")\n" + "".join(f"    .{n}({args(kw)})\n" for n, kw in plan) + "    .save(\"treated.png\")\n)"
    C["treated"] = treated
    return dict(steps=[dict(name=n, **kw) for n, kw in plan], recipe=repr(recipe), code=code,
                before=measure(work), after=measure(treated))


# ----------------------------------------------------------------- diagnosis

LEVEL_WORD = {"ok": "Fine", "watch": "Watch", "problem": "Problem", "note": "Note"}


def label_colorfulness(v: float) -> str:
    return ("near-monochrome" if v < 15 else "muted" if v < 33 else "moderate" if v < 59
            else "vivid" if v < 109 else "intense")


def label_focus(sharp: float, noisy: bool):
    if noisy:
        return "unreliable", "note"
    return ("soft", "problem") if sharp < 60 else ("slightly soft", "watch") if sharp < 120 else ("sharp", "ok")


def label_detail(density: float) -> str:
    return "smooth" if density < 3 else "moderate" if density < 9 else "busy"


def listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def diagnose(R: dict) -> tuple[str, list[dict]]:
    F: list[dict] = []
    add = lambda level, title, detail="": F.append(dict(level=level, title=title, detail=detail))
    good = lambda k: k in R and "error" not in R[k]
    adjectives: list[str] = []

    if good("color"):
        c = R["color"]
        L = c["lightness"]
        if L < 30:
            add("problem", "Underexposed", f"Average lightness is {L:.0f} out of 100.")
            adjectives.append("underexposed")
        elif L < 38:
            add("watch", "Dark", f"Average lightness is {L:.0f} out of 100.")
            adjectives.append("dark")
        elif L > 78:
            add("watch", "Very bright", f"Average lightness is {L:.0f} out of 100.")
            adjectives.append("very bright")
        else:
            add("ok", "Well exposed", f"Average lightness is {L:.0f} out of 100.")
            adjectives.append("well-exposed")
        if c["contrast"] < 35:
            add("watch", "Flat tonal range", f"Brightness spreads only from {c['p1']} to {c['p99']} of 255 across 98% of pixels.")
            adjectives.insert(1 if len(adjectives) else 0, "flat")
        if c["clip_low"] > 15 or c["clip_high"] > 15:
            side = "shadows" if c["clip_low"] > c["clip_high"] else "highlights"
            add("watch", f"Clipped {side}", f"{max(c['clip_low'], c['clip_high']):.0f}% of pixels sit at pure black or white.")
        add("note", f"Colour: {label_colorfulness(c['colorfulness'])}", f"Colourfulness {c['colorfulness']:.0f}, mean saturation {c['saturation']:.0f}%.")

    noisy = good("forensics") and R["forensics"]["noise_sigma"] > 8
    if good("structure"):
        s = R["structure"]
        word, level = label_focus(s["sharpness"], noisy)
        if word == "unreliable":
            add("note", "Focus reading unreliable", "Grain this heavy inflates the Laplacian measure, so sharpness is not reported as a verdict.")
        else:
            add(level, word.capitalize() + " focus" if word != "sharp" else "Sharp",
                f"Laplacian variance {s['sharpness']:.0f} at 512 px on a despeckled copy.")
            adjectives.append(word)
        add("note", f"Detail: {label_detail(s['edge_density'])}", f"{s['edge_density']:.1f}% of pixels are edges; {s['regions']} distinct region{'s' if s['regions'] != 1 else ''} after thresholding.")
    if good("forensics"):
        f = R["forensics"]
        if f["noise_sigma"] > 8:
            add("problem", "Heavy grain", f"Estimated noise sigma {f['noise_sigma']:.1f} grey levels.")
            adjectives.append("grainy")
        elif f["noise_sigma"] > 3.5:
            add("watch", "Visible grain", f"Estimated noise sigma {f['noise_sigma']:.1f} grey levels.")
            adjectives.append("grainy")
        else:
            add("ok", "Clean of grain", f"Estimated noise sigma {f['noise_sigma']:.1f} grey levels.")
        uneven = f["ela_spread"] > 8
        add("note", "Uneven recompression error" if uneven else "Even recompression error",
            f"The hottest blocks re-save with {f['ela_spread']:.0f}x the median error. "
            + ("Composites and flat backgrounds both do this, so treat it as a lead, not proof." if uneven else "Nothing stands out."))

    things: list[str] = []
    if good("detection"):
        d = R["detection"]
        n = len(d["faces"])
        add("note", f"{n} face{'s' if n != 1 else ''} found" if n else "No faces found", "Haar cascade, frontal faces only.")
        if n:
            things.append(f"{n} face{'s' if n != 1 else ''}")
        if d["codes"]:
            kinds = {c["type"] for c in d["codes"]}
            noun = "QR code" if kinds == {"QRCODE"} else "barcode"
            add("note", f"{len(d['codes'])} {noun}{'s' if len(d['codes']) > 1 else ''} decoded", d["codes"][0]["data"][:90])
            things.append(f"a {noun}" if len(d["codes"]) == 1 else f"{len(d['codes'])} {noun}s")
        elif d["qr_error"]:
            add("watch", "Code scanner unavailable", d["qr_error"] + ". Install with: pip install \"imazing[qr]\".")
        if d["text"]:
            add("note", f"Readable text: {d['words']} words", d["text"].splitlines()[0][:90])
            things.append("readable text")
        elif d["ocr_error"]:
            add("watch", "OCR unavailable", d["ocr_error"] + ". Needs the Tesseract binary and: pip install \"imazing[ocr]\".")
    if good("stress"):
        rows = R["stress"]["rows"]
        held = sum(1 for r in rows if r["drift"] <= 12)
        add("note", f"Fingerprint holds in {held} of {len(rows)} stress tests", "Within 12 of 64 bits counts as the same picture.")

    if not adjectives:
        adjectives = ["unremarkable"]
    article = "An" if adjectives[0][0] in "aeiou" else "A"
    what = listing(things) if things else "no faces, codes or text"
    return f"{article} {', '.join(adjectives)} image with {what}.", F


# -------------------------------------------------------------------- report

CSS = """
:root{--paper:#F4F2F8;--ink:#1D1A33;--soft:#5A5580;--hema:#4A3E8F;--eosin:#D6457E;--rule:#D9D4E8;
--ok:#1F7A5C;--watch:#8A5A00;--problem:#B42318;--note:#4A3E8F;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
--sans:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans);font-variant-numeric:tabular-nums}
.wrap{max-width:1180px;margin:0 auto;padding:clamp(18px,4vw,48px)}
h1,h2,h3{font-family:var(--serif);font-weight:600;letter-spacing:-.01em;line-height:1.12;margin:0}
h1{font-size:clamp(30px,4vw,48px)}
h2{font-size:28px;display:flex;justify-content:space-between;align-items:baseline;gap:16px;border-top:3px solid var(--hema);padding-top:14px;margin-bottom:22px}
h2 .t{font:400 14px var(--sans);color:var(--soft)}
h3{font-size:18px;margin:0 0 8px}
p{margin:0 0 .8em;max-width:68ch}
code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,Menlo,monospace}
.hero{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:clamp(20px,3.5vw,48px);align-items:start;margin-bottom:72px}
.stage{position:relative;background:#0F0D1F;border-radius:3px;overflow:hidden;width:100%}
.stage img{position:absolute;inset:0;width:100%;height:100%;display:block}
.layer{opacity:0}
.dials{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin:12px 0 6px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{position:relative}
.chip input{position:absolute;opacity:0;inset:0;cursor:pointer}
.chip span{display:block;padding:5px 12px;border:1px solid var(--hema);border-radius:999px;font-size:14px;color:var(--hema);background:transparent}
.chip input:checked+span{background:var(--ink);border-color:var(--ink);color:#fff}
.chip input:focus-visible+span,button:focus-visible,input[type=range]:focus-visible{outline:3px solid var(--eosin);outline-offset:2px}
.strength{display:flex;align-items:center;gap:10px;font-size:14px;color:var(--soft)}
input[type=range]{accent-color:var(--eosin);width:150px}
#cap{font-size:14px;color:var(--soft);min-height:3em;max-width:62ch}
.diag h1{margin-bottom:10px}
.src{color:var(--soft);font-size:14px;margin-bottom:18px}
.findings{list-style:none;margin:0;padding:0}
.f{display:grid;grid-template-columns:4.4rem 1fr;gap:12px;padding:9px 0;border-top:1px solid var(--rule)}
.f .w{font-weight:600;font-size:14px;color:var(--c)}
.f b{font-weight:600}
.f p{margin:0;color:var(--soft);font-size:14px;overflow-wrap:anywhere}
.ok{--c:var(--ok)}.watch{--c:var(--watch)}.problem{--c:var(--problem)}.note{--c:var(--note)}
section{margin-bottom:72px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);gap:clamp(20px,3.5vw,48px);align-items:start}
.m{margin:0}
.m div{display:flex;justify-content:space-between;gap:16px;padding:8px 0;border-top:1px solid var(--rule)}
.m dt{color:var(--soft)}.m dd{margin:0;text-align:right;overflow-wrap:anywhere;min-width:0}
.m small{display:block;color:var(--soft);font-size:13px}
.fp{display:grid;grid-template-columns:repeat(8,22px);gap:3px;margin:6px 0 10px}
.fp span{width:22px;height:22px;background:var(--rule);border-radius:2px}.fp .on{background:var(--hema)}
.palette{display:flex;height:70px;list-style:none;margin:0 0 22px;padding:0;border-radius:3px;overflow:hidden}
.palette li{display:flex;align-items:flex-end;padding:6px;font-size:13px;min-width:0}
.hue{display:flex;align-items:flex-end;height:54px;gap:2px;margin:6px 0 22px}.hue div{flex:1;border-radius:2px 2px 0 0}
.mosaic{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:22px}
.mosaic img,.faces img{width:100%;display:block;border-radius:2px}
figure{margin:0}figcaption{font-size:13px;color:var(--soft);margin-top:4px}
svg.hist{width:100%;height:auto;display:block;background:#fff;border-radius:3px}
svg.hist polygon,svg.hist polyline{vector-effect:non-scaling-stroke}
button.jump{font:inherit;font-size:14px;padding:6px 14px;margin:0 8px 8px 0;border:1px solid var(--hema);background:transparent;color:var(--hema);border-radius:999px;cursor:pointer}
button.jump:hover{background:var(--hema);color:#fff}
.faces{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.faces figure{width:112px}
pre{background:#fff;border-left:3px solid var(--eosin);padding:12px 14px;overflow-x:auto;margin:0 0 16px;font-size:13.5px;line-height:1.5}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px}
th{text-align:left;font-weight:600;color:var(--soft);font-size:14px;padding:6px 12px 6px 0;border-bottom:2px solid var(--hema)}
td{padding:8px 12px 8px 0;border-bottom:1px solid var(--rule);vertical-align:middle}
td img{width:84px;display:block;border-radius:2px}
.stress{max-width:820px}.stress td:first-child{width:100px}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:13px;color:var(--c);border:1px solid var(--c);white-space:nowrap}
.cmp{position:relative;--pos:50%;background:#0F0D1F;border-radius:3px;overflow:hidden}
.cmp img{display:block;width:100%}
.cmp .after{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--pos)) 0 0)}
.cmp .bar{position:absolute;top:0;bottom:0;left:var(--pos);width:2px;background:var(--eosin);pointer-events:none}
.cmp-in[type=range]{width:100%;margin-top:10px}
.cmp .lab{position:absolute;top:8px;padding:2px 9px;border-radius:3px;background:rgba(15,13,31,.72);color:#fff;font-size:13px;pointer-events:none}
.tags{display:flex;flex-wrap:wrap;gap:6px;list-style:none;padding:0;margin:8px 0 0}
.tags li{border:1px solid var(--rule);background:#fff;border-radius:3px;padding:2px 9px;font-size:14px}
.tags b{color:var(--hema);font-weight:600;margin-left:4px}
footer{color:var(--soft);font-size:14px;border-top:1px solid var(--rule);padding-top:16px}
@media(max-width:860px){.hero,.cols{grid-template-columns:1fr}.mosaic{grid-template-columns:repeat(2,1fr)}}
"""

JS = """
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const caps=__CAPS__,stage=$('.stage'),layers=$$('.layer',stage),cap=$('#cap'),str=$('#strength');
function show(k){layers.forEach(l=>l.style.opacity=l.dataset.k===k?str.value/100:0);
 cap.textContent=caps[k]||caps.specimen;$$('.chip input').forEach(i=>i.checked=i.value===k)}
$$('.chip input').forEach(i=>i.addEventListener('change',()=>show(i.value)));
str.addEventListener('input',()=>show($('.chip input:checked').value));
$$('.jump').forEach(b=>b.addEventListener('click',()=>{show(b.dataset.k);
 stage.scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'center'})}));
show('__START__');
const cmp=$('.cmp'),ci=$('.cmp-in');if(cmp&&ci)ci.addEventListener('input',()=>cmp.style.setProperty('--pos',ci.value+'%'));
"""

e = html.escape


def dl(rows) -> str:
    return '<dl class="m">' + "".join(
        f"<div><dt>{e(k)}</dt><dd>{v}</dd></div>" for k, v in rows) + "</dl>"


def jump(key, label, layer_keys) -> str:
    return f'<button class="jump" data-k="{key}">{e(label)}</button>' if key in layer_keys else ""


def ink_for(hexcol: str) -> str:
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#fff" if 0.299 * r + 0.587 * g + 0.114 * b < 140 else "#1D1A33"


def hist_svg(h: dict) -> str:
    def pts(v):
        return " ".join(f"{i * 4 + 2},{80 - x * 76:.1f}" for i, x in enumerate(v))
    out = f'<polygon points="0,80 {pts(h["l"])} 254,80" fill="#4A3E8F" fill-opacity=".22" stroke="#4A3E8F" stroke-width="1.2"/>'
    for ch, col in (("r", "#C2410C"), ("g", "#15803D"), ("b", "#1D4ED8")):
        out += f'<polyline points="{pts(h[ch])}" fill="none" stroke="{col}" stroke-width="1.2" stroke-opacity=".85"/>'
    return f'<svg class="hist" viewBox="0 0 256 80" role="img" aria-label="Histogram of brightness (purple) and the red, green and blue channels">{out}</svg>'


def pill(level: str, text: str) -> str:
    return f'<span class="pill {level}">{e(text)}</span>'


def sect(title: str, key: str, R: dict, body) -> str:
    t = TIMINGS.get(key)
    head = f'<h2>{e(title)}<span class="t">{t:.2f} s</span></h2>' if t is not None else f"<h2>{e(title)}</h2>"
    if key in R and "error" in R[key]:
        return f"<section>{head}<p>This pass failed: {e(R[key]['error'])}</p></section>"
    return f"<section>{head}{body()}</section>"


def render(R: dict, layers: list[tuple], findings: list[dict], headline: str, treat: tuple | None, M: dict) -> str:
    lk = [k for k, *_ in layers]
    caps = {k: c for k, _, c, _ in layers}
    start = "detections" if "detections" in lk else "edges"
    chips = "".join(
        f'<label class="chip"><input type="radio" name="layer" value="{k}"{" checked" if k == start else ""}><span>{e(lab)}</span></label>'
        for k, lab, _, _ in layers)
    imgs = "".join(f'<img class="layer" data-k="{k}" src="{uri}" alt="">' for k, _, _, uri in layers if k != "specimen")
    base = next(u for k, _, _, u in layers if k == "specimen")
    dw, dh = M["disp"]
    fl = "".join(
        f'<li class="f {f["level"]}"><span class="w">{LEVEL_WORD[f["level"]]}</span><div><b>{e(f["title"])}</b>'
        + (f'<p>{e(f["detail"])}</p>' if f["detail"] else "") + "</div></li>" for f in findings)
    v = R.get("vitals", {})
    hero = f"""<header class="hero">
<figure><div class="stage" style="aspect-ratio:{dw}/{dh}"><img src="{base}" alt="The specimen under analysis">{imgs}</div>
<div class="dials"><div class="chips" role="radiogroup" aria-label="Layer shown over the specimen">{chips}</div>
<label class="strength">Layer strength <input id="strength" type="range" min="0" max="100" value="70"></label></div>
<figcaption id="cap" aria-live="polite"></figcaption></figure>
<div class="diag"><h1>{e(headline)}</h1>
<p class="src">{e(M['name'])}, {v.get('width', '?')} x {v.get('height', '?')} px, {e(str(v.get('color_space', '')))}</p>
<ul class="findings">{fl}</ul></div></header>"""

    def s_vitals():
        h = v["hash"]
        grid = "".join(f'<span class="{"on" if (h >> i) & 1 else ""}"></span>' for i in range(64))
        rows = [("Size", f"{v['width']} x {v['height']} px<small>{v['megapixels']} megapixels, aspect {v['aspect']}</small>"),
                ("Format", f"{v['color_space']}, {v['channels']} channel{'s' if v['channels'] != 1 else ''}, {v['dtype']}"
                 + ("<small>alpha channel dropped for analysis</small>" if v["has_alpha"] else "")),
                ]
        if v["file_bytes"]:
            rows.append(("File size", f"{v['file_bytes'] / 1024:.0f} KB"))
        rows += [("Mean brightness", f"{v['mean']}"), ("Spread (std)", f"{v['std']}"), ("Darkest, brightest", f"{v['min']}, {v['max']}")]
        return (f'<div class="cols"><div>{dl(rows)}</div><div><h3>Fingerprint</h3><div class="fp" role="img" aria-label="64-bit average hash">{grid}</div>'
                f'<p><code>{v["hash_hex"]}</code></p><p>The 64-bit average hash from <code>compute_hash()</code>. Two copies of a picture land within a few bits of each other; '
                f'the stress test below measures how far this one drifts.</p></div></div>')

    def s_color():
        c = R["color"]
        pal = "".join(f'<li style="flex:{max(p["share"], 0.03)};background:{p["hex"]};color:{ink_for(p["hex"])}"><span>{p["share"] * 100:.0f}%</span></li>'
                      for p in c["palette"])
        hue = "".join(f'<div style="height:{max(x, 0.05) * 100:.0f}%;background:hsl({i * 10 + 5} 70% 50%)"></div>' for i, x in enumerate(c["hue"]))
        mosaic = "".join(f'<figure><img src="{u}" alt="{n} channel"><figcaption>{n}</figcaption></figure>' for n, u in c["mosaic"].items())
        rows = [("Lightness", f"{c['lightness']:.0f} / 100"), ("Tonal range", f"{c['p1']} to {c['p99']}<small>1st to 99th percentile of 255</small>"),
                ("Contrast", f"{c['contrast']}<small>std of grey levels</small>"),
                ("Clipped", f"{c['clip_low']}% black, {c['clip_high']}% white"),
                ("Saturation", f"{c['saturation']:.0f}%"), ("Colourfulness", f"{c['colorfulness']:.0f}<small>{label_colorfulness(c['colorfulness'])}</small>")]
        return (f'<div class="cols"><div>{dl(rows)}</div><div><h3>Dominant colours</h3><ul class="palette">{pal}</ul>'
                f'<h3>Hue spectrum</h3><div class="hue" role="img" aria-label="Distribution of hues">{hue}</div>'
                f'<h3>Histograms</h3>{hist_svg(c["hists"])}<p style="font-size:13px;color:var(--soft);margin-top:6px">Filled purple is overall brightness; the red, green and blue lines are the colour channels.</p></div></div>'
                f'<div class="mosaic">{mosaic}</div>')

    def s_structure():
        s = R["structure"]
        word, _ = label_focus(s["sharpness"], R.get("forensics", {}).get("noise_sigma", 0) > 8)
        rows = [("Edge density", f"{s['edge_density']}%<small>{label_detail(s['edge_density'])}, Canny {s['canny'][0]}/{s['canny'][1]}</small>"),
                ("Regions", f"{s['regions']}<small>largest covers {s['largest_region']}% of the frame</small>"),
                ("Foreground", f"{s['foreground']}%<small>pixels above the Otsu threshold</small>"),
                ("Sharpness", f"{s['sharpness']:.0f}<small>{word}</small>"), ("Area in focus", f"{s['in_focus']:.0f}%<small>cells within 70% of peak sharpness</small>")]
        btn = "".join(jump(k, lab, lk) for k, lab in (("edges", "Edges"), ("shapes", "Shapes"), ("threshold", "Threshold"), ("focus", "Focus")))
        return (f'<div class="cols"><div>{dl(rows)}</div><div><p>Edges come from a median blur, a gaussian blur and Canny, chained in one expression. '
                f'Regions come from an Otsu threshold, a morphological close and <code>detect_contours()</code>. Sharpness is Laplacian variance measured after a median filter, '
                f'because raw Laplacian variance mistakes noise for detail.</p><p>See them on the dissection table:</p>{btn}</div></div>')

    def s_forensics():
        f = R["forensics"]
        rows = [("Grain", f"{f['noise_sigma']} grey levels<small>Immerkaer estimate, tuned for gaussian-like noise</small>"),
                ("Recompression error", f"{f['ela_mean']} levels on average"), ("Hottest blocks", f"{f['ela_spread']}x the median block")]
        btn = jump("ela", "Recompression", lk) + jump("noise", "Noise", lk)
        return (f'<div class="cols"><div>{dl(rows)}</div><div><p>The image is re-saved through imazing at JPEG quality 90 and compared with itself. '
                f'Areas that change more than their surroundings can hint at editing or pasted content, but fine texture, hard edges and flat backgrounds light up too. '
                f'It is a lead to follow, not a verdict.</p>{btn}</div></div>')

    def s_detection():
        d = R["detection"]
        out = []
        if d["faces"]:
            out.append("<h3>Faces</h3><div class='faces'>" + "".join(
                f'<figure><img src="{x["thumb"]}" alt="Face crop"><figcaption>{x["w"]} x {x["h"]} px</figcaption></figure>' for x in d["faces"][:8]) + "</div>")
        else:
            out.append("<h3>Faces</h3><p>None found by the frontal-face cascade.</p>")
        out.append("<h3>QR codes and barcodes</h3>")
        if d["codes"]:
            out.append(dl([(c["type"], e(c["data"])) for c in d["codes"]]))
        else:
            out.append(f"<p>{e(d['qr_error']) if d['qr_error'] else 'None found.'}</p>")
        out.append("<h3>Text</h3>")
        out.append(f"<pre>{e(d['text'])}</pre>" if d["text"] else f"<p>{e(d['ocr_error']) if d['ocr_error'] else 'No readable text.'}</p>")
        return jump("detections", "Show detections", lk) + "".join(out)

    def s_stress():
        st = R["stress"]
        b = st["base"]
        head = "<th></th><th>Stress</th><th>Fingerprint</th><th>Faces</th>" + ("<th>Codes</th>" if st["have_codes"] else "") + ("<th>Text</th>" if st["have_text"] else "")

        def row(name, th, drift, faces, codes, tk):
            if drift is None:
                fp = "baseline"
            else:
                lv = "ok" if drift <= 5 else "watch" if drift <= 12 else "problem"
                fp = pill(lv, f"{drift} of 64 bits")
            fc = pill("ok" if faces == b["faces"] else "watch", str(faces))
            cells = f"<td><img src='{th}' alt=''></td><td>{e(name)}</td><td>{fp}</td><td>{fc}</td>"
            if st["have_codes"]:
                cells += "<td>" + (str(b["codes"]) if drift is None else pill("ok" if codes == b["codes"] else "problem", "kept" if codes == b["codes"] else "lost")) + "</td>"
            if st["have_text"]:
                cells += "<td>" + (f"{b['words']} words" if drift is None else pill("ok" if (tk or 0) >= 80 else "watch" if (tk or 0) >= 40 else "problem", f"{tk if tk is not None else 0}% kept")) + "</td>"
            return f"<tr>{cells}</tr>"
        body = row("Original", b["thumb"], None, b["faces"], b["codes"], None) + "".join(
            row(r["name"], r["thumb"], r["drift"], r["faces"], r["codes"], r["text_kept"]) for r in st["rows"])
        return (f'<p>Each row is a clone of the working copy put through one imazing operation, then scanned again by the same detectors.</p>'
                f'<div class="scroll stress"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')

    def s_treatment():
        t = R["treatment"]
        if not t["steps"]:
            return "<p>Nothing measured crossed a threshold, so the recipe is empty and the specimen is left as it is.</p>"
        b, a = t["before"], t["after"]
        rows = "".join(f"<tr><td>{n}</td><td>{b[k]}</td><td>{a[k]}</td></tr>" for k, n in
                       (("lightness", "Lightness"), ("contrast", "Contrast"), ("sharpness", "Sharpness"), ("noise", "Grain")))
        before_uri, after_uri = treat
        return (f'<div class="cols"><div><p>The measurements above choose a recipe, and imazing runs it through its own <code>Compose</code> and <code>Transform</code> classes:</p>'
                f'<pre>{e(t["code"])}</pre><table><thead><tr><th></th><th>Before</th><th>After</th></tr></thead><tbody>{rows}</tbody></table>'
                f'<p style="margin-top:12px;font-size:14px;color:var(--soft)">Sharpening also brings out compression blocks, which is why grain rises.</p></div>'
                f'<div><div class="cmp"><img src="{before_uri}" alt="Before treatment"><img class="after" src="{after_uri}" alt="After treatment"><div class="bar"></div><span class="lab" style="left:8px">After</span><span class="lab" style="right:8px">Before</span></div>'
                f'<input class="cmp-in" type="range" min="0" max="100" value="50" aria-label="Compare before and after"></div></div>')

    def s_hood():
        tags = "".join(f"<li>{e(n)}<b>{c}</b></li>" for n, c in CALLS.most_common() if n not in ("clone", "load", "to_numpy"))
        times = dl([(lab, f"{TIMINGS[k]:.2f} s") for k, _, lab in PASSES if k in TIMINGS])
        total = sum(c for n, c in CALLS.items() if n not in ("clone", "load", "to_numpy"))
        return (f'<div class="cols"><div><p>{total} imazing calls across {len([n for n in CALLS if n not in ("clone", "load", "to_numpy")])} distinct methods made this report. '
                f'Plain numpy and OpenCV only did arithmetic on the results.</p><ul class="tags">{tags}</ul></div><div>{times}</div></div>')

    parts = [hero, sect("Vitals", "vitals", R, s_vitals), sect("Colour anatomy", "color", R, s_color),
             sect("Structure and focus", "structure", R, s_structure), sect("Forensics", "forensics", R, s_forensics),
             sect("Detection", "detection", R, s_detection), sect("Stress test", "stress", R, s_stress),
             sect("Treatment", "treatment", R, s_treatment), sect("Under the hood", "hood", R, s_hood)]
    foot = (f'<footer>Generated by autopsy.py with imazing {e(imazing.__version__)}, OpenCV {e(cv2.__version__)} and Python {e(M["python"])} '
            f'in {M["total"]:.1f} s. Analysis ran on a {M["work"][0]} x {M["work"][1]} px working copy.</footer>')
    js = JS.replace("__CAPS__", json.dumps(caps).replace("</", "<\\/")).replace("__START__", start)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Image autopsy: {e(M["name"])}</title><style>{CSS}</style></head><body><div class="wrap">{"".join(parts)}{foot}</div><script>{js}</script></body></html>')


# ---------------------------------------------------------------------- main

PASSES = [("vitals", pass_vitals, "Vitals"), ("color", pass_color, "Colour anatomy"),
          ("structure", pass_structure, "Structure and focus"), ("forensics", pass_forensics, "Forensics"),
          ("detection", pass_detection, "Detection"), ("stress", pass_stress, "Stress test"),
          ("treatment", pass_treatment, "Treatment")]


def strip_blobs(o):
    if isinstance(o, dict):
        return {k: strip_blobs(v) for k, v in o.items()}
    if isinstance(o, list):
        return [strip_blobs(v) for v in o]
    if isinstance(o, str) and o.startswith("data:image"):
        return "<image omitted>"
    return o


def main() -> int:
    ap = argparse.ArgumentParser(description="Run seven imazing analysis passes over one image and write an HTML case file.")
    ap.add_argument("source", nargs="?", default=DEFAULT_SOURCE, help="path, URL or data URI (default: NASA sample from GitHub)")
    ap.add_argument("-o", "--out", help="output folder (default: autopsy_<name>)")
    ap.add_argument("--max-edge", type=int, default=1280, help="longest side used for analysis, in pixels")
    ap.add_argument("--open", action="store_true", help="open the report in your browser when done")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    instrument()
    try:
        meta, specimen, work = load_specimen(args.source, args.max_edge)
    except ImazingError as exc:
        print(f"Could not load the image: {exc}", file=sys.stderr)
        return 2
    name = Path(args.source.split("?")[0]).name or "specimen"
    out = Path(args.out or f"autopsy_{Path(name).stem}")
    out.mkdir(parents=True, exist_ok=True)

    work_h, work_w = work.shape[:2]
    disp_w = min(960, max(640, work_w))
    disp_h = work.clone().resize(width=disp_w).shape[0]
    C = dict(source=args.source, meta=meta, specimen=specimen, work=work, layers=[], R={}, disp_w=disp_w,
             gray=work.clone().convert_color("GRAY").to_numpy(),
             gray_med=work.clone().blur("median", ksize=3).convert_color("GRAY").to_numpy())
    R = C["R"]
    print(f"Specimen: {name}  ({meta['width']} x {meta['height']}, {meta['color_space']})")
    for key, fn, label in PASSES:
        with timed(key):
            try:
                R[key] = fn(C)
            except Exception as exc:  # one failed pass shouldn't sink the whole autopsy
                R[key] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"  {label:<22}{TIMINGS[key]:5.2f} s" + ("   FAILED: " + R[key]["error"] if "error" in R[key] else ""))

    headline, findings = diagnose(R)

    def fit(arr, fmt=".webp"):
        return encode(Imazing(arr).resize(width=disp_w), fmt)
    layers = [("specimen", "Specimen", "The image as analysed. Pick a layer to peel it apart, then drag the strength slider to blend it in.", fit(work.to_numpy()))]
    for k, lab, cap, arr in C["layers"]:
        layers.append((k, lab, cap, fit(arr, ".png" if k in ("edges", "threshold") else ".webp")))
    treat = None
    if "error" not in R["treatment"] and R["treatment"]["steps"]:
        treat = (fit(work.to_numpy()), fit(C["treated"].to_numpy()))
        C["treated"].save(out / "treated.png")

    M = dict(name=name, disp=(disp_w, disp_h), work=(work_w, work_h), python=sys.version.split()[0], total=time.perf_counter() - t0)
    page = render(R, layers, findings, headline, treat, M)
    (out / "report.html").write_text(page, encoding="utf-8")
    (out / "report.json").write_text(json.dumps(dict(
        specimen=name, headline=headline, findings=findings, passes=strip_blobs(R), timings=TIMINGS,
        imazing_calls=dict(CALLS), imazing_version=imazing.__version__), indent=2, default=str), encoding="utf-8")

    print(f"\n{headline}\nWrote {out / 'report.html'} ({len(page) / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f} s")
    if args.open:
        webbrowser.open((out / "report.html").resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
