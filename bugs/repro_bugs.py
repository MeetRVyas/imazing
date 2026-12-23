"""Reproduction script for bugs found in imazing 1.0.1.

Prints one line per check:  BUG  -> the defect is present
                            ok   -> behaves correctly
Run it against any version of the package:  python repro_bugs.py
"""
from __future__ import annotations

import copy
import gzip
import http.server
import json
import os
import pathlib
import tempfile
import threading
import traceback
import warnings

import cv2
import numpy as np

warnings.simplefilter("ignore")

import imazing  # noqa: E402
from imazing import (  # noqa: E402
    AnnotatedImage, AnnotationSet, BoundingBox, Compose, Dataset, Imazing, Mask, OneOf,
    Polygon, Transform, VideoStream,
)

RESULTS: list[tuple[str, bool, str]] = []
RNG = np.random.default_rng(0)


def check(name):
    """Decorator: the function returns (is_bug, detail)."""
    def deco(fn):
        try:
            is_bug, detail = fn()
        except Exception as exc:  # an unexpected crash while probing counts as the bug
            is_bug, detail = True, f"raised {type(exc).__name__}: {str(exc).splitlines()[0][:90]}"
        RESULTS.append((name, bool(is_bug), detail))
        return fn
    return deco


def img(h=60, w=80, c=3):
    shape = (h, w) if c == 1 else (h, w, c)
    return (RNG.random(shape) * 255).astype(np.uint8)


TMP = pathlib.Path(tempfile.mkdtemp())

# ---------------------------------------------------------------- core.py
@check("core: metadata goes stale after resize()")
def _():
    im = Imazing(img()).resize(width=20)
    return im.metadata["width"] != im.image.shape[1], f"metadata width={im.metadata['width']} real={im.image.shape[1]}"

@check("core: metadata is None after Imazing().load(x)")
def _():
    im = Imazing(); im.load(img())
    return im.metadata is None, f"metadata={im.metadata}"

@check("core: clone() of an image loaded via .load() crashes")
def _():
    im = Imazing(); im.load(img()); im.clone(); return False, ""

@check("core: load(bad_path) on an already-loaded Imazing silently keeps the old image")
def _():
    im = Imazing(img())
    try:
        im.load("definitely_missing_file.png")
    except Exception:
        return False, "raised"
    return True, "no error raised; old pixels still present"

@check("core: load(pathlib.Path) unsupported")
def _():
    p = TMP / "a.png"; cv2.imwrite(str(p), img()); Imazing(p); return False, ""

@check("core: copy.deepcopy(Imazing) returns an ndarray")
def _():
    out = copy.deepcopy(Imazing(img()))
    return not isinstance(out, Imazing), f"type={type(out).__name__}"

@check("core: pickle/copy of Imazing hits infinite __getattr__ recursion")
def _():
    import pickle
    pickle.loads(pickle.dumps(Imazing(img()))); return False, ""

@check("core: save() with an unknown/missing extension raises an opaque cv2.error")
def _():
    p = TMP / "out.unknownext"
    try:
        Imazing(img()).save(str(p))
    except imazing.ImazingError:
        return False, "clear ImazingError"
    except ValueError:
        return False, "clear ValueError"
    except Exception as e:
        return True, f"{type(e).__name__}: {str(e).splitlines()[0][:60]}"
    return True, f"no error at all; file exists={p.exists()}"

@check("core: save() of an RGB-space image writes swapped colours")
def _():
    bgr = np.zeros((10, 10, 3), np.uint8); bgr[:] = (255, 0, 0)  # pure blue
    im = Imazing(bgr).convert_color("RGB")
    p = TMP / "rgb.png"; im.save(str(p))
    back = cv2.imread(str(p))
    return tuple(back[0, 0]) != (255, 0, 0), f"saved pixel (BGR)={tuple(int(v) for v in back[0,0])}, expected (255,0,0)"

@check("core: invalid base64 raises binascii.Error, not ImageLoadError")
def _():
    try:
        Imazing("data:image/png;base64,@@@@not-base64@@@@")
    except imazing.ImageLoadError:
        return False, ""
    except Exception as e:
        return True, type(e).__name__
    return True, "no error"

@check("core: URL loader ignores Content-Encoding (gzip) because it reads resp.raw")
def _():
    ok, buf = cv2.imencode(".bmp", img(40, 40, 3))
    payload = gzip.compress(buf.tobytes())

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Type", "image/bmp")
            self.send_header("Content-Encoding", "gzip"); self.send_header("Content-Length", str(len(payload)))
            self.end_headers(); self.wfile.write(payload)
        def log_message(self, *a): pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        Imazing(f"http://127.0.0.1:{srv.server_address[1]}/x.bmp")
    except imazing.ImageLoadError:
        return True, "gzip-encoded image could not be decoded"
    finally:
        srv.shutdown()
    return False, ""

@check("core: from_clipboard() silently drops alpha of RGBA images and crashes on LA images")
def _():
    from unittest.mock import Mock
    from PIL import Image as PILImage
    import imazing.core as core
    old = core.ImageGrab
    problems = []
    try:
        for mode, col in (("RGBA", (10, 20, 30, 128)), ("LA", (7, 9))):
            m = Mock(); m.grabclipboard.return_value = PILImage.new(mode, (8, 8), col)
            core.ImageGrab = m
            try:
                im = Imazing.from_clipboard()
                if mode == "RGBA" and im.channels != 4:
                    problems.append("RGBA -> %d channels (alpha dropped)" % im.channels)
            except Exception as e:
                problems.append(f"{mode} -> {type(e).__name__}")
    finally:
        core.ImageGrab = old
    return bool(problems), "; ".join(problems)

@check("core: to_base64('.jpg') emits non-standard MIME 'image/jpg'")
def _():
    uri = Imazing(img()).to_base64()
    return uri.startswith("data:image/jpg;"), uri[:26]

@check("core: color_space stale after detect_edges() -> next as_gray() call crashes")
def _():
    Imazing(img()).detect_edges().detect_contours(); return False, ""

@check("core: color_space stale after segment_threshold() -> convert_color('BGR') is a no-op")
def _():
    im = Imazing(img()).segment_threshold().convert_color("BGR")
    return im.image.ndim == 2, f"ndim after convert_color('BGR') = {im.image.ndim}"

# ------------------------------------------------------------- geometry.py
@check("geometry: flip(horizontal=False, vertical=False) flips vertically")
def _():
    a = img(); out = Imazing(a).flip(horizontal=False, vertical=False).image
    return not np.array_equal(out, a), "image changed although no flip was requested"

@check("geometry: crop() with negative x wraps around (numpy negative indexing)")
def _():
    a = img(60, 80)
    out = Imazing(a).crop(-10, 0, 20, 20).image
    # correct: the part of the rectangle inside the image, i.e. columns 0..9
    return not np.array_equal(out, a[0:20, 0:10]), f"got shape {out.shape[:2]}, expected (20, 10)"

@check("geometry: crop() fully outside the image yields an empty image")
def _():
    try:
        out = Imazing(img(60, 80)).crop(500, 500, 10, 10).image
    except ValueError:
        return False, "clear ValueError"
    return True, f"shape={out.shape}"

@check("geometry: resize() truncates instead of rounding (aspect-ratio off by one)")
def _():
    bad = []
    for w in range(10, 400):
        for h in (29, 43, 57, 101):
            r = 100 / float(w)
            if int(h * r) != round(h * (100 / w)):
                bad.append((w, h)); break
        if bad: break
    h, w = bad[0][1], bad[0][0]
    out = Imazing(img(h, w)).resize(width=100).image.shape[0]
    return out != round(h * 100 / w), f"{w}x{h} -> width 100 gives height {out}, exact {h*100/w:.3f}"

@check("geometry: resize() with float width raises")
def _():
    Imazing(img()).resize(width=40.0); return False, ""

@check("geometry: resize() can produce a 0-px dimension")
def _():
    Imazing(img(1, 1000)).resize(width=10).image; return False, ""

@check("geometry: warp_perspective() rejects plain Python lists / int arrays")
def _():
    Imazing(img()).warp_perspective([[0, 0], [79, 0], [0, 59], [79, 59]], [[0, 0], [79, 0], [0, 59], [79, 59]], (80, 60)); return False, ""

@check("geometry: pad() on BGRA with a 3-value colour leaves padding fully transparent")
def _():
    a = np.dstack([img(), np.full((60, 80), 255, np.uint8)])
    out = Imazing(a).pad(2, 2, 2, 2, color=(255, 255, 255)).image
    return out[0, 0, 3] == 0, f"padding alpha={out[0,0,3]}"

# ---------------------------------------------------------------- color.py
@check("color: adjust_brightness_contrast(beta<0) uses abs() -> dark pixels get BRIGHTER")
def _():
    a = np.full((4, 4, 3), 10, np.uint8)
    out = Imazing(a).adjust_brightness_contrast(alpha=1.0, beta=-30).image
    return int(out[0, 0, 0]) != 0, f"pixel 10 with beta=-30 -> {int(out[0,0,0])} (expected 0)"

@check("color: adjust_brightness_contrast() also modifies the alpha channel")
def _():
    a = np.dstack([img(), np.full((60, 80), 100, np.uint8)])
    out = Imazing(a).adjust_brightness_contrast(alpha=1.0, beta=50).image
    return int(out[0, 0, 3]) != 100, f"alpha 100 -> {int(out[0,0,3])}"

@check("color: invert() also inverts the alpha channel")
def _():
    a = np.dstack([img(), np.full((60, 80), 255, np.uint8)])
    out = Imazing(a).invert().image
    return int(out[0, 0, 3]) != 255, f"opaque alpha 255 -> {int(out[0,0,3])}"

@check("color: 16-bit image saturates to white in adjust_brightness_contrast")
def _():
    a = np.full((4, 4, 3), 20000, np.uint16)
    out = Imazing(a).adjust_brightness_contrast(alpha=1.0, beta=0).image
    return int(out.max()) == 255 and out.dtype == np.uint8, f"dtype={out.dtype} max={int(out.max())}"

# --------------------------------------------------------------- filters.py
@check("filters: sobel edge map wraps around (np.uint8 of floats > 255)")
def _():
    a = np.zeros((40, 40), np.uint8); a[:, 20:] = 255  # one very strong edge
    out = Imazing(a).detect_edges("sobel").image
    ref = cv2.magnitude(cv2.Sobel(a, cv2.CV_64F, 1, 0, ksize=5), cv2.Sobel(a, cv2.CV_64F, 0, 1, ksize=5))
    return int(out.max()) < 255 and ref.max() > 255, f"true magnitude {ref.max():.0f}, stored max {int(out.max())}"

@check("filters: bilateral blur ignores ksize")
def _():
    a = img(80, 80)
    o1 = Imazing(a).blur("bilateral", ksize=3).image; o2 = Imazing(a).blur("bilateral", ksize=15).image
    return np.array_equal(o1, o2), "ksize=3 and ksize=15 give identical output"

@check("filters: salt_pepper noise zeroes the alpha channel of BGRA images")
def _():
    a = np.dstack([img(100, 100), np.full((100, 100), 255, np.uint8)])
    out = Imazing(a).add_noise("salt_pepper").image
    return (out[:, :, 3] != 255).any(), f"{int((out[:,:,3]!=255).sum())} pixels got altered alpha"

@check("filters: remove_background_grabcut crashes on grayscale input")
def _():
    Imazing(img(60, 80, 1)).remove_background_grabcut((5, 5, 60, 40)); return False, ""

@check("filters: blur(ksize<=-1) gives opaque cv2 error")
def _():
    try:
        Imazing(img()).blur(ksize=-3)
    except ValueError:
        return False, "clear ValueError"
    return True, "no validation error"

# -------------------------------------------------------------- features.py
@check("features: detect_faces(bad cascade path) gives an opaque cv2 assertion")
def _():
    try:
        Imazing(img()).detect_faces(cascade_path="/nope/missing.xml")
    except (FileNotFoundError, imazing.ImazingError):
        return False, "clear error"
    except Exception as e:
        return True, f"{type(e).__name__}: {str(e).splitlines()[0][:70]}"
    return True, "no error"

@check("features: detect_faces returns '()' when empty but ndarray when found")
def _():
    r = Imazing(img()).detect_faces()
    return isinstance(r, tuple), f"type={type(r).__name__}"

@check("features: match_template() cannot take an Imazing template")
def _():
    a = img(80, 80); Imazing(a).match_template(Imazing(a[10:30, 10:30].copy())); return False, ""

@check("features: match_template() returns clusters of near-duplicate points per match")
def _():
    a = cv2.GaussianBlur(img(200, 200, 1), (0, 0), 4); a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
    pts = Imazing(a).match_template(a[80:120, 80:120].copy(), threshold=0.8)
    return len(pts) > 3, f"{len(pts)} points reported for 1 real match"

@check("features: match_template() points are numpy ints (not JSON serialisable)")
def _():
    a = img(100, 100); pts = Imazing(a).match_template(a[30:50, 30:50].copy(), threshold=0.9)
    json.dumps(pts); return False, ""

@check("features: QR decode only feeds pyzbar the FIRST (blue) channel")
def _():
    try:
        import qrcode
    except ImportError:
        return False, "qrcode lib missing - skipped"
    q = np.array(qrcode.make("hello-colour").convert("L"))
    big = cv2.resize(q, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    bgr = np.zeros((*big.shape, 3), np.uint8)
    bgr[big > 127] = (0, 255, 255)  # yellow background: blue channel == 0, same as the black modules
    res = Imazing(bgr).decode_qr_barcode()
    return len(res) == 0, f"decoded {len(res)} code(s) from a clearly visible QR"

@check("features: non-UTF-8 barcode payload raises UnicodeDecodeError")
def _():
    from types import SimpleNamespace
    import imazing.features as F
    old = F.qr_decode
    F.qr_decode = lambda im: [SimpleNamespace(type="CODE128", data=b"\xff\xfe\x00", rect=(0, 0, 1, 1))]
    try:
        Imazing(img()).decode_qr_barcode()
    finally:
        F.qr_decode = old
    return False, ""

# ------------------------------------------------------------------ draw.py
@check("draw: overlay_image() with a BGRA logo over a BGR base crashes")
def _():
    Imazing(img(100, 100)).overlay_image(np.dstack([img(20, 20), np.full((20, 20), 128, np.uint8)]), 5, 5); return False, ""

@check("draw: overlay_image() ignores the overlay's own alpha channel")
def _():
    base = np.full((20, 20, 3), 100, np.uint8)
    ov = np.dstack([np.full((10, 10, 3), 200, np.uint8), np.zeros((10, 10), np.uint8)])  # fully transparent
    try:
        out = Imazing(base).overlay_image(ov, 0, 0, alpha=1.0).image
    except Exception:
        return True, "crashes instead of honouring alpha"
    return int(out[0, 0, 0]) != 100, f"pixel under a fully transparent overlay = {int(out[0,0,0])}"

@check("draw: draw_rect with float coordinates raises")
def _():
    Imazing(img()).draw_rect(10.5, 10.5, 20.2, 20.2); return False, ""

@check("draw: draw_* with a scalar grey colour raises")
def _():
    Imazing(img(60, 80, 1)).draw_circle(10, 10, 5, color=200); return False, ""

# -------------------------------------------------------------- analysis.py
@check("analysis: get_stats() min/max are numpy scalars -> inspect() JSON stores them as strings")
def _():
    out = TMP / "insp"
    Imazing(img()).inspect(out_dir=str(out))
    rep = json.loads((out / "report.json").read_text())
    return isinstance(rep["min"], str), f"report.json min={rep['min']!r} ({type(rep['min']).__name__})"

@check("analysis: compute_hash differs for a downscaled copy of the same picture")
def _():
    big = cv2.GaussianBlur(img(1024, 1024, 1), (0, 0), 3); big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)
    small = cv2.resize(big, (128, 128), interpolation=cv2.INTER_AREA)
    d = bin(Imazing(big).compute_hash() ^ Imazing(small).compute_hash()).count("1")
    return d > 6, f"hamming distance between an image and its 8x downscale = {d}/64"

# ------------------------------------------------------------------ video.py
@check("video: write_frame() silently drops frames whose size differs from the stream")
def _():
    p = TMP / "v.mp4"
    w = cv2.VideoWriter(str(TMP / "src.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(4): w.write(img(48, 64))
    w.release()
    vs = VideoStream(str(TMP / "src.mp4")); vs.start_recording(str(p), fps=10.0)
    for _ in range(3):
        vs.write_frame(vs.read_frame().resize(width=32))
    vs.release()
    cap = cv2.VideoCapture(str(p)); n = 0
    while cap.read()[0]: n += 1
    cap.release()
    return n == 0, f"3 frames written, {n} readable back"

@check("video: start_recording() to an unwritable path fails silently")
def _():
    vs = VideoStream(0)
    w = cv2.VideoWriter(str(TMP / "src2.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(2): w.write(img(48, 64))
    w.release()
    vs = VideoStream(str(TMP / "src2.mp4"))
    try:
        vs.start_recording("/nonexistent_dir/zzz/out.mp4")
    except Exception:
        return False, "raised"
    ok = vs.writer.isOpened(); vs.release()
    return not ok, "writer not opened but no error was raised"

# ------------------------------------------------- annotated.py / annotations
@check("annotated: copy.deepcopy(AnnotatedImage) returns the wrong type")
def _():
    a = AnnotatedImage(img(), AnnotationSet())
    out = copy.deepcopy(a)
    return not isinstance(out, AnnotatedImage), f"type={type(out).__name__}"

@check("annotated: crop() past the image edge desyncs masks from the image")
def _():
    a = img(50, 50); m = np.zeros((50, 50), np.uint8)
    ai = AnnotatedImage(a, AnnotationSet(masks=[Mask(m)]))
    ai.crop(30, 30, 40, 40)  # asks for 40x40 but only 20x20 exists
    ih, iw = ai.image.shape[:2]; mh, mw = ai.annotations.masks[0].data.shape
    return (ih, iw) != (mh, mw), f"image {iw}x{ih}, mask {mw}x{mh}"

@check("annotated: mask is shifted by 1px relative to the image after flip()")
def _():
    a = np.zeros((10, 10, 3), np.uint8); a[:, 0] = 255   # white first column
    m = np.zeros((10, 10), np.uint8); m[:, 0] = 1
    ai = AnnotatedImage(a, AnnotationSet(masks=[Mask(m)])).flip(horizontal=True)
    img_col = int(np.argmax(ai.image.image[0, :, 0])); mask_col = int(np.argmax(ai.annotations.masks[0].data[0]))
    return img_col != mask_col, f"image content now in column {img_col}, mask in column {mask_col}"

@check("annotated: augment_random() flips/rotates pixels but not annotations")
def _():
    import random
    for seed in range(60):
        random.seed(seed)
        a = img(40, 60); ai = AnnotatedImage(a.copy(), AnnotationSet(boxes=[BoundingBox(2, 2, 10, 10)]))
        ai.augment_random()
        moved = not np.array_equal(ai.image.image, a) and not np.array_equal(
            ai.image.image, np.clip(ai.image.image, 0, 255))
        b = ai.annotations.boxes[0]
        flipped = np.array_equal(ai.image.image, a[:, ::-1]) or np.array_equal(ai.image.image, a[::-1])
        if flipped and (b.x, b.y) == (2, 2):
            return True, "image flipped but box still at (2, 2)"
    return False, ""

@check("annotated: instance-id masks (> 255) are corrupted by uint8 cast")
def _():
    m = np.zeros((20, 20), np.int32); m[5:10, 5:10] = 1000
    ai = AnnotatedImage(img(20, 20), AnnotationSet(masks=[Mask(m)])).flip(horizontal=False, vertical=False)
    return int(ai.annotations.masks[0].data.max()) != 1000, f"max id 1000 -> {int(ai.annotations.masks[0].data.max())}"

@check("annotations: Polygon.bounding_box() drops score")
def _():
    return Polygon([(0, 0), (5, 0), (5, 5)], score=0.9).bounding_box().score is None, ""

# -------------------------------------------------------------- pipeline.py
@check("pipeline: a step returning None (e.g. save) breaks the rest of the pipeline")
def _():
    out = Compose([Transform("save", path=str(TMP / "p.png")), Transform("invert")])(Imazing(img()))
    return out is None, f"pipeline returned {out!r}"

@check("pipeline: OneOf with all-zero weights gives a cryptic numpy error at call time")
def _():
    try:
        step = OneOf([Transform("invert")], weights=[0.0], seed=1)
    except ValueError:
        return False, "rejected at construction with a clear error"
    step(Imazing(img())); return False, ""

@check("pipeline: Transform repr has a dangling comma with no kwargs")
def _():
    r = repr(Transform("invert")); return r.endswith(", )"), r

# ---------------------------------------------------------------- dataset.py
@check("dataset: from_directory() on a missing directory silently returns an empty Dataset")
def _():
    try:
        n = len(Dataset.from_directory(TMP / "no_such_dir"))
    except FileNotFoundError:
        return False, "clear FileNotFoundError"
    return True, f"len={n}, no error"

@check("dataset: split() accepts negative fractions")
def _():
    try:
        a, b, c = Dataset.from_paths([f"{i}.png" for i in range(10)]).split(1.5, -0.25, -0.25, seed=0)
    except ValueError:
        return False, ""
    return True, f"accepted; sizes {len(a)}/{len(b)}/{len(c)}"

# --------------------------------------------------------- dataset_formats.py
def _write_img(p, h=40, w=60):
    cv2.imwrite(str(p), img(h, w))

@check("formats: YOLO loader treats segmentation lines as boxes (reads first 4 numbers)")
def _():
    d = TMP / "yseg"; (d / "images").mkdir(parents=True); (d / "labels").mkdir()
    _write_img(d / "images" / "a.png", 100, 100)
    (d / "labels" / "a.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    (d / "classes.txt").write_text("thing\n")
    ds = Dataset.from_yolo(d / "images", d / "labels", d / "classes.txt")
    a = ds[0].annotations
    return len(a.polygons) == 0, f"polygons={len(a.polygons)} boxes={[(round(b.x),round(b.y),round(b.width),round(b.height)) for b in a.boxes]}"

@check("formats: YOLO loader tries to load non-image files in the image dir")
def _():
    d = TMP / "ynon"; (d / "images").mkdir(parents=True); (d / "labels").mkdir()
    _write_img(d / "images" / "a.png"); (d / "images" / "notes.txt").write_text("x"); (d / "classes.txt").write_text("c\n")
    return len(Dataset.from_yolo(d / "images", d / "labels", d / "classes.txt")) != 1, "non-image file included"

@check("formats: COCO export writes bbox area for polygons")
def _():
    sq = Polygon([(0, 0), (10, 0), (0, 10)], label="t")  # right triangle, true area 50
    ds = Dataset.from_paths([img(40, 40)], [AnnotationSet(polygons=[sq])])
    out = TMP / "coco1"; ds.to_coco(out)
    area = json.loads((out / "annotations.json").read_text())["annotations"][0]["area"]
    return area != 50, f"area={area}, true polygon area=50"

@check("formats: COCO round-trip multiplies annotations")
def _():
    sq = Polygon([(5, 5), (25, 5), (25, 25), (5, 25)], label="t")
    ds = Dataset.from_paths([img(40, 40)], [AnnotationSet(boxes=[BoundingBox(5, 5, 20, 20, label="t")], polygons=[sq])])
    out = TMP / "coco2"; ds.to_coco(out)
    n1 = len(json.loads((out / "annotations.json").read_text())["annotations"])
    ds2 = Dataset.from_coco(out, out / "annotations.json"); out2 = TMP / "coco3"; ds2.to_coco(out2)
    n2 = len(json.loads((out2 / "annotations.json").read_text())["annotations"])
    return n2 != 1, f"1 object -> {n1} annotations -> after reload+save {n2}"

@check("formats: COCO export with copy_images=False references files that don't exist")
def _():
    src = TMP / "orig_pic.png"; _write_img(src)
    out = TMP / "coco4"; Dataset.from_paths([str(src)]).to_coco(out, copy_images=False)
    fn = json.loads((out / "annotations.json").read_text())["images"][0]["file_name"]
    return not (out / fn).exists() and not (src.parent / fn).exists(), f"file_name={fn!r} exists nowhere"

@check("formats: mask lookup breaks for file names containing glob characters ('[1]')")
def _():
    d = TMP / "imm"; (d / "images").mkdir(parents=True); (d / "masks").mkdir()
    _write_img(d / "images" / "photo[1].png"); cv2.imwrite(str(d / "masks" / "photo[1].png"), np.zeros((40, 60), np.uint8))
    ds = Dataset.from_image_mask_folders(d / "images", d / "masks")
    return len(ds[0].annotations.masks) == 0, f"masks found: {len(ds[0].annotations.masks)}"

@check("formats: save_class_folders lets a label escape the output directory (path traversal)")
def _():
    out = TMP / "cls" / "out"
    ds = Dataset.from_paths([img(10, 10)], [AnnotationSet(labels=[imazing.Label("../escaped")])])
    ds.to_class_folders(out)
    return (TMP / "cls" / "escaped").exists(), "wrote outside output_dir"

@check("formats: VOC export declares depth=4 for a BGRA image saved as 3-channel JPEG")
def _():
    out = TMP / "voc1"
    Dataset.from_paths([np.dstack([img(20, 20), np.full((20, 20), 255, np.uint8)])]).to_voc(out)
    import xml.etree.ElementTree as ET
    depth = ET.parse(next((out / "Annotations").glob("*.xml"))).getroot().findtext("size/depth")
    jpg = cv2.imread(str(next((out / "JPEGImages").glob("*.jpg"))), cv2.IMREAD_UNCHANGED)
    return int(depth) != jpg.shape[2], f"declared depth={depth}, actual JPEG channels={jpg.shape[2]}"

@check("formats: image_mask export of a bool/ID mask > 255 loses data")
def _():
    m = np.zeros((20, 20), np.int32); m[2:5, 2:5] = 300
    out = TMP / "imm2"; Dataset.from_paths([img(20, 20)], [AnnotationSet(masks=[Mask(m)])]).to_image_mask_folders(out)
    back = cv2.imread(str(next((out / "masks").glob("*.png"))), cv2.IMREAD_UNCHANGED)
    return int(back.max()) != 300, f"id 300 saved as {int(back.max())}"

@check("dataset: deduplicate(threshold=0) docs promise O(n) set lookup but uses a list")
def _():
    import inspect, imazing.dataset as D
    src = inspect.getsource(D.Dataset.deduplicate)
    return "set()" not in src and "kept_set" not in src, "membership test is `h in kept_hashes` on a list"

# ------------------------------------------------------------------- cli.py
from typer.testing import CliRunner  # noqa: E402
from imazing.cli import app  # noqa: E402
RUN = CliRunner()
_cli_in = TMP / "cli_in.png"; cv2.imwrite(str(_cli_in), img(40, 60))

@check("cli: `rotate in out -45` fails (negative angle parsed as an option)")
def _():
    r = RUN.invoke(app, ["rotate", str(_cli_in), str(TMP / "r.png"), "-45"])
    return r.exit_code != 0, f"exit={r.exit_code}"

@check("cli: `blur --method nonsense` dumps a traceback instead of a clean error")
def _():
    r = RUN.invoke(app, ["blur", str(_cli_in), str(TMP / "b.png"), "--method", "nonsense"])
    return r.exception is not None and not isinstance(r.exception, SystemExit), f"exit={r.exit_code}, unhandled {type(r.exception).__name__}"

@check("cli: saving to a bad extension / missing folder dumps a raw traceback")
def _():
    bad = []
    for out in (TMP / "o.notanimage", TMP / "no_such_dir" / "o.png"):
        r = RUN.invoke(app, ["resize", str(_cli_in), str(out), "--width", "10"])
        if r.exception is not None and not isinstance(r.exception, SystemExit):
            bad.append(type(r.exception).__name__)
    return bool(bad), "unhandled: " + ", ".join(bad)

@check("cli: `python -m imazing` is not available")
def _():
    import importlib.util
    return importlib.util.find_spec("imazing.__main__") is None, "no __main__.py"

# ------------------------------------------------------------------- report
if __name__ == "__main__":
    width = max(len(n) for n, _, _ in RESULTS)
    bugs = 0
    for name, is_bug, detail in RESULTS:
        bugs += is_bug
        print(f"{'BUG' if is_bug else 'ok ':3}  {name}" + (f"\n       -> {detail}" if detail else ""))
    print(f"\n{bugs} of {len(RESULTS)} checks show a defect  (imazing {imazing.__version__})")
