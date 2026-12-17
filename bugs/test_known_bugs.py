"""One test per bug in BUGS.md. Each asserts the *correct* behaviour.

Every test is a strict xfail, so CI stays green while the bug exists. Once you
fix a bug its test "XPASSes", which fails the run: remove that @bug marker.

    pytest tests/test_known_bugs.py              # summary
    pytest tests/test_known_bugs.py --runxfail   # show each failure
"""

from __future__ import annotations

import base64
import copy
import gzip
import http.server
import json
import pickle
import random
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from imazing import (
    AnnotatedImage, AnnotationSet, BoundingBox, Compose, Dataset, ImageLoadError,
    Imazing, Label, Mask, Polygon, Transform, VideoStream,
)


def bug(bug_id):
    return pytest.mark.xfail(strict=True, reason=bug_id)


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def flat(value=100, shape=(40, 60, 3), dtype=np.uint8):
    return np.full(shape, value, dtype)


def write(path, image=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), flat() if image is None else image)
    return str(path)


def one_box(label="a", coords=(1, 2, 3, 4)):
    return AnnotationSet(boxes=[BoundingBox(*coords, label=label)])


def read_json(path):
    return json.loads(Path(path).read_text())


# --- High -------------------------------------------------------------------

@bug("B01")
def test_b01_export_into_source_folder_keeps_every_image():
    write("src/000000.jpg", flat(0))
    write("src/000001.jpg", flat(255))
    reordered = Dataset.from_directory("src").subset([1, 0])
    try:
        reordered.to_coco("src")
    except ValueError:
        return  # refusing is a valid fix
    values = sorted(int(cv2.imread(f"src/00000{i}.jpg")[0, 0, 0]) for i in (0, 1))
    assert values == [0, 255]


@bug("B02")
def test_b02_mask_stays_aligned_with_image():
    image = flat(0, (10, 10, 3))
    image[:, 0] = 255
    mask = np.zeros((10, 10), np.uint8)
    mask[:, 0] = 1
    pair = AnnotatedImage(image, AnnotationSet(masks=[Mask(mask)])).flip()
    assert np.array_equal(pair.annotations.masks[0].data == 1, pair.image.image[:, :, 0] == 255)

    full = AnnotatedImage(flat(0, (4, 4, 3)), AnnotationSet(masks=[Mask(np.ones((4, 4), np.uint8))]))
    full.resize(width=40, height=40)
    assert full.annotations.masks[0].data.all()


@bug("B03")
def test_b03_mask_class_ids_above_255_survive():
    mask = Mask(np.full((40, 60), 300, np.int32))
    padded = AnnotatedImage(flat(), AnnotationSet(masks=[copy.copy(mask)])).pad(1, 1, 1, 1)
    assert padded.annotations.masks[0].data.max() == 300
    ds = Dataset.from_paths([write("a.png")], [AnnotationSet(masks=[mask])])
    try:
        ds.to_image_mask_folders("out")
    except ValueError:
        return
    assert cv2.imread("out/masks/000000.png", cv2.IMREAD_UNCHANGED).max() == 300


@bug("B04")
def test_b04_augment_random_moves_annotations_with_pixels():
    for seed in range(40):
        random.seed(seed)
        np.random.seed(seed)
        image = flat(0, (100, 100, 3))
        image[:30, :30] = 255
        pair = AnnotatedImage(image, AnnotationSet(boxes=[BoundingBox(0, 0, 30, 30)]))
        try:
            pair.augment_random()
        except (AttributeError, NotImplementedError, TypeError):
            return  # disabling it on annotated images is a valid fix
        ys, xs = np.nonzero(cv2.blur(pair.image.image, (9, 9))[:, :, 0] > 150)
        box = pair.annotations.boxes[0]
        assert box.x <= xs.mean() <= box.x2 and box.y <= ys.mean() <= box.y2, f"seed {seed}"


@bug("B05")
def test_b05_coco_category_ids_are_stable_across_splits():
    path = write("a.png")
    full = Dataset.from_paths([path, path], [one_box("cat"), one_box("dog")])
    full.to_coco("train")
    full.subset([1]).to_coco("val")  # adjust if your fix adds a class list argument

    def ids(folder):
        return {c["name"]: c["id"] for c in read_json(f"{folder}/annotations.json")["categories"]}

    assert ids("train")["dog"] == ids("val")["dog"]


@bug("B06")
def test_b06_coco_round_trip_does_not_duplicate_objects():
    write("in/a.png")
    Path("in.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "a.png"}],
        "categories": [{"id": 1, "name": "cat"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10],
                         "segmentation": [[1, 1, 11, 1, 11, 11]]}],
    }))
    Dataset.from_coco("in", "in.json").to_coco("out")
    assert len(read_json("out/annotations.json")["annotations"]) == 1


@bug("B07")
def test_b07_copy_and_pickle_return_the_same_type():
    for original in (Imazing(flat()), AnnotatedImage(flat())):
        for duplicate in (copy.copy, copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))):
            assert type(duplicate(original)) is type(original)


@bug("B08")
def test_b08_single_channel_results_update_color_space():
    for operation in ("detect_edges", "segment_threshold"):
        img = getattr(Imazing(flat()), operation)()
        assert img.color_space == "GRAY"
        img.detect_contours()


def _record(transform):
    write_video = cv2.VideoWriter("in.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(3):
        write_video.write(flat(0, (48, 64, 3)))
    write_video.release()
    stream = VideoStream("in.mp4")
    stream.start_recording("out.mp4")
    try:
        while (frame := stream.read_frame()) is not None:
            stream.write_frame(transform(frame))
    finally:
        stream.release()
    capture, count = cv2.VideoCapture("out.mp4"), 0
    while capture.read()[0]:
        count += 1
    return count


@bug("B09")
def test_b09_mismatched_frames_are_not_silently_dropped():
    for transform in (lambda f: f.resize(width=32), lambda f: f.convert_color("gray")):
        try:
            assert _record(transform) == 3
        except (ValueError, cv2.error):
            pass  # raising is a valid fix


@bug("B09")
def test_b09_unwritable_recording_path_raises():
    _record(lambda f: f)
    stream = VideoStream("in.mp4")
    try:
        with pytest.raises((OSError, ValueError, RuntimeError)):
            stream.start_recording("missing_dir/out.mp4")
    finally:
        stream.release()


@bug("B10")
def test_b10_16_bit_data_is_not_saturated():
    def deep():
        return Imazing(flat(30000, (20, 20), np.uint16))

    for img in (deep().adjust_brightness_contrast(), deep().add_noise()):
        assert img.image.dtype == np.uint16
    try:
        deep().save("x.jpg")
    except (ValueError, cv2.error):
        return
    assert abs(int(cv2.imread("x.jpg", cv2.IMREAD_UNCHANGED)[0, 0]) - 117) <= 3


# --- Medium -----------------------------------------------------------------

@bug("B11")
def test_b11_load_keeps_metadata_current():
    img = Imazing().load(write("a.png"))
    assert img.metadata["width"] == 60
    img.clone()
    assert img.resize(width=30).metadata["width"] == 30


@bug("B12")
def test_b12_load_raises_instead_of_keeping_old_image():
    img = Imazing(flat())
    with pytest.raises(ImageLoadError):
        img.load("typo.png")


@bug("B13")
def test_b13_pathlib_paths_are_accepted():
    path = Path(write("a.png"))
    assert Imazing(path).shape == (40, 60, 3)
    assert Dataset.from_paths([path]).validate().is_clean


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    png = cv2.imencode(".png", flat())[1].tobytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            truncated = self.path == "/truncated"
            body = png[:10] if truncated else gzip.compress(png)
            self.send_response(200)
            if not truncated:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(1000 if truncated else len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@bug("B14")
def test_b14_url_loading_handles_gzip(server):
    assert Imazing(f"{server}/gzip").shape == (40, 60, 3)


@bug("B14")
def test_b14_broken_download_raises_image_load_error(server):
    with pytest.raises(ImageLoadError):
        Imazing(f"{server}/truncated")


@bug("B15")
def test_b15_crop_past_edge_keeps_annotations_inside():
    annotations = AnnotationSet(boxes=[BoundingBox(12, 12, 30, 30)],
                                masks=[Mask(np.zeros((20, 20), np.uint8))])
    pair = AnnotatedImage(flat(0, (20, 20, 3)), annotations).crop(10, 10, 30, 30)
    height, width = pair.image.shape[:2]
    assert pair.annotations.boxes[0].x2 <= width and pair.annotations.boxes[0].y2 <= height
    pair.clone()


@bug("B16")
def test_b16_flip_with_both_axes_off_changes_nothing():
    image = flat(0, (10, 10, 3))
    image[0, 0] = 255
    try:
        result = Imazing(image).flip(horizontal=False, vertical=False).image
    except ValueError:
        return
    assert np.array_equal(result, image)


@bug("B17")
def test_b17_alpha_is_preserved():
    opaque = flat(255, (100, 100, 4))
    for img in (Imazing(opaque).invert(), Imazing(opaque).add_noise("gaussian"),
                Imazing(opaque).add_noise("salt_pepper")):
        assert (img.image[:, :, 3] == 255).all()


@bug("B18")
def test_b18_sobel_saturates():
    step = np.tile(np.r_[np.zeros(5), np.full(5, 16)].astype(np.uint8), (10, 1))
    assert Imazing(step).detect_edges("sobel").image.max() == 255


@bug("B19")
def test_b19_darkening_clips_at_zero():
    assert Imazing(flat(10)).adjust_brightness_contrast(beta=-100).image.max() == 0


@bug("B20")
def test_b20_save_respects_color_space():
    blue = flat((255, 0, 0))
    Imazing(blue).convert_color("rgb").save("a.png")
    assert cv2.imread("a.png")[0, 0].tolist() == [255, 0, 0]
    uri = Imazing(blue).convert_color("rgb").to_base64(".png")
    assert Imazing(uri).image[0, 0].tolist() == [255, 0, 0]


@bug("B21")
def test_b21_drawing_accepts_bounding_box_floats():
    box = BoundingBox(1.0, 2.0, 5.0, 5.0)
    img = Imazing(flat())
    img.draw_rect(box.x, box.y, box.width, box.height)
    img.draw_circle(box.x, box.y, box.width)
    img.draw_text("a", box.x, box.y)
    img.overlay_image(flat(0, (5, 5, 3)), box.x, box.y)


@bug("B22")
def test_b22_transparent_overlay_on_color_image():
    assert Imazing(flat()).overlay_image(flat(0, (5, 5, 4))).shape == (40, 60, 3)


@bug("B23")
def test_b23_colored_qr_code_decodes():
    qrcode = pytest.importorskip("qrcode")
    pytest.importorskip("pyzbar.pyzbar")
    modules = np.array(qrcode.make("hello").convert("L"))
    image = np.full(modules.shape + (3,), 255, np.uint8)
    image[modules < 128] = (255, 0, 0)  # blue on white
    assert [c["data"] for c in Imazing(image).decode_qr_barcode()] == ["hello"]


@bug("B24")
def test_b24_coco_export_accepts_numpy_numbers():
    path = write("a.png")
    for number_type in (np.int32, np.float32):
        coords = [number_type(v) for v in (1, 2, 3, 4)]
        Dataset.from_paths([path], [one_box(coords=coords)]).to_coco("out")
        read_json("out/annotations.json")


@bug("B25")
def test_b25_coco_polygon_area():
    triangle = AnnotationSet(polygons=[Polygon([(0, 0), (10, 0), (0, 10)], label="t")])
    Dataset.from_paths([write("a.png")], [triangle]).to_coco("out")
    assert read_json("out/annotations.json")["annotations"][0]["area"] == pytest.approx(50)


@bug("B26")
def test_b26_annotations_without_copies_use_original_names():
    ds = Dataset.from_paths([write("src/cat.png")], [one_box()])
    ds.to_coco("coco", copy_images=False)
    ds.to_yolo("yolo", ["a"], copy_images=False)
    ds.to_voc("voc", copy_images=False)
    assert read_json("coco/annotations.json")["images"][0]["file_name"].endswith("cat.png")
    assert Path("yolo/labels/cat.txt").exists()
    assert "cat.png" in next(Path("voc/Annotations").glob("*.xml")).read_text()


@bug("B27")
def test_b27_mask_found_for_names_with_brackets():
    write("images/img[1].png")
    write("masks/img[1].png", flat(0, (40, 60)))
    assert len(Dataset.from_image_mask_folders("images", "masks")[0].annotations.masks) == 1


@bug("B28")
def test_b28_palette_masks_keep_class_ids():
    from PIL import Image

    write("images/a.png", flat(0, (4, 4, 3)))
    Path("masks").mkdir()
    mask = Image.fromarray(np.full((4, 4), 1, np.uint8), mode="P")
    mask.putpalette([0, 0, 0, 128, 0, 0] + [0] * 762)
    mask.save("masks/a.png")
    data = Dataset.from_image_mask_folders("images", "masks")[0].annotations.masks[0].data
    assert np.unique(data).tolist() == [1]


@bug("B29")
def test_b29_split_honours_fractions():
    ds = Dataset.from_paths([write("a.png")] * 5)
    assert len(ds.split(0.5, 0.5, 0.0, seed=0)[2]) == 0
    with pytest.raises(ValueError):
        ds.split(1.2, -0.2, 0.0)


@bug("B30")
def test_b30_seed_makes_noise_reproducible():
    def run():
        return Compose([Transform("add_noise")], seed=1)(Imazing(flat())).image

    assert np.array_equal(run(), run())


@bug("B31")
def test_b31_labels_cannot_escape_output_folder():
    ds = Dataset.from_paths([write("a.png")], [AnnotationSet(labels=[Label("../escaped")])])
    try:
        ds.to_class_folders("out/classes")
    except ValueError:
        return
    assert not Path("out/escaped").exists()


def _yolo_folder(label_line):
    write("images/a.png")
    Path("labels").mkdir()
    Path("labels/a.txt").write_text(label_line)
    Path("classes.txt").write_text("x")


@bug("B32")
def test_b32_yolo_polygon_lines_are_not_misread():
    _yolo_folder("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    try:
        box = Dataset.from_yolo("images", "labels", "classes.txt")[0].annotations.boxes[0]
    except ValueError:
        return
    assert (box.x, box.y, box.width, box.height) == pytest.approx((6, 4, 48, 32))


@bug("B32")
def test_b32_yolo_import_skips_non_images():
    _yolo_folder("0 0.5 0.5 0.1 0.1\n")
    Path("images/notes.txt").write_text("not an image")
    assert len(Dataset.from_yolo("images", "labels", "classes.txt")) == 1


# --- Low --------------------------------------------------------------------

@bug("B33")
@pytest.mark.parametrize("source", [b"", "empty.jpg", "data:image/png;base64,abc"])
def test_b33_bad_input_raises_image_load_error(source):
    Path("empty.jpg").write_bytes(b"")
    with pytest.raises(ImageLoadError):
        Imazing(source)


@bug("B34")
def test_b34_default_drawing_is_visible_on_grayscale():
    img = Imazing(flat(128, (50, 50))).draw_rect(5, 5, 20, 20)
    assert img.image[5, 5] != 0


@bug("B35")
def test_b35_report_values_are_numbers():
    Imazing(flat()).inspect("report")
    report = read_json("report/report.json")
    assert isinstance(report["min"], int) and isinstance(report["max"], int)


@bug("B36")
def test_b36_oversized_template_is_rejected():
    try:
        matches = Imazing(flat(shape=(10, 10, 3))).match_template(flat(shape=(40, 40, 3)))
    except (ValueError, cv2.error):
        return
    assert matches == []


@bug("B37")
def test_b37_grabcut_accepts_bgra():
    noise = np.random.default_rng(0).integers(0, 255, (40, 40, 4), np.uint8)
    assert Imazing(noise).remove_background_grabcut((5, 5, 25, 25)).shape == (40, 40, 4)


@bug("B38")
def test_b38_masks_can_be_compared():
    assert Mask(np.zeros((2, 2))) == Mask(np.zeros((2, 2)))


@bug("B39")
def test_b39_voc_depth_matches_exported_image():
    ds = Dataset.from_paths([write("a.png", flat(shape=(5, 5, 4)))])
    ds.to_voc("voc")
    depth = Path("voc/Annotations/000000.xml").read_text().split("<depth>")[1].split("<")[0]
    assert int(depth) == cv2.imread("voc/JPEGImages/000000.jpg", cv2.IMREAD_UNCHANGED).shape[2]


@bug("B40")
def test_b40_missing_directory_raises():
    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        Dataset.from_directory("no_such_folder")


@bug("B41")
def test_b41_clipboard_handles_every_image_mode(monkeypatch):
    from PIL import Image, ImageGrab

    red = Image.new("P", (6, 4), 1)
    red.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    for picture in (red, Image.new("LA", (6, 4)), Image.new("1", (6, 4))):
        monkeypatch.setattr(ImageGrab, "grabclipboard", lambda picture=picture: picture)
        img = Imazing.from_clipboard()
        if picture is red:
            assert img.image[0, 0].tolist() == [0, 0, 255]


@bug("B42")
def test_b42_geometry_accepts_float64_and_thin_images():
    corners = np.array([[0, 0], [9, 0], [9, 9], [0, 9]], dtype=np.float64)
    Imazing(flat()).warp_perspective(corners, corners, (10, 10))
    assert Imazing(flat(shape=(1, 1000, 3))).resize(width=10).shape[:2] == (1, 10)


@bug("B43")
def test_b43_cli_reports_bad_options_without_traceback():
    from typer.testing import CliRunner

    from imazing.cli import app

    result = CliRunner().invoke(app, ["blur", write("a.png"), "b.png", "--method", "nope"])
    assert result.exit_code != 0 and isinstance(result.exception, SystemExit)


@bug("B44")
def test_b44_base64_uses_standard_mime_type():
    uri = Imazing(flat()).to_base64()
    assert uri.startswith("data:image/jpeg;base64,")
    base64.b64decode(uri.split(",", 1)[1])
