"""One focused test per bug fixed in 1.0.2 that the older suite didn't cover."""

import gzip
import http.server
import json
import threading
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from imazing import ImageLoadError, ImageSaveError, Imazing, VideoStream
from imazing.cli import app


def test_metadata_and_color_space_never_go_stale(color_image):
    im = Imazing()
    im.load(color_image)
    assert im.resize(width=40).metadata["width"] == 40
    im.detect_edges()
    assert im.color_space == "GRAY"
    assert im.convert_color("BGR").image.ndim == 3
    assert im.clone().metadata["channels"] == 3


def test_failed_load_keeps_previous_image_and_paths_work(tmp_path, color_image):
    path = tmp_path / "x.png"
    cv2.imwrite(str(path), color_image)
    im = Imazing(path)
    with pytest.raises(ImageLoadError):
        im.load("no_such_file.png")
    assert np.array_equal(im.image, color_image)
    with pytest.raises(ImageLoadError):
        Imazing("data:image/png;base64,@@@@")


def test_save_converts_color_space_and_rejects_bad_extensions(tmp_path):
    blue = np.zeros((4, 4, 3), np.uint8)
    blue[:] = (255, 0, 0)
    out = tmp_path / "o.png"
    Imazing(blue).convert_color("RGB").save(out)
    assert tuple(cv2.imread(str(out))[0, 0]) == (255, 0, 0)
    for name in ("o", "o.nope"):
        with pytest.raises(ImageSaveError):
            Imazing(blue).save(tmp_path / name)


@pytest.fixture
def gzip_server(color_image):
    body = gzip.compress(cv2.imencode(".bmp", color_image)[1].tobytes())

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/image.bmp"
    server.shutdown()
    server.server_close()


def test_url_decodes_gzip_and_enforces_size_limit(gzip_server, color_image, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    assert np.array_equal(Imazing(gzip_server).image, color_image)
    monkeypatch.setattr(Imazing, "MAX_URL_BYTES", 100)
    with pytest.raises(ImageLoadError, match="limit"):
        Imazing(gzip_server)


def test_brightness_saturates_and_alpha_is_preserved():
    img = np.full((4, 4, 4), 10, np.uint8)
    out = Imazing(img).adjust_brightness_contrast(beta=-30).image
    assert out[0, 0].tolist() == [0, 0, 0, 10]
    assert Imazing(img).invert().image[0, 0].tolist() == [245, 245, 245, 10]
    deep = np.full((2, 2), 20000, np.uint16)
    assert Imazing(deep).adjust_brightness_contrast().image.max() == 20000


def test_geometry_edge_cases(color_image):
    assert np.array_equal(Imazing(color_image).flip(False, False).image, color_image)
    assert Imazing(color_image).crop(-10, 0, 20, 20).shape[:2] == (20, 10)
    with pytest.raises(ValueError):
        Imazing(color_image).crop(500, 0, 5, 5)
    assert Imazing(np.zeros((1, 1000), np.uint8)).resize(width=10).shape == (1, 10)


def test_overlay_honours_its_own_alpha():
    base = np.full((10, 10, 3), 100, np.uint8)
    logo = np.zeros((4, 4, 4), np.uint8)
    logo[:, :, :3] = 200
    logo[:2, :, 3] = 255  # top half opaque, bottom half fully transparent
    out = Imazing(base).overlay_image(logo, 0, 0, alpha=1.0).image
    assert out[0, 0, 0] == 200 and out[3, 0, 0] == 100 and out.shape == (10, 10, 3)


def test_from_clipboard_keeps_alpha(monkeypatch):
    from PIL import Image
    import imazing.core as core

    grab = Mock()
    grab.grabclipboard.return_value = Image.new("RGBA", (3, 3), (1, 2, 3, 4))
    monkeypatch.setattr(core, "ImageGrab", grab)
    assert Imazing.from_clipboard().image[0, 0].tolist() == [3, 2, 1, 4]


def test_template_matching_reports_one_point_per_match(gray_image):
    smooth = cv2.GaussianBlur(gray_image, (0, 0), 3)
    points = Imazing(smooth).match_template(Imazing(smooth[30:60, 40:70].copy()), threshold=0.9)
    assert points == [(40, 30)]
    json.dumps(points)


def test_inspect_report_is_numeric_json(tmp_path, color_image, capsys):
    Imazing(color_image).inspect(out_dir=tmp_path, verbose=False)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert isinstance(report["min"], int) and isinstance(report["mean"], float)
    assert {p.name for p in tmp_path.iterdir()} >= {"gray.png", "edges.png", "annotated.png"}
    assert capsys.readouterr().out == ""


def test_video_processed_frames_are_written(tmp_path, color_image):
    source, target = tmp_path / "in.mp4", tmp_path / "out.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(3):
        writer.write(color_image)
    writer.release()

    with VideoStream(source) as video:
        with pytest.raises(RuntimeError):
            video.write_frame(Imazing(color_image))
        with pytest.raises(OSError):
            video.start_recording(tmp_path / "missing_dir" / "o.mp4")
        video.start_recording(target)
        for frame in video:
            video.write_frame(frame.resize(width=40).convert_color("GRAY"))

    with VideoStream(target) as result:
        assert sum(1 for _ in result) == 3


@pytest.mark.parametrize("args", [
    ["blur", "{in}", "{dir}/o.png", "--method", "nonsense"],
    ["resize", "{in}", "{dir}/o.nope", "--width", "10"],
    ["convert", "{in}", "{dir}/o.png", "--mode", "cmyk"],
])
def test_cli_errors_are_clean(args, tmp_path, color_image):
    cv2.imwrite(str(tmp_path / "in.png"), color_image)
    args = [a.format(**{"in": tmp_path / "in.png", "dir": tmp_path}) for a in args]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error:" in result.output


def test_cli_rotate_accepts_negative_angle(tmp_path, color_image):
    cv2.imwrite(str(tmp_path / "in.png"), color_image)
    result = CliRunner().invoke(
        app, ["rotate", str(tmp_path / "in.png"), str(tmp_path / "o.png"), "-45", "--scale", "0.5"])
    assert result.exit_code == 0, result.output


def test_seeded_augment_random_in_pipeline_is_reproducible(color_image):
    from imazing import Compose, Transform

    def run(seed):
        steps = [Transform("augment_random") for _ in range(8)]
        return Compose(steps, seed=seed)(Imazing(color_image)).image

    assert np.array_equal(run(3), run(3))


def test_region_noise_leaves_the_rest_of_the_image_alone(color_image):
    out = Imazing(color_image).add_noise(region=(10, 10, 20, 20), seed=1).image
    assert not np.array_equal(out[10:30, 10:30], color_image[10:30, 10:30])
    assert np.array_equal(out[40:], color_image[40:])


def test_class_list_can_be_given_explicitly(tmp_path, color_image):
    from imazing import AnnotationSet, BoundingBox, Dataset

    ds = Dataset.from_paths([color_image], [AnnotationSet(boxes=[BoundingBox(1, 1, 5, 5, label="dog")])])
    ds.to_coco(tmp_path, class_names=["cat", "dog"])
    data = json.loads((tmp_path / "annotations.json").read_text(encoding="utf-8"))
    assert {c["name"]: c["id"] for c in data["categories"]} == {"cat": 1, "dog": 2}
    assert data["annotations"][0]["category_id"] == 2
