import importlib.util
import shutil

import cv2
import numpy as np
import pytest

from imazing import Imazing

_HAS_PYTESSERACT = importlib.util.find_spec("pytesseract") is not None
_HAS_TESSERACT_BINARY = shutil.which("tesseract") is not None
_HAS_PYZBAR = importlib.util.find_spec("pyzbar") is not None
_HAS_QRCODE = importlib.util.find_spec("qrcode") is not None

requires_ocr = pytest.mark.skipif(
    not (_HAS_PYTESSERACT and _HAS_TESSERACT_BINARY),
    reason="pytesseract and/or the tesseract binary is not installed (pip install 'imazing[ocr]')",
)
requires_qr = pytest.mark.skipif(
    not _HAS_PYZBAR, reason="pyzbar is not installed (pip install 'imazing[qr]')"
)
requires_qrcode_lib = pytest.mark.skipif(
    not _HAS_QRCODE, reason="qrcode (test-only, dev extra) is not installed"
)


class TestDetectContours:
    def test_returns_a_list(self, color_image):
        contours = Imazing(color_image).detect_contours()
        assert isinstance(contours, list)

    def test_finds_the_synthetic_rectangle(self, color_image):
        # conftest's color_image fixture draws a solid white rectangle --
        # there should be at least one contour of meaningful size.
        contours = Imazing(color_image).detect_contours(min_area=100)
        assert len(contours) >= 1

    def test_runs_on_bgra_image_without_crashing(self, bgra_image):
        contours = Imazing(bgra_image).detect_contours()
        assert isinstance(contours, list)

    def test_runs_on_already_hsv_image_without_crashing(self, color_image):
        """Regression test: detect_contours used to assume any 3-channel
        image was BGR, misreading HSV values as BGR instead of converting
        from the image's actual current color space."""
        contours = Imazing(color_image).convert_color("HSV").detect_contours()
        assert isinstance(contours, list)


class TestMatchTemplate:
    def test_finds_a_template_cropped_from_the_same_image(self, color_image):
        template = color_image[30:60, 40:70].copy()
        points = Imazing(color_image).match_template(template, threshold=0.9)
        assert len(points) >= 1

    def test_works_on_grayscale_images(self, gray_image):
        template = gray_image[30:60, 40:70].copy()
        points = Imazing(gray_image).match_template(template, threshold=0.9)
        assert len(points) >= 1


class TestDetectFaces:
    def test_runs_without_error_and_returns_iterable(self, color_image):
        # Haar cascades are OpenCV's pretrained model, not this library's
        # own logic -- we're testing that the call succeeds and returns a
        # sane type, not detection accuracy on synthetic noise.
        faces = Imazing(color_image).detect_faces()
        assert hasattr(faces, "__len__")

    def test_runs_on_bgra_image_without_crashing(self, bgra_image):
        faces = Imazing(bgra_image).detect_faces()
        assert hasattr(faces, "__len__")

    def test_no_faces_gives_an_empty_n_by_4_array(self):
        """Used to be a bare ``()`` when nothing was found and an ndarray otherwise."""
        faces = Imazing(np.full((120, 120, 3), 127, dtype=np.uint8)).detect_faces()
        assert isinstance(faces, np.ndarray)
        assert faces.shape == (0, 4)
        assert faces.dtype == np.int32
        assert [tuple(f) for f in faces] == []

    def test_accepts_a_pathlib_cascade_path(self, color_image):
        from pathlib import Path

        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        faces = Imazing(color_image).detect_faces(cascade_path=path)
        assert faces.shape[1:] == (4,)

    def test_tuning_arguments_do_not_break_a_real_detection(self, color_image):
        faces = Imazing(color_image).detect_faces(scale_factor=1.2, min_neighbors=6, min_size=30, max_size=(90, 90))
        assert faces.shape[1:] == (4,)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"scale_factor": 1.0},
            {"scale_factor": 0.5},
            {"min_neighbors": -1},
            {"min_size": 0},
            {"min_size": "big"},
            {"max_size": (10,)},
            {"max_size": (-5, 20)},
        ],
    )
    def test_invalid_tuning_values_raise_value_error(self, color_image, kwargs):
        with pytest.raises(ValueError):
            Imazing(color_image).detect_faces(**kwargs)

    def test_missing_cascade_file_raises_file_not_found(self, color_image, tmp_path):
        with pytest.raises(FileNotFoundError, match="nope.xml"):
            Imazing(color_image).detect_faces(cascade_path=str(tmp_path / "nope.xml"))

    def test_corrupt_cascade_file_raises_imazing_error(self, color_image, tmp_path):
        """Depending on the OpenCV build, a bad file either raises or loads empty; both become ImazingError."""
        from imazing.exceptions import ImazingError

        bad = tmp_path / "bad.xml"
        bad.write_text("this is not a cascade")
        with pytest.raises(ImazingError, match="bad.xml"):
            Imazing(color_image).detect_faces(cascade_path=str(bad))


class _FakeCascade:
    """Stands in for cv2.CascadeClassifier and records how it is used."""

    instances = 0
    calls = []

    def __init__(self, path):
        type(self).instances += 1

    def empty(self):
        return False

    def detectMultiScale(self, gray, **kwargs):
        type(self).calls.append(kwargs)
        return np.array([[1, 2, 3, 4]])


@pytest.fixture
def fake_cascade(monkeypatch):
    import imazing.features as features_module

    def reset():
        features_module._cascade_cache.__dict__.pop("items", None)   # never let a fake leak into other tests

    reset()
    _FakeCascade.instances, _FakeCascade.calls = 0, []
    monkeypatch.setattr(features_module.cv2, "CascadeClassifier", _FakeCascade)
    yield _FakeCascade
    reset()


class TestDetectFacesCascadeHandling:
    def test_cascade_is_built_once_and_reused_across_calls(self, color_image, fake_cascade):
        im = Imazing(color_image)
        for _ in range(3):
            im.detect_faces()
        assert fake_cascade.instances == 1
        assert len(fake_cascade.calls) == 3

    def test_each_cascade_path_gets_its_own_cache_entry(self, color_image, fake_cascade, tmp_path):
        custom = tmp_path / "custom.xml"
        custom.write_text("<x/>")
        im = Imazing(color_image)
        im.detect_faces()
        im.detect_faces(cascade_path=str(custom))
        im.detect_faces(cascade_path=str(custom))
        assert fake_cascade.instances == 2

    def test_cache_is_per_thread_because_classifiers_are_not_thread_safe(self, color_image, fake_cascade):
        import threading

        im = Imazing(color_image)
        im.detect_faces()
        worker = threading.Thread(target=im.detect_faces)
        worker.start()
        worker.join()
        assert fake_cascade.instances == 2

    def test_defaults_match_the_historic_hardcoded_values(self, color_image, fake_cascade):
        Imazing(color_image).detect_faces()
        assert fake_cascade.calls[-1] == {"scaleFactor": 1.1, "minNeighbors": 4}

    def test_tuning_arguments_are_forwarded_to_opencv(self, color_image, fake_cascade):
        Imazing(color_image).detect_faces(scale_factor=1.25, min_neighbors=7, min_size=30, max_size=(200, 150))
        assert fake_cascade.calls[-1] == {
            "scaleFactor": 1.25,
            "minNeighbors": 7,
            "minSize": (30, 30),
            "maxSize": (200, 150),
        }

    def test_result_is_a_normalised_int32_array(self, color_image, fake_cascade):
        faces = Imazing(color_image).detect_faces()
        assert faces.dtype == np.int32 and faces.tolist() == [[1, 2, 3, 4]]


@requires_qr
@requires_qrcode_lib
class TestDecodeQrBarcode:
    def test_decodes_a_real_qr_code(self, tmp_path):
        import qrcode

        payload = "https://github.com/MeetRVyas/imazing"
        img = qrcode.make(payload)
        path = tmp_path / "qr.png"
        img.save(str(path))

        results = Imazing(str(path)).decode_qr_barcode()
        assert len(results) == 1
        assert results[0]["data"] == payload
        assert results[0]["type"] == "QRCODE"

    def test_no_qr_code_returns_empty_list(self, color_image):
        results = Imazing(color_image).decode_qr_barcode()
        assert results == []


class TestDecodeQrBarcodeMissingDependency:
    def test_raises_import_error_when_pyzbar_unavailable(self, color_image, monkeypatch):
        import imazing.features as features_module

        monkeypatch.setattr(features_module, "qr_decode", None)
        with pytest.raises(ImportError):
            Imazing(color_image).decode_qr_barcode()


@requires_ocr
class TestOcrText:
    def test_extracts_real_text(self):
        img = np.full((100, 400, 3), 255, dtype=np.uint8)
        cv2.putText(img, "HELLO IMAZING", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        text = Imazing(img).ocr_text()
        assert "HELLO" in text.upper()


class TestOcrTextMissingDependency:
    def test_raises_import_error_when_pytesseract_unavailable(self, color_image, monkeypatch):
        import imazing.features as features_module

        monkeypatch.setattr(features_module, "pytesseract", None)
        with pytest.raises(ImportError):
            Imazing(color_image).ocr_text()
