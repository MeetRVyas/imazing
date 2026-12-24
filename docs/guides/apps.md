[← API reference](../API.md)

# Apps: whole tasks in a few lines

`imazing.apps` builds complete tasks on top of the core library.

```python
from imazing.apps import scan_document, anonymize

scan_document("receipt.jpg", mode="bw").save("flat.png")
anonymize("group.jpg").save("safe.jpg")
```

Image functions accept anything `Imazing()` accepts, never modify what you pass in, and work in 8-bit BGR.

| Task | Functions |
|---|---|
| [Scan a document](#document-scanner) | `find_document`, `scan_document` |
| [Hide faces, codes, text](#anonymizer) | `anonymize`, `anonymize_folder`, `anonymize_video`, `find_sensitive` |
| [Comparison grids](#montage) | `montage`, `compare` |
| [Spot differences](#diff-and-screen) | `visual_diff`, `find_on_screen` |
| [Motion and video](#motion-and-video) | `MotionDetector`, `detect_motion`, `process_video` |
| [Join and match photos](#panorama-and-matching) | `stitch`, `align_images`, `find_object` |
| [Markers](#markers) | `generate_marker`, `find_markers`, `overlay_on_marker`, `marker_poses` |
| [Camera calibration](#calibration) | `calibrate_camera`, `find_chessboard`, `CameraCalibration` |

## Document scanner

```python
from imazing.apps import find_document, scan_document

outline = find_document("desk.jpg")        # Polygon (4 corners) or None
page = scan_document("desk.jpg")           # flattened; raises ImazingError if none found
page = scan_document("desk.jpg", corners=[(52, 40), (610, 66), (590, 800), (30, 770)])
text = scan_document("desk.jpg", mode="bw").ocr_text()
```

`mode` is `color`, `gray` or `bw`.

Detection works best with the whole sheet in frame, evenly lit, on a surface that differs from it in brightness or colour. A heavy shadow across the paper, or a strongly patterned surface such as brickwork, can make it report no document or put a corner in the wrong place, so look at the result when it matters and pass `corners=` when it misses. Expect it to take up to about a second per photo.

The output's proportions follow the edge lengths in the photo, so pass `size=(width, height)` if you know the paper size and the shot is steeply tilted.

## Anonymizer

```python
from imazing.apps import anonymize, anonymize_folder, anonymize_video

anonymize("team.jpg", targets=["faces", "codes"], method="blur").save("safe.jpg")
results = anonymize_folder("raw/", "clean/", recursive=True)
stats = anonymize_video("street.mp4", "safe.mp4", hold=8)
```

- `targets`: `"faces"`, `"codes"` (needs the `qr` extra), `"text"` (needs `ocr`), a function `Imazing -> boxes`, or a list of these.
- `method`: `pixelate`, `blur` or `blackout`. `strength` is the number of mosaic blocks (pixelate) or the kernel size (blur).
- `detector_options={"faces": {"min_neighbors": 6}}` tunes a finder.
- `anonymize_folder` returns one `FileResult` per image; a failed file has `error` set and nothing written.
- `anonymize_video` reads the video twice and also covers frames within `hold` of a detection, because detectors flicker. Audio is dropped.

**Not a privacy guarantee.** Face detection here is OpenCV's frontal Haar cascade: it misses profiles, tilted and small faces. Check the output before publishing it.

## Montage

```python
from imazing.apps import compare, montage

montage(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], cols=2, labels=["a", "b", "c", "d"]).save("grid.jpg")
compare("before.jpg", "after.jpg").save("side_by_side.jpg")
```

## Diff and screen

```python
from imazing.apps import find_on_screen, visual_diff

result = visual_diff("old_ui.png", "new_ui.png")
if not result.identical:
    print(result.changed_fraction, result.regions.boxes)
    result.image.save("changes.png")

buttons = find_on_screen("ok_button.png", scales=(1.0, 1.5, 2.0))   # needs the desktop extra
```

`align=True` registers two photos taken from slightly different positions before comparing.

## Motion and video

```python
from imazing import VideoStream
from imazing.apps import MotionDetector, detect_motion, process_video

events = detect_motion("cctv.mp4", output_path="marked.mp4")
for event in events:
    print(f"{event.start_time:.1f}s - {event.end_time:.1f}s")

process_video("in.mp4", "out.mp4", lambda frame: frame.detect_edges())

detector = MotionDetector(min_area=800)
for frame in VideoStream(0):              # live camera
    frame.draw(detector.update(frame))
```

The camera must be still. Audio is not carried over.

## Panorama and matching

```python
from imazing.apps import align_images, find_object, stitch

stitch(["left.jpg", "middle.jpg", "right.jpg"]).save("wide.jpg")   # mode="scans" for flat pieces
aligned = align_images("filled_form.jpg", "blank_form.jpg").image
outline = find_object("book_cover.jpg", "shelf.jpg")               # Polygon or None
```

All three need textured images. Unlike `find_template`, `find_object` copes with rotation, scale and perspective.

## Markers

```python
from imazing.apps import find_markers, generate_marker, marker_poses, overlay_on_marker

generate_marker(7, size=400).save("marker7.png")        # print this
found = find_markers("desk.jpg")                        # box.text is the id
overlay_on_marker("desk.jpg", "poster.jpg", marker_id=7).save("ar.jpg")
poses = marker_poses("desk.jpg", marker_length=0.05, calibration=camera)   # metres
```

For `marker_poses`, measure the printed **black square**, not the sheet or its white margin.

## Calibration

```python
from imazing.apps import CameraCalibration, calibrate_camera

camera = calibrate_camera(glob.glob("boards/*.jpg"), pattern_size=(9, 6), square_size=0.025)
print(camera.error)                      # RMS pixels; below about 0.5 is good
camera.save("camera.json")
CameraCalibration.load("camera.json").undistort("photo.jpg").save("straight.jpg")
```

`pattern_size` counts inner corners. Use 10 to 20 sharp photos with the board at varied angles.

Already know your camera's intrinsics? Build it directly: `CameraCalibration([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], [k1, k2, p1, p2, k3], (width, height))`.
