[← API reference](../API.md)

# Command line

```bash
imazing [--verbose|-v] COMMAND [ARGS]...
imazing --version
imazing COMMAND --help
```

`INPUT` must be a local file. Exit codes are `0` for success, `2` for usage errors (including a missing input file) and `1` for other failures.

## `imazing info INPUT`

Show size, channels and pixel statistics.

**Parameters**

- `INPUT`: Image to read.

**Returns**

Prints one `name: value` line per statistic.

**Raises**

Exit 1 if the image can't be loaded.

**Example**

```bash
imazing info photo.jpg
```

## `imazing resize INPUT OUTPUT`

Resize an image.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `--width`: Target width.
- `--height`: Target height. Give at least one.

**Returns**

Writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 if neither size is given or the image can't be loaded.

**Example**

```bash
imazing resize photo.jpg small.jpg --width 800
```

## `imazing convert INPUT OUTPUT --mode MODE`

Change color space. Use `gray` or `bgr` for viewable files; `hsv`, `lab` and `rgb` store raw channel values.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `--mode`: Required.

**Returns**

Writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 for an unknown mode or unreadable image.

**Example**

```bash
imazing convert photo.jpg gray.jpg --mode gray
```

## `imazing rotate INPUT OUTPUT ANGLE`

Rotate about the center.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `ANGLE`: Degrees, counter-clockwise. Put `--` before a negative value.
- `--scale`: Zoom factor, default 1.0.

**Returns**

Writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 if the image can't be loaded.

**Example**

```bash
imazing rotate photo.jpg left.jpg 90
imazing rotate photo.jpg right.jpg -- -90
```

## `imazing blur INPUT OUTPUT`

Blur an image.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `--method`: `gaussian` (default), `median`, `box` or `bilateral`.
- `--ksize`: Kernel size, default 5.

**Returns**

Writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 if the image can't be loaded. Other invalid values print a Python error.

**Example**

```bash
imazing blur photo.jpg soft.jpg --ksize 9
```

## `imazing edges INPUT OUTPUT`

Detect edges.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `--method`: `canny` (default) or `sobel`.
- `--t1`: Canny lower threshold, default 100.
- `--t2`: Canny upper threshold, default 200.

**Returns**

Writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 if the image can't be loaded. Other invalid values print a Python error.

**Example**

```bash
imazing edges photo.jpg edges.png
```

## `imazing faces INPUT OUTPUT`

Outline detected faces. The command only draws rectangles; to blur or pixelate faces, use `detect_faces()` with `region=` in Python (see [Regional operations](../API.md#regional-operations)).

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Where to save the result.
- `--cascade`: Custom Haar cascade XML file. Default is OpenCV's frontal-face model.
- `--scale-factor`: Step between image-pyramid scales. Must be greater than 1; the default is 1.1. Smaller finds more faces and takes longer.
- `--min-neighbors`: How many overlapping detections a face needs to be kept. Must be 0 or more; the default is 4. Raise it (5 to 8) to cut false positives.
- `--min-size`: Ignore faces smaller than this many pixels. It is a square size, so `--min-size 40` means 40 × 40.

Options you leave out use the library defaults.

**Returns**

Prints `Found N face(s).`, draws a rectangle around each one, writes `OUTPUT` and prints `Saved <path>`.

**Raises**

Exit 1 with an `Error: ...` message, without writing `OUTPUT`, for a `--scale-factor` of 1 or less, a negative `--min-neighbors`, a `--min-size` of 0 or less, a `--cascade` file that doesn't exist, or a `--cascade` file that isn't a valid cascade. Exit 1 also if the image can't be loaded. A value that isn't a number is a usage error (exit 2).

**Example**

```bash
imazing faces photo.jpg faces.jpg
imazing faces crowd.jpg faces.jpg --scale-factor 1.05 --min-neighbors 6 --min-size 40
imazing faces photo.jpg faces.jpg --cascade my_cascade.xml
```

## `imazing ocr INPUT`

Print the text in an image. Needs the `ocr` extra and Tesseract.

**Parameters**

- `INPUT`: Image to read.
- `--lang`: Language code, default `eng`.

**Returns**

Prints the text.

**Raises**

Exit 1 if `pytesseract` is missing or the image can't be loaded.

**Example**

```bash
imazing ocr photo.jpg
```

## `imazing qr INPUT`

Decode QR codes and barcodes. Needs the `qr` extra and ZBar.

**Parameters**

- `INPUT`: Image to read.

**Returns**

Prints `[TYPE] data` lines, or a message if none are found.

**Raises**

Exit 1 if the decoder is unavailable or the image can't be loaded.

**Example**

```bash
imazing qr photo.jpg
```

## `imazing inspect INPUT OUTPUT`

Write a debugging report.

**Parameters**

- `INPUT`: Image to read.
- `OUTPUT`: Folder for the report files.

**Returns**

Writes the files and prints a summary.

**Raises**

Exit 1 if the image can't be loaded. Other invalid values print a Python error.

**Example**

```bash
imazing inspect photo.jpg report
```
