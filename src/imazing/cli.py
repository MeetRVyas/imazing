"""Command-line interface for imazing.

A thin wrapper around the Imazing library for quick, no-code operations
from the terminal -- resize a batch of images, check a photo's stats,
pull text off a screenshot, and so on.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Optional

import cv2
import typer

from . import Imazing, __version__
from .exceptions import ImazingError

app = typer.Typer(
    name="imazing",
    help="A unified computer-vision toolkit -- quick image operations from the terminal.",
    add_completion=False,
    no_args_is_help=True,
)

logger = logging.getLogger("imazing")

_INPUT_ARG = typer.Argument(..., exists=True, readable=True, help="Input image path.")
_OUTPUT_ARG = typer.Argument(..., help="Where to save the result.")


def _version_callback(value: bool):
    if value:
        typer.echo(f"imazing {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
    version: Optional[bool] = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True,
        help="Show the installed version and exit.",
    ),
):
    """imazing: a unified computer-vision toolkit."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )


def _fail(message: str) -> "typer.Exit":
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


def _friendly_errors(command):
    """Turn expected failures (bad arguments, unreadable/unwritable files,
    missing optional dependencies, OpenCV rejections) into a one-line
    ``Error: ...`` and exit code 1 instead of a Python traceback. Genuine bugs
    (other exception types) still surface normally; use ``-v`` for debug logs."""

    @functools.wraps(command)
    def wrapper(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except (ImazingError, ValueError, OSError, ImportError, cv2.error) as exc:
            logger.debug("command failed", exc_info=True)
            message = str(exc).strip().splitlines()
            raise _fail(message[-1] if isinstance(exc, cv2.error) and message else str(exc)) from exc

    return wrapper


def _load_or_exit(input_path: Path) -> Imazing:
    try:
        return Imazing(str(input_path))
    except ImazingError as e:
        raise _fail(str(e)) from e


def _save(im: Imazing, output: Path):
    im.save(str(output))
    typer.echo(f"Saved {output}")


@app.command()
@_friendly_errors
def info(input: Path = _INPUT_ARG):
    """Show dimensions, channels, and basic pixel statistics."""
    im = _load_or_exit(input)
    for key, value in im.get_stats().items():
        typer.echo(f"{key}: {value}")


@app.command()
@_friendly_errors
def resize(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    width: Optional[int] = typer.Option(None, help="Target width in pixels."),
    height: Optional[int] = typer.Option(None, help="Target height in pixels."),
):
    """Resize an image. Give one dimension to preserve aspect ratio, or both to set exactly."""
    if width is None and height is None:
        typer.secho("Provide --width and/or --height.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    im = _load_or_exit(input)
    im.resize(width=width, height=height)
    _save(im, output)


@app.command()
@_friendly_errors
def convert(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    mode: str = typer.Option(..., help="Target color mode: gray, hsv, rgb, lab, bgr, bgra, yuv."),
):
    """Convert an image's color space."""
    im = _load_or_exit(input)
    im.convert_color(mode)
    _save(im, output)


# ignore_unknown_options lets a negative angle such as `-45` be read as the
# ANGLE argument instead of being rejected as an unknown "-4 -5" option.
@app.command(context_settings={"ignore_unknown_options": True})
@_friendly_errors
def rotate(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    angle: float = typer.Argument(..., help="Rotation angle in degrees (counter-clockwise; may be negative)."),
    scale: float = typer.Option(1.0, help="Scale factor applied during rotation."),
    expand: bool = typer.Option(False, "--expand", help="Enlarge the canvas so no corners are cut off."),
):
    """Rotate an image around its center."""
    im = _load_or_exit(input)
    im.rotate(angle, scale=scale, expand=expand)
    _save(im, output)


@app.command()
@_friendly_errors
def blur(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    method: str = typer.Option("gaussian", help="gaussian, median, box, or bilateral."),
    ksize: int = typer.Option(5, help="Kernel size (rounded up to odd if needed)."),
):
    """Blur an image."""
    im = _load_or_exit(input)
    im.blur(method=method, ksize=ksize)
    _save(im, output)


@app.command()
@_friendly_errors
def edges(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    method: str = typer.Option("canny", help="canny or sobel."),
    t1: int = typer.Option(100, help="First threshold (canny only)."),
    t2: int = typer.Option(200, help="Second threshold (canny only)."),
):
    """Detect edges in an image."""
    im = _load_or_exit(input)
    im.detect_edges(method=method, t1=t1, t2=t2)
    _save(im, output)


@app.command()
@_friendly_errors
def faces(
    input: Path = _INPUT_ARG,
    output: Path = _OUTPUT_ARG,
    cascade: Optional[Path] = typer.Option(None, help="Path to a custom Haar cascade XML file."),
    scale_factor: Optional[float] = typer.Option(
        None, help="Image-pyramid step, must be > 1 (default 1.1). Smaller is more thorough but slower."
    ),
    min_neighbors: Optional[int] = typer.Option(
        None, help="Overlapping detections needed to accept a face (default 4). Raise it to cut false positives."
    ),
    min_size: Optional[int] = typer.Option(None, help="Ignore faces smaller than this many pixels."),
):
    """Detect faces and save a copy with bounding boxes drawn around them."""
    im = _load_or_exit(input)
    # Only forward options the user actually set, so library defaults stay the single source of truth.
    tuning = {
        name: value
        for name, value in (("scale_factor", scale_factor), ("min_neighbors", min_neighbors), ("min_size", min_size))
        if value is not None
    }
    try:
        detections = im.detect_faces(cascade_path=str(cascade) if cascade else None, **tuning)
    except (FileNotFoundError, ImazingError, ValueError) as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    for (x, y, w, h) in detections:
        im.draw_rect(int(x), int(y), int(w), int(h))
    typer.echo(f"Found {len(detections)} face(s).")
    _save(im, output)


@app.command()
@_friendly_errors
def ocr(
    input: Path = _INPUT_ARG,
    lang: str = typer.Option("eng", help="Tesseract language code."),
):
    """Extract text from an image. Requires the 'ocr' extra (see README)."""
    im = _load_or_exit(input)
    typer.echo(im.ocr_text(lang=lang))


@app.command()
@_friendly_errors
def qr(input: Path = _INPUT_ARG):
    """Decode QR codes / barcodes in an image. Requires the 'qr' extra (see README)."""
    im = _load_or_exit(input)
    results = im.decode_qr_barcode()
    if not results:
        typer.echo("No QR codes or barcodes found.")
        return
    for r in results:
        typer.echo(f"[{r['type']}] {r['data']}")


@app.command()
@_friendly_errors
def inspect(
    input: Path = _INPUT_ARG,
    output: Path = typer.Argument(..., help="Folder to write the diagnostics report and images into."),
):
    """Generate report of an image."""
    im = _load_or_exit(input)
    im.inspect(out_dir=output)


if __name__ == "__main__":
    app()
