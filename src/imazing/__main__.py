"""Enables ``python -m imazing`` as an alias for the ``imazing`` command."""

from .cli import app

if __name__ == "__main__":
    app(prog_name="imazing")
