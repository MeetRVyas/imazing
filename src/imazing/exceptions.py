"""Custom exception hierarchy for imazing."""


class ImazingError(Exception):
    """Base class for all imazing-specific errors."""


class ImageLoadError(ImazingError, ValueError):
    """Raised when an image source cannot be loaded or decoded.

    Subclasses ValueError for backward compatibility with the previous
    behavior of ``Imazing.load()``.
    """


class ImageSaveError(ImazingError, ValueError):
    """Raised when an image cannot be encoded or written (for example an
    unknown or missing file extension, or an unsupported pixel format).

    Subclasses ValueError so it is caught alongside other bad-argument errors.
    Plain I/O problems (missing directory, permissions) still surface as
    ``OSError``.
    """


class NoImageLoadedError(ImazingError, RuntimeError):
    """Raised when an operation is attempted before an image is loaded."""
