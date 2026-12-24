import logging

from .core import Imazing
from .video import VideoStream
from .exceptions import ImazingError, ImageLoadError, ImageSaveError, NoImageLoadedError
from .annotations import (AnnotationSet, BoundingBox, Polygon, Keypoints, Mask, Label,
                          non_max_suppression)
from .color import DominantColor
from .annotated import AnnotatedImage
from .pipeline import Transform, Compose, OneOf, Uniform, RandInt, Choice
from .dataset import Dataset, DatasetValidationReport
from .dataset_stats import DatasetStats

from ._version import __version__ as __version__

__all__ = [
    'Imazing',
    'VideoStream',
    'ImazingError',
    'ImageLoadError',
    'ImageSaveError',
    'NoImageLoadedError',
    'AnnotatedImage',
    'AnnotationSet',
    'BoundingBox',
    'Polygon',
    'Keypoints',
    'Mask',
    'Label',
    'non_max_suppression',
    'DominantColor',
    'Transform',
    'Compose',
    'OneOf',
    'Uniform',
    'RandInt',
    'Choice',
    'Dataset',
    'DatasetValidationReport',
    'DatasetStats',
]


logging.getLogger(__name__).addHandler(logging.NullHandler())
