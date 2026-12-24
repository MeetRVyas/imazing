"""Whole computer-vision tasks in a line or two.

    from imazing.apps import scan_document, anonymize_video

Apps are built on the public ``imazing`` API; the core library never imports them.
"""

from .align import Alignment, align_images, find_object
from .anonymize import FileResult, anonymize, anonymize_folder, anonymize_video, find_sensitive
from .calibration import CameraCalibration, calibrate_camera, find_chessboard
from .diff import DiffResult, find_on_screen, visual_diff
from .markers import find_markers, generate_marker, marker_poses, overlay_on_marker
from .montage import compare, montage
from .motion import MotionDetector, MotionEvent, detect_motion
from .panorama import stitch
from .scanner import find_document, order_corners, scan_document
from .video import process_video

__all__ = [
    "Alignment", "align_images", "find_object",
    "FileResult", "anonymize", "anonymize_folder", "anonymize_video", "find_sensitive",
    "CameraCalibration", "calibrate_camera", "find_chessboard",
    "DiffResult", "find_on_screen", "visual_diff",
    "find_markers", "generate_marker", "marker_poses", "overlay_on_marker",
    "compare", "montage",
    "MotionDetector", "MotionEvent", "detect_motion",
    "stitch",
    "find_document", "order_corners", "scan_document",
    "process_video",
]
