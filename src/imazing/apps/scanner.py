"""Document scanner: find a sheet of paper in a photo and flatten it."""

from __future__ import annotations

import cv2
import numpy as np

from .. import Imazing, ImazingError, Polygon
from ._common import as_bgr_image

_WORK_SIDE = 800  # outline detection runs on a copy no larger than this
_MODES = ("color", "gray", "bw")


def order_corners(points) -> np.ndarray:
    """Four ``(x, y)`` points as a (4, 2) array ordered top-left, top-right,
    bottom-right, bottom-left (clockwise on screen)."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        raise ValueError(f"Expected 4 corner points, got {len(points)}.")
    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    ordered = points[np.argsort(angles)]  # y grows downwards, so this is clockwise
    return np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)


def _smoothed(bgr):
    """Copies with printed text and background texture wiped out, edges kept."""
    closed = cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=3)
    return [cv2.GaussianBlur(closed, (5, 5), 0), cv2.medianBlur(bgr, 11)]


def _grabcut_mask(bgr):
    """Foreground/background split assuming the photo's border is background."""
    height, width = bgr.shape[:2]
    scale = min(1.0, 300 / max(height, width))
    small = cv2.resize(bgr, (max(16, round(width * scale)), max(16, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    mask = np.zeros(small.shape[:2], np.uint8)
    margin = max(2, min(small.shape[:2]) // 40)
    rect = (margin, margin, small.shape[1] - 2 * margin, small.shape[0] - 2 * margin)
    background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(0)  # GrabCut's colour model is randomly initialised
    cv2.grabCut(small, mask, rect, background, foreground, 4, cv2.GC_INIT_WITH_RECT)
    result = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST)


def _edge_map(image):
    """Canny edges of every channel: colour contrast can vanish in grey."""
    edges = np.zeros(image.shape[:2], np.uint8)
    for channel in cv2.split(image):
        edges |= cv2.Canny(channel, 30, 90)
    return edges


def _region_masks(smoothed, edge_maps):
    """Binary images whose outlines may include the sheet."""
    for image, edges in zip(smoothed, edge_maps):
        yield cv2.dilate(edges, np.ones((3, 3), np.uint8))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        for plane in (gray, saturation):  # paper is usually brighter and greyer than a desk
            binary = cv2.threshold(plane, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            for mask in (binary, 255 - binary):
                yield cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def _intersect(first, second):
    """Where two lines, each ``(point, direction)``, cross; ``None`` if parallel."""
    (p, d), (q, e) = first, second
    denominator = d[0] * e[1] - d[1] * e[0]
    if abs(denominator) < 1e-6:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / denominator
    return p + t * d


def _quads_from(hull):
    """Four-cornered readings of a convex outline."""
    perimeter = cv2.arcLength(hull, True)
    for epsilon in (0.02, 0.05):
        quad = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(quad) == 4:
            yield quad.reshape(4, 2).astype(np.float32)
    # Rounded or ragged corners: extend the four longest straight edges until they meet.
    polygon = cv2.approxPolyDP(hull, 0.01 * perimeter, True).reshape(-1, 2).astype(np.float64)
    if len(polygon) <= 4:
        return
    edges = [(polygon[i], polygon[(i + 1) % len(polygon)] - polygon[i]) for i in range(len(polygon))]
    longest = sorted(range(len(edges)), key=lambda i: -np.linalg.norm(edges[i][1]))[:4]
    sides = [edges[i] for i in sorted(longest)]
    corners = [_intersect(sides[i - 1], sides[i]) for i in range(4)]
    if all(c is not None for c in corners):
        yield np.array(corners, np.float32)


class _EdgeField:
    """Image gradients, used to check that edges run *along* a proposed outline.

    Text and texture have plenty of edges too, but not ones lined up with a side.
    """

    def __init__(self, image):
        dx = np.dstack([cv2.Sobel(c, cv2.CV_32F, 1, 0) for c in cv2.split(image)])
        dy = np.dstack([cv2.Sobel(c, cv2.CV_32F, 0, 1) for c in cv2.split(image)])
        strongest = (dx ** 2 + dy ** 2).argmax(axis=2)[:, :, None]
        self.dx = np.take_along_axis(dx, strongest, axis=2)[:, :, 0]
        self.dy = np.take_along_axis(dy, strongest, axis=2)[:, :, 0]
        self.height, self.width = self.dx.shape

    def profile(self, start, end, reach, samples=64):
        """Across-side gradient at offsets -reach..reach of points along a side.

        Returns ``(points, normal, values)`` with ``values[i, j]`` signed, and zero
        where the gradient isn't roughly perpendicular to the side.
        """
        direction = end - start
        normal = np.array([-direction[1], direction[0]]) / max(np.linalg.norm(direction), 1e-6)
        points = start + np.linspace(0.04, 0.96, samples)[:, None] * direction
        offsets = np.arange(-reach, reach + 1)
        grid = points[:, None, :] + offsets[None, :, None] * normal
        xs = np.clip(np.rint(grid[..., 0]).astype(int), 0, self.width - 1)
        ys = np.clip(np.rint(grid[..., 1]).astype(int), 0, self.height - 1)
        gx, gy = self.dx[ys, xs], self.dy[ys, xs]
        across = gx * normal[0] + gy * normal[1]
        return points, normal, np.where(np.abs(across) >= 0.9 * np.hypot(gx, gy), across, 0.0)

    def support(self, quad, strength=40.0):
        """Per side, the share of it lying on an edge of one consistent polarity."""
        shares = []
        for i in range(4):
            _, _, values = self.profile(quad[i], quad[(i + 1) % 4], reach=3)
            shares.append(max((values.max(axis=1) > strength).mean(), (values.min(axis=1) < -strength).mean()))
        return np.array(shares)

    def refine(self, quad, reach, strength=25.0):
        """Fit a line to the edge found beside each side and re-intersect them."""
        sides = []
        for i in range(4):
            start, end = quad[i], quad[(i + 1) % 4]
            points, normal, values = self.profile(start, end, reach, samples=96)
            sign = 1.0 if values.max(axis=1).sum() >= -values.min(axis=1).sum() else -1.0
            signed = values * sign
            offsets = signed.argmax(axis=1) - reach
            found = signed.max(axis=1) > strength
            if found.sum() < 12:
                sides.append((start, end - start))
                continue
            edge = (points + offsets[:, None] * normal)[found].astype(np.float32)
            vx, vy, x, y = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            sides.append((np.array([x, y], np.float64), np.array([vx, vy], np.float64)))
        corners = [_intersect(sides[i - 1], sides[i]) for i in range(4)]
        if any(c is None for c in corners):
            return quad
        refined = np.array(corners, np.float32)
        if np.abs(refined - quad).max() > 3 * reach or not cv2.isContourConvex(refined):
            return quad
        return refined


def _line_quads(edges, min_area: float, keep: int = 25):
    """Outlines assembled from long straight lines.

    Finds sheets whose border is too broken to trace as one contour, typically
    on a cluttered background.
    """
    height, width = edges.shape
    short = min(width, height)
    found = cv2.HoughLines(edges, 1, np.pi / 180, int(0.15 * short))
    if found is None:
        return []
    lines = []  # (unit normal, offset), strongest first, near-duplicates dropped
    for rho, theta in found[:, 0]:
        normal = np.array([np.cos(theta), np.sin(theta)])
        duplicate = any(
            abs(normal @ other) > 0.99 and abs(rho - offset * np.sign(normal @ other)) < 0.03 * short
            for other, offset in lines)
        if not duplicate:
            lines.append((normal, float(rho)))
            if len(lines) == 18:
                break

    centre = np.array([width / 2, height / 2])
    pairs = []  # roughly parallel lines far enough apart to be opposite sides
    for i, (n, d) in enumerate(lines):
        for j in range(i + 1, len(lines)):
            m, e = lines[j]
            dot = float(n @ m)
            if abs(dot) >= 0.82 and abs((d - n @ centre) - np.sign(dot) * (e - m @ centre)) > 0.25 * short:
                pairs.append((i, j))

    def cross(i, j):
        (n, d), (m, e) = lines[i], lines[j]
        det = n[0] * m[1] - n[1] * m[0]
        if abs(det) < 1e-6:
            return None
        return (d * m[1] - n[1] * e) / det, (n[0] * e - d * m[0]) / det

    quads = []
    for k, (a, b) in enumerate(pairs):
        for c, d in pairs[k + 1:]:
            if abs(lines[a][0] @ lines[c][0]) > 0.5:  # the pairs must be 60-120 degrees apart
                continue
            corners = [cross(a, c), cross(a, d), cross(b, d), cross(b, c)]
            if None not in corners:
                quads.append(corners)
    if not quads:
        return []

    # Vectorised pre-filter: how much of each side lies on any edge at all.
    quads = np.array(quads, np.float32)
    quads = quads[((quads >= -8) & (quads <= (width + 8, height + 8))).all(axis=(1, 2))]
    x, y = quads[..., 0], quads[..., 1]
    area = 0.5 * np.abs((x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum(axis=1)) / (width * height)
    usable = (area >= min_area) & (area <= 0.95)
    quads, area = quads[usable], area[usable]
    thick = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    steps = np.linspace(0.04, 0.96, 48)[None, None, :, None]
    points = quads[:, :, None, :] + steps * (np.roll(quads, -1, axis=1) - quads)[:, :, None, :]
    xs = np.clip(np.rint(points[..., 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[..., 1]).astype(int), 0, height - 1)
    share = (thick[ys, xs] > 0).mean(axis=2)
    order = np.argsort(-(share.mean(axis=1) ** 3 * np.sqrt(area)))
    return list(quads[order[:keep]])


def _side_contrast(image, quad, gap: int = 9, step: float = 18.0) -> np.ndarray:
    """Per side, the share of it that separates two different-looking surfaces.

    A paper edge does. A mortar line or a plank joint has the same material on
    both sides, which shows once you look a little further out.
    """
    height, width = image.shape[:2]
    direction = np.roll(quad, -1, axis=0) - quad
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    points = quad[:, None, :] + np.linspace(0.04, 0.96, 48)[None, :, None] * direction[:, None, :]

    def sample(offset):
        moved = points + offset * normal[:, None, :]
        xs = np.clip(np.rint(moved[..., 0]).astype(int), 0, width - 1)
        ys = np.clip(np.rint(moved[..., 1]).astype(int), 0, height - 1)
        return image[ys, xs].astype(np.float32)

    differs = [np.linalg.norm(sample(d) - sample(-d), axis=2) > step for d in (gap, 2.4 * gap)]
    return (differs[0] & differs[1]).mean(axis=1)


def find_document(source, min_area: float = 0.15) -> Polygon | None:
    """The outline of the largest well-defined four-sided sheet, or ``None``.

    ``min_area`` is the smallest share of the photo the sheet may cover. Corners
    come back ordered top-left, top-right, bottom-right, bottom-left.

    Works best with the whole sheet in frame on a surface that differs from it
    in brightness or colour. Shadows across the paper and strongly patterned
    surfaces (brickwork, for example) can make it return ``None``, or now and
    then a corner that is off, so check the result when it matters.
    """
    image = as_bgr_image(source)
    full_height, full_width = image.shape[:2]
    scale = min(1.0, _WORK_SIDE / max(full_height, full_width))
    if scale < 1:
        image.resize(width=max(1, round(full_width * scale)))
    bgr = image.to_numpy()
    height, width = bgr.shape[:2]
    if min(height, width) < 16:
        return None
    smoothed = _smoothed(bgr)
    edge_maps = [_edge_map(s) for s in smoothed]
    fields = [_EdgeField(s) for s in smoothed]

    def covered(quad):
        """Share of the photo inside a plausible outline, else 0."""
        if not cv2.isContourConvex(quad):
            return 0.0
        area = cv2.contourArea(quad) / (width * height)
        if not min_area <= area <= 0.95:  # near 1.0 is just the photo's own frame
            return 0.0
        if (quad < -8).any() or (quad > (width + 8, height + 8)).any():
            return 0.0
        return area

    candidates = []  # (score, quad, edge field, bonus)

    def consider(quad, bonus=1.0):
        area = covered(quad)
        if area:
            field = max(fields, key=lambda f: f.support(quad).mean())
            score = bonus * field.support(quad).mean() ** 3 * np.sqrt(area)
            candidates.append((score, quad, field, bonus))

    def consider_mask(mask, bonus=1.0):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        hulls = sorted((cv2.convexHull(c) for c in contours), key=cv2.contourArea, reverse=True)
        for hull in hulls[:6]:
            for quad in _quads_from(hull):
                consider(quad, bonus)

    # Three independent ways of proposing outlines, each covering the others' blind spots.
    for mask in _region_masks(smoothed, edge_maps):
        consider_mask(mask)
    consider_mask(_grabcut_mask(smoothed[0]), bonus=1.1)
    for quad in _line_quads(edge_maps[0] | edge_maps[1], min_area):
        consider(quad)

    # Snap the most promising ones onto their edges, then judge them properly.
    reach = max(6, round(0.02 * max(height, width)))
    best, best_score = None, 0.0
    for _, quad, field, bonus in sorted(candidates, key=lambda c: -c[0])[:16]:
        for step in (reach, reach // 2):
            quad = field.refine(quad.astype(np.float64), step)
        quad = quad.astype(np.float32)
        area = covered(quad)
        if not area:
            continue
        shares = field.support(quad)
        if shares.min() < 0.3 or shares.mean() < 0.6:
            continue
        if _side_contrast(smoothed[1], quad).min() < 0.5:
            continue
        score = bonus * shares.mean() ** 3 * np.sqrt(area)
        if score > best_score:
            best, best_score = quad, score
    if best is None:
        return None

    corners = order_corners(best * np.array([full_width / width, full_height / height], np.float32))
    return Polygon([(float(x), float(y)) for x, y in corners], label="document")


def scan_document(source, corners=None, mode: str = "color", size=None) -> Imazing:
    """Flatten the document in a photo into a straight, top-down image.

    Args:
        source: anything ``Imazing`` accepts.
        corners: four ``(x, y)`` points (any order) or a ``Polygon``, to skip
            automatic detection.
        mode: ``"color"``, ``"gray"``, or ``"bw"`` (adaptive black and white,
            usually best for OCR and printing).
        size: ``(width, height)`` of the result. By default it follows the edge
            lengths in the photo, which is approximate for steeply tilted shots.

    Raises:
        ImazingError: no outline was found (pass ``corners`` instead).

        scan_document("receipt.jpg", mode="bw").ocr_text()
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}, got {mode!r}.")
    image = as_bgr_image(source)
    if corners is None:
        outline = find_document(image)
        if outline is None:
            raise ImazingError("No document outline found; pass corners=[(x, y), ...] to set it by hand.")
        # step just inside the detected edge, so no rim of the desk ends up in the scan
        quad = order_corners(outline.points)
        inward = quad.mean(axis=0) - quad
        inset = max(2.0, 0.004 * float(np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1).max()))
        corners = quad + inset * inward / np.linalg.norm(inward, axis=1, keepdims=True)
    elif isinstance(corners, Polygon):
        corners = corners.points
    top_left, top_right, bottom_right, bottom_left = quad = order_corners(corners)

    if size is None:
        size = (
            max(2, round(float(max(np.linalg.norm(top_right - top_left),
                                   np.linalg.norm(bottom_right - bottom_left))))),
            max(2, round(float(max(np.linalg.norm(bottom_left - top_left),
                                   np.linalg.norm(bottom_right - top_right))))),
        )
    width, height = size
    image.warp_perspective(
        quad, [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)], (width, height))

    if mode != "color":
        image.convert_color("GRAY")
    if mode == "bw":
        block = max(15, (width // 25) | 1)  # neighbourhood scales with the page; must be odd
        image = Imazing(cv2.adaptiveThreshold(
            image.to_numpy(), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12))
    return image
