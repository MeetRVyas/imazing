"""Import/export codecs for common dataset formats: COCO, YOLO, Pascal VOC, image/mask folder pairs, and classification (ImageFolder-style) folders.

- COCO segmentation: polygon format only, not RLE-encoded masks. Keypoints,
    masks and image-level labels aren't exported (a warning is logged).
- YOLO and Pascal VOC are bounding-box-only formats natively, so
    exporting a Dataset to either only carries `boxes` -- polygons/masks/
    keypoints have nowhere to go in those formats. YOLO *import* understands
    both detection lines (``cls cx cy w h``) and segmentation lines
    (``cls x1 y1 x2 y2 ...``).
- Image/mask folders support one mask per image (semantic segmentation), not one mask per instance.
- Pascal VOC coordinates are used as-is (the 1-based-inclusive convention of the
    original devkit is not applied), consistently on import and export.
- Text files are always read/written as UTF-8, whatever the platform default is.
- With ``copy_images=False`` the exported annotations refer to the *original*
    file names (so they line up with the images where they already are) when every
    source is an existing file with a unique name; otherwise index-based names
    are used and a warning is logged.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Sequence
from xml.dom import minidom

import numpy as np
from PIL import Image

from .core import Imazing
from .annotations import AnnotationSet, BoundingBox, Polygon, Mask
from ._validation import as_gray
from .dataset import DEFAULT_IMAGE_EXTENSIONS, _normalize_extensions

try:  # optional hardening against hostile XML (entity expansion bombs)
    from defusedxml import ElementTree as _safe_ET
except ImportError:  # pragma: no cover - depends on the environment
    _safe_ET = ET

logger = logging.getLogger(__name__)

_IMAGE_EXTS = _normalize_extensions(DEFAULT_IMAGE_EXTENSIONS)
_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# --- Shared helpers --------------------------------------------------------------

def _read_text(path) -> str:
    # utf-8-sig: transparently skips a BOM that some Windows tools add.
    return Path(path).read_text(encoding="utf-8-sig")


def _require_dir(path, what: str) -> Path:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{what} not found: {str(path)!r}.")
    return path


def _image_files(directory: Path) -> list[Path]:
    """Image files directly inside ``directory`` (other files -- notes, .DS_Store,
    label files, ... -- are ignored instead of being treated as images)."""
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)


def _export_names(dataset, copy_images: bool, default_ext: str) -> list[str]:
    """File names (with extension) used for each item in an export."""
    index_names = [f"{i:06d}{default_ext}" for i in range(len(dataset))]
    if copy_images:
        return index_names
    sources = dataset.sources()
    if not all(isinstance(s, (str, os.PathLike)) and os.path.isfile(s) for s in sources):
        logger.warning(
            "copy_images=False but some items are not existing files; using index-based "
            "names (%s...) that won't match your original images.", index_names[:1]
        )
        return index_names
    names = [Path(s).name for s in sources]
    if len(set(names)) != len(names):
        logger.warning(
            "copy_images=False but several source files share a file name; using "
            "index-based names that won't match your original images."
        )
        return index_names
    return names


def _refuse_to_overwrite_sources(dataset, targets) -> None:
    """Images are read lazily while files are written, so exporting into a
    folder that holds the dataset's own images could destroy originals that
    haven't been read yet. Refuse before writing anything."""
    source_dirs = {
        os.path.dirname(os.path.realpath(s)) for s in dataset.sources()
        if isinstance(s, (str, os.PathLike)) and os.path.isfile(s)
    }
    for target in targets:
        if os.path.exists(target) and os.path.dirname(os.path.realpath(target)) in source_dirs:
            raise ValueError(
                f"Export would overwrite {str(target)!r} in a folder holding this dataset's "
                "source images. Export into a different (new) folder."
            )


def _safe_dir_name(name) -> str:
    """A label as a single, safe directory name (no separators / traversal / reserved chars)."""
    cleaned = _UNSAFE_NAME_CHARS.sub("_", str(name)).strip().rstrip(". ")
    return cleaned if cleaned not in ("", ".", "..") else "unlabeled"


def _flat(points) -> list[float]:
    return [float(coord) for point in points for coord in point]


# --- COCO --------------------------------------------------------------------

def load_coco(images_dir: str | Path, annotation_file: str | Path):
    from .dataset import Dataset

    images_dir = Path(images_dir)
    coco = json.loads(_read_text(annotation_file))

    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    images_by_id = {img["id"]: img for img in coco.get("images", [])}
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    items = []
    for image_id, image_info in images_by_id.items():
        path = images_dir / image_info["file_name"]
        aset = AnnotationSet()
        for ann in annotations_by_image.get(image_id, []):
            label = categories.get(ann.get("category_id"))
            bbox = ann.get("bbox")
            if bbox:
                x, y, w, h = bbox
                aset.add(BoundingBox(float(x), float(y), float(w), float(h), label=label))
            seg = ann.get("segmentation")
            if seg and isinstance(seg, list) and seg and isinstance(seg[0], list):
                # Polygon segmentation only; COCO's RLE-encoded "iscrowd"
                # masks aren't decoded here (see module docstring).
                for polygon_coords in seg:
                    points = [(float(px), float(py)) for px, py in zip(polygon_coords[0::2], polygon_coords[1::2])]
                    aset.add(Polygon(points=points, label=label))
        items.append((str(path), aset))

    dataset = Dataset(items)
    if categories:
        dataset._class_names = [categories[i] for i in sorted(categories)]
    return dataset


def _pair_boxes_with_polygons(boxes, polygons) -> dict[int, int]:
    """Match each polygon to an unused box of the same label whose rectangle IS
    the polygon's bounding box. That is exactly what load_coco() produces for
    one COCO annotation (bbox + segmentation), so pairing them lets save_coco()
    write it back as ONE annotation instead of two (which made every
    load -> save cycle multiply the annotations)."""
    pairs: dict[int, int] = {}
    taken: set[int] = set()
    for pi, poly in enumerate(polygons):
        if len(poly.points) < 3:
            continue
        pb = poly.bounding_box()
        for bi, box in enumerate(boxes):
            if bi in taken or box.label != poly.label:
                continue
            if all(math.isclose(a, b, abs_tol=1e-6) for a, b in
                   ((box.x, pb.x), (box.y, pb.y), (box.width, pb.width), (box.height, pb.height))):
                pairs[bi] = pi
                taken.add(bi)
                break
    return pairs


def save_coco(dataset, output_dir: str | Path, annotation_file: str = "annotations.json", copy_images: bool = True,
              class_names: Sequence[str] | None = None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    names = _export_names(dataset, copy_images, ".jpg")
    if copy_images:
        _refuse_to_overwrite_sources(dataset, [output_dir / n for n in names])
    ordered = list(class_names) if class_names is not None else dataset.class_names
    categories_seen: dict[str, int] = {name: i + 1 for i, name in enumerate(ordered)}
    images_json = []
    annotations_json = []
    ann_id = 1
    unsupported: Counter = Counter()

    for i, item in enumerate(dataset):
        img = item.image
        h, w = img.image.shape[:2]
        file_name = names[i]
        image_id = i + 1
        images_json.append({"id": image_id, "file_name": file_name, "width": int(w), "height": int(h)})

        if copy_images:
            img.save(str(output_dir / file_name))

        def category(label):
            label = label if label is not None else "unlabeled"
            return categories_seen.setdefault(label, len(categories_seen) + 1)

        boxes, polygons = item.annotations.boxes, item.annotations.polygons
        pairs = _pair_boxes_with_polygons(boxes, polygons)
        used_polygons = set(pairs.values())

        for bi, box in enumerate(boxes):
            ann = {
                "id": ann_id,
                "image_id": image_id,
                "category_id": category(box.label),
                "bbox": [float(box.x), float(box.y), float(box.width), float(box.height)],
                "area": float(box.area),
                "iscrowd": 0,
            }
            if bi in pairs:
                poly = polygons[pairs[bi]]
                ann["segmentation"] = [_flat(poly.points)]
                ann["area"] = float(poly.area)
            annotations_json.append(ann)
            ann_id += 1

        for pi, poly in enumerate(polygons):
            if pi in used_polygons or len(poly.points) < 3:
                continue
            box = poly.bounding_box()
            annotations_json.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": category(poly.label),
                "segmentation": [_flat(poly.points)],
                "bbox": [float(box.x), float(box.y), float(box.width), float(box.height)],
                "area": float(poly.area),   # the polygon's own area, not its bounding box's
                "iscrowd": 0,
            })
            ann_id += 1

        unsupported["mask(s)"] += len(item.annotations.masks)
        unsupported["keypoint set(s)"] += len(item.annotations.keypoints)
        unsupported["image-level label(s)"] += len(item.annotations.labels)

    dropped = {k: v for k, v in unsupported.items() if v}
    if dropped:
        logger.warning("COCO export does not carry %s; they were omitted.",
                       ", ".join(f"{v} {k}" for k, v in dropped.items()))

    categories_json = [{"id": cid, "name": name} for name, cid in categories_seen.items()]
    coco = {"images": images_json, "annotations": annotations_json, "categories": categories_json}

    output_path = output_dir / annotation_file
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)
    return output_path


# --- YOLO ----------------------------------------------------------------------

def _parse_yolo_line(line: str, class_names: Sequence[str], img_w: int, img_h: int):
    """Parse one label line into annotations.

    * ``cls cx cy w h``            -> a box (all normalised to 0-1)
    * ``cls cx cy w h conf``       -> a box with a score (prediction files)
    * ``cls x1 y1 x2 y2 x3 y3 ...`` -> a polygon (YOLO segmentation format),
                                      plus its bounding box
    """
    parts = line.split()
    if len(parts) < 5:
        raise ValueError(f"expected at least 5 values (class cx cy w h), got {len(parts)}")
    cls_idx = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    label = class_names[cls_idx] if 0 <= cls_idx < len(class_names) else str(cls_idx)

    if len(coords) in (4, 5):
        cx, cy, nw, nh = coords[:4]
        score = coords[4] if len(coords) == 5 else None
        box_w, box_h = nw * img_w, nh * img_h
        box_x, box_y = cx * img_w - box_w / 2, cy * img_h - box_h / 2
        return [BoundingBox(box_x, box_y, box_w, box_h, label=label, score=score)]

    if len(coords) >= 6 and len(coords) % 2 == 0:
        points = [(coords[i] * img_w, coords[i + 1] * img_h) for i in range(0, len(coords), 2)]
        polygon = Polygon(points=points, label=label)
        return [polygon.bounding_box(), polygon]

    raise ValueError(f"unexpected number of values ({len(parts)}) for a box or polygon")


def load_yolo(images_dir: str | Path, labels_dir: str | Path, classes_file: str | Path):
    from .dataset import Dataset

    images_dir = _require_dir(images_dir, "Images directory")
    labels_dir = Path(labels_dir)

    class_names = [line.strip() for line in _read_text(classes_file).splitlines() if line.strip()]

    items = []
    for image_path in _image_files(images_dir):
        label_path = labels_dir / (image_path.stem + ".txt")
        aset = AnnotationSet()
        if label_path.exists():
            # YOLO stores normalized [0,1] coordinates; de-normalizing to
            # this library's pixel-space convention requires the image's
            # actual dimensions, so (unlike from_directory/from_paths)
            # each image is decoded once here, at import time.
            img_h, img_w = Imazing(str(image_path)).image.shape[:2]
            for lineno, line in enumerate(_read_text(label_path).splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    for annotation in _parse_yolo_line(line, class_names, img_w, img_h):
                        aset.add(annotation)
                except ValueError as exc:
                    raise ValueError(f"{label_path}:{lineno}: {exc}") from exc
        items.append((str(image_path), aset))

    return Dataset(items)


def save_yolo(dataset, output_dir: str | Path, class_names: Sequence[str], copy_images: bool = True):
    output_dir = Path(output_dir)
    images_out = output_dir / "images"
    labels_out = output_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    name_to_index = {name: i for i, name in enumerate(class_names)}
    names = _export_names(dataset, copy_images, ".jpg")
    if copy_images:
        _refuse_to_overwrite_sources(dataset, [images_out / n for n in names])
    unknown_labels: Counter = Counter()

    for i, item in enumerate(dataset):
        img = item.image
        h, w = img.image.shape[:2]
        file_name = names[i]
        if copy_images:
            img.save(str(images_out / file_name))

        lines = []
        for box in item.annotations.boxes:
            if box.label not in name_to_index:
                unknown_labels[box.label] += 1
                continue  # label not in the given class list -- skip it
            clipped = box.clip(w, h)  # YOLO coordinates must stay within 0-1
            if clipped is None:
                continue
            cls_idx = name_to_index[box.label]
            cx = (clipped.x + clipped.width / 2) / w
            cy = (clipped.y + clipped.height / 2) / h
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {clipped.width / w:.6f} {clipped.height / h:.6f}")

        text = "\n".join(lines) + ("\n" if lines else "")
        (labels_out / f"{Path(file_name).stem}.txt").write_text(text, encoding="utf-8")

    if unknown_labels:
        logger.warning(
            "YOLO export skipped %d box(es) whose label is not in class_names: %s",
            sum(unknown_labels.values()), ", ".join(repr(k) for k in unknown_labels),
        )

    (output_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    return output_dir


# --- Pascal VOC ------------------------------------------------------------------

def _xml_float(node, tag: str, xml_path: Path) -> float:
    text = node.findtext(tag)
    if text is None or not text.strip():
        raise ValueError(f"{xml_path}: <bndbox> is missing <{tag}>")
    return float(text)


def load_voc(images_dir: str | Path, annotations_dir: str | Path):
    from .dataset import Dataset

    images_dir = Path(images_dir)
    annotations_dir = _require_dir(annotations_dir, "Annotations directory")

    items = []
    for xml_path in sorted(annotations_dir.glob("*.xml")):
        root = _safe_ET.parse(xml_path).getroot()
        filename = root.findtext("filename") or (xml_path.stem + ".jpg")
        image_path = images_dir / filename

        aset = AnnotationSet()
        for obj in root.findall("object"):
            name = obj.findtext("name")
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = _xml_float(bndbox, "xmin", xml_path)
            ymin = _xml_float(bndbox, "ymin", xml_path)
            xmax = _xml_float(bndbox, "xmax", xml_path)
            ymax = _xml_float(bndbox, "ymax", xml_path)
            aset.add(BoundingBox(xmin, ymin, xmax - xmin, ymax - ymin, label=name))

        items.append((str(image_path), aset))

    return Dataset(items)


def save_voc(dataset, output_dir: str | Path, copy_images: bool = True):
    output_dir = Path(output_dir)
    images_out = output_dir / "JPEGImages"
    annotations_out = output_dir / "Annotations"
    images_out.mkdir(parents=True, exist_ok=True)
    annotations_out.mkdir(parents=True, exist_ok=True)

    names = _export_names(dataset, copy_images, ".jpg")
    if copy_images:
        _refuse_to_overwrite_sources(dataset, [images_out / n for n in names])

    for i, item in enumerate(dataset):
        img = item.image
        h, w = img.image.shape[:2]
        # JPEG holds 1 or 3 channels; a BGRA image is saved as 3-channel BGR.
        depth = 1 if img.channels == 1 else 3
        file_name = names[i]
        if copy_images:
            img.save(str(images_out / file_name))

        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = file_name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(w)
        ET.SubElement(size, "height").text = str(h)
        ET.SubElement(size, "depth").text = str(depth)

        for box in item.annotations.boxes:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = box.label or "unlabeled"
            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(int(round(box.x)))
            ET.SubElement(bndbox, "ymin").text = str(int(round(box.y)))
            ET.SubElement(bndbox, "xmax").text = str(int(round(box.x2)))
            ET.SubElement(bndbox, "ymax").text = str(int(round(box.y2)))

        xml_bytes = minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(
            indent="  ", encoding="utf-8")
        (annotations_out / f"{Path(file_name).stem}.xml").write_bytes(xml_bytes)

    return output_dir


# --- Image / mask folders ---------------------------------------------------------

def load_image_mask_folders(images_dir: str | Path, masks_dir: str | Path):
    from .dataset import Dataset

    images_dir = _require_dir(images_dir, "Images directory")
    masks_dir = _require_dir(masks_dir, "Masks directory")

    # Index the masks by stem once, instead of glob()-ing per image: glob
    # treats characters like [ ] * ? in a file name as wildcards, so images
    # called e.g. "photo[1].png" never found their mask.
    masks_by_stem: dict[str, list[Path]] = {}
    for p in sorted(masks_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
            masks_by_stem.setdefault(p.stem, []).append(p)

    items = []
    for image_path in _image_files(images_dir):
        mask_candidates = masks_by_stem.get(image_path.stem, [])
        aset = AnnotationSet()
        if mask_candidates:
            aset.add(Mask(data=_read_mask(mask_candidates[0])))
        items.append((str(image_path), aset))

    return Dataset(items)


def _read_mask(path: Path) -> np.ndarray:
    """Read a mask keeping its class ids."""
    with Image.open(path) as handle:
        if handle.mode == "P":  # OpenCV would expand palette indices into colours
            return np.array(handle)
    mask = Imazing(str(path))
    if mask.image.ndim == 3:
        return as_gray(mask.image, mask.color_space)
    return mask.image


def _mask_as_png_array(data: np.ndarray) -> np.ndarray:
    """A mask as an 8- or 16-bit array a PNG can hold *without changing any value*.
    (A blind ``astype(uint8)`` wrapped instance ids above 255 modulo 256.)"""
    if data.dtype == np.bool_:
        return data.astype(np.uint8)
    if np.issubdtype(data.dtype, np.floating):
        data = np.rint(data)
    low, high = (data.min(), data.max()) if data.size else (0, 0)
    if low < 0 or high > 65535:
        raise ValueError(
            f"Mask values range from {low} to {high}; PNG masks can only hold 0..65535."
        )
    return data.astype(np.uint8 if high <= 255 else np.uint16)


def save_image_mask_folders(dataset, output_dir: str | Path):
    output_dir = Path(output_dir)
    images_out = output_dir / "images"
    masks_out = output_dir / "masks"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    _refuse_to_overwrite_sources(
        dataset, [folder / f"{i:06d}.png" for i in range(len(dataset)) for folder in (images_out, masks_out)]
    )
    for i, item in enumerate(dataset):
        file_name = f"{i:06d}.png"
        item.image.save(str(images_out / file_name))
        if item.annotations.masks:
            # Only the first mask is exported -- this format is for
            # semantic segmentation (one mask per image), not one mask
            # per instance.
            mask = item.annotations.masks[0]
            Imazing(_mask_as_png_array(mask.data)).save(str(masks_out / file_name))

    return output_dir


# --- Classification (ImageFolder-style) folders -----------------------------------

def save_class_folders(dataset, output_dir: str | Path):
    """Write ``output_dir/<label>/<n>.jpg``. Label names are sanitised into safe
    folder names, and existing files are never overwritten (numbering continues)."""
    output_dir = Path(output_dir)
    counters: dict[str, int] = {}

    for item in dataset:
        label_name = item.annotations.labels[0].name if item.annotations.labels else "unlabeled"
        class_name = _safe_dir_name(label_name)
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        idx = counters.get(class_name, 0)
        while (class_dir / f"{idx:06d}.jpg").exists():
            idx += 1
        counters[class_name] = idx + 1
        item.image.save(str(class_dir / f"{idx:06d}.jpg"))

    return output_dir
