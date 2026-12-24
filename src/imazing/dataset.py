"""A lazy, indexable collection of (image, annotations) pairs.

Dataset stores lightweight references -- a file path, or an already-loaded
image source, plus an AnnotationSet -- rather than decoded pixel data.
Nothing is actually loaded into memory until an item is indexed, so
constructing a Dataset over a large directory of images is cheap; the cost
shows up per-item, at __getitem__ time.
"""

from __future__ import annotations

import os
import random as _random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np

from .annotated import AnnotatedImage
from .annotations import AnnotationSet, Label
from .exceptions import ImazingError

DEFAULT_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')

ItemSource = str | os.PathLike | np.ndarray | bytes


def _normalize_extensions(extensions: Iterable[str]) -> set[str]:
    """Lower-case suffixes with a guaranteed leading dot, so ``"jpg"`` and
    ``".JPG"`` both work (a bare ``"jpg"`` used to silently match nothing)."""
    if isinstance(extensions, str):
        extensions = (extensions,)
    return {("." + e.lstrip(".")).lower() for e in extensions}


@dataclass
class DatasetValidationReport:
    """The result of Dataset.validate(): which items failed to load and why."""

    total: int
    errors: list[tuple[int, ItemSource, str]] = field(default_factory=list)

    @property
    def num_errors(self) -> int:
        return len(self.errors)

    @property
    def is_clean(self) -> bool:
        return self.num_errors == 0


class Dataset:
    """A lazily-loaded sequence of AnnotatedImage items."""

    def __init__(self, items: list[tuple[ItemSource, AnnotationSet]] | None = None):
        self._items: list[tuple[ItemSource, AnnotationSet]] = list(items) if items else []
        self._class_names: list[str] | None = None

    # --- Construction --------------------------------------------------------

    @classmethod
    def from_paths(
        cls,
        sources: Iterable[ItemSource],
        annotations: Iterable[AnnotationSet] | None = None,
    ) -> "Dataset":
        """Builds a Dataset from a plain list of image sources (paths,
        arrays, or bytes), optionally paired with an AnnotationSet each."""
        sources = list(sources)
        if annotations is None:
            annotation_list = [AnnotationSet() for _ in sources]
        else:
            annotation_list = list(annotations)
            if len(annotation_list) != len(sources):
                raise ValueError(
                    f"Got {len(sources)} sources but {len(annotation_list)} annotation sets; "
                    "they must be the same length."
                )
        return cls(list(zip(sources, annotation_list)))

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        pattern: str | None = None,
        recursive: bool = False,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
    ) -> "Dataset":
        """Builds a Dataset (no annotations) from every image file in
        `directory`. Matches `pattern` (a glob) if given, otherwise every
        file whose suffix is in `extensions`."""
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {str(directory)!r}.")
        glob_fn = directory.rglob if recursive else directory.glob
        if pattern is not None:
            paths = sorted(p for p in glob_fn(pattern) if p.is_file())
        else:
            exts = _normalize_extensions(extensions)
            paths = sorted(p for p in glob_fn("*") if p.is_file() and p.suffix.lower() in exts)
        return cls.from_paths([str(p) for p in paths])

    @classmethod
    def from_class_folders(
        cls,
        root: str | Path,
        extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS,
    ) -> "Dataset":
        """Builds a classification Dataset from an ImageFolder-style
        layout: `root/<class_name>/<image files>`. Each item gets a single
        `Label(name=<class_name>)` annotation."""
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset root directory not found: {str(root)!r}.")
        exts = _normalize_extensions(extensions)
        items = []
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for image_path in sorted(class_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in exts:
                    items.append((str(image_path), AnnotationSet(labels=[Label(name=class_dir.name)])))
        return cls(items)

    # --- Sequence protocol -----------------------------------------------------

    @property
    def class_names(self) -> list[str]:
        """Box/polygon labels in category-id order. Inherited by subset(), split()
        and filter(), so every split exports the same COCO category ids."""
        if self._class_names is None:
            names = {}
            for _, aset in self._items:
                for a in [*aset.boxes, *aset.polygons]:
                    names.setdefault(a.label if a.label is not None else "unlabeled", None)
            self._class_names = list(names)
        return list(self._class_names)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return self.subset(range(*index.indices(len(self))))
        source, annotations = self._items[index]
        return AnnotatedImage(source, annotations.copy())

    def __iter__(self) -> Iterator[AnnotatedImage]:
        for i in range(len(self)):
            yield self[i]

    def __repr__(self):
        return f"Dataset({len(self)} items)"

    def sources(self) -> list[ItemSource]:
        """The raw (unloaded) sources backing this dataset, in order."""
        return [source for source, _ in self._items]

    # --- Batching / splitting / subsetting --------------------------------------

    def batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        seed: int | None = None,
        drop_last: bool = False,
    ):
        """Returns an iterator of lists of AnnotatedImage of length `batch_size`
        (the last batch may be shorter, unless drop_last=True). Arguments are
        validated immediately, not on the first iteration."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        return self._iter_batches(batch_size, shuffle, seed, drop_last)

    def _iter_batches(self, batch_size, shuffle, seed, drop_last):
        order = list(range(len(self)))
        if shuffle:
            _random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start:start + batch_size]
            if drop_last and len(chunk) < batch_size:
                break
            yield [self[i] for i in chunk]

    def subset(self, indices: Iterable[int]) -> "Dataset":
        """A new Dataset containing only the given indices, in that order."""
        result = Dataset([self._items[i] for i in indices])
        result._class_names = self.class_names  # keep category ids stable across splits
        return result

    def split(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        seed: int | None = None,
    ) -> tuple["Dataset", "Dataset", "Dataset"]:
        """Splits into (train, val, test) Datasets by shuffled fraction.
        train + val + test must sum to 1.0 (within floating-point
        tolerance)."""
        for name, fraction in (("train", train), ("val", val), ("test", test)):
            if not 0.0 <= fraction <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {fraction}.")
        total = train + val + test
        if not np.isclose(total, 1.0):
            raise ValueError(f"train + val + test must sum to 1.0, got {total}.")
        order = list(range(len(self)))
        _random.Random(seed).shuffle(order)
        # largest-remainder allocation: sizes follow the fractions, and a zero
        # fraction never receives an item
        exact = [f * len(order) for f in (train, val, test)]
        counts = [int(e + 1e-9) for e in exact]
        by_remainder = sorted(range(3), key=lambda n: (counts[n] - exact[n], n))
        for n in by_remainder[:len(order) - sum(counts)]:
            counts[n] += 1
        n_train, n_val = counts[0], counts[1]
        train_idx = order[:n_train]
        val_idx = order[n_train:n_train + n_val]
        test_idx = order[n_train + n_val:]
        return self.subset(train_idx), self.subset(val_idx), self.subset(test_idx)

    def filter(self, predicate: Callable[[AnnotatedImage], bool]) -> "Dataset":
        """A new Dataset containing only items for which `predicate`
        returns True. `predicate` receives a loaded AnnotatedImage, so it
        can inspect pixel data as well as annotations (at the cost of
        decoding every item to check)."""
        keep = [i for i in range(len(self)) if predicate(self[i])]
        return self.subset(keep)

    # --- Cleaning ----------------------------------------------------------------

    def validate(self) -> DatasetValidationReport:
        """Attempts to load every item and reports which ones fail, and why."""
        errors = []
        for i, (source, _) in enumerate(self._items):
            try:
                item = self[i]
                if item.image.image is None:
                    raise ImazingError("loaded image is empty")
            except Exception as exc:
                errors.append((i, source, str(exc)))
        return DatasetValidationReport(total=len(self), errors=errors)

    def drop_invalid(self) -> "Dataset":
        """A new Dataset excluding any item that fails to load."""
        report = self.validate()
        bad = {i for i, _, _ in report.errors}
        keep = [i for i in range(len(self)) if i not in bad]
        return self.subset(keep)

    def drop_blurry(self, threshold: float = 100.0) -> "Dataset":
        """A new Dataset without images whose ``Imazing.sharpness()`` is below
        ``threshold``. Run ``drop_invalid()`` first if some files may be unreadable."""
        return self.filter(lambda item: not item.image.is_blurry(threshold))

    def drop_badly_exposed(self, dark: float = 50.0, bright: float = 205.0) -> "Dataset":
        """A new Dataset without images whose mean grey level is below ``dark``
        or above ``bright``."""
        if dark > bright:
            raise ValueError(f"dark ({dark}) must not exceed bright ({bright}).")
        return self.filter(lambda item: dark <= item.image.brightness() <= bright)

    def deduplicate(self, threshold: int = 0) -> "Dataset":
        """A new Dataset with duplicate images removed, using the
        perceptual hash from Imazing.compute_hash(). `threshold=0` (the
        default) only removes exact hash matches (O(n), via a set).
        `threshold > 0` also removes any hash within that Hamming distance
        of a hash already kept -- O(n^2), fine for small/medium datasets,
        not built to scale to huge ones. Run `drop_invalid()` first if some
        files may be unreadable."""
        if threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {threshold}.")
        kept_hashes: list[int] = []
        kept_set: set[int] = set()
        keep_indices: list[int] = []
        for i in range(len(self)):
            h = self[i].image.compute_hash()
            if threshold == 0:
                is_duplicate = h in kept_set
            else:
                is_duplicate = any((h ^ kh).bit_count() <= threshold for kh in kept_hashes)
            if not is_duplicate:
                kept_hashes.append(h)
                kept_set.add(h)
                keep_indices.append(i)
        return self.subset(keep_indices)

    # --- Statistics ----------------------------------------------------------------

    def stats(self, sample: int | None = None, seed: int | None = None):
        """Computes aggregate statistics over this dataset. See
        imazing.dataset_stats.compute_dataset_stats for details."""
        from .dataset_stats import compute_dataset_stats
        return compute_dataset_stats(self, sample=sample, seed=seed)

    # --- Import / export (format codecs live in dataset_formats.py) ----------------

    @classmethod
    def from_coco(cls, images_dir: str | Path, annotation_file: str | Path) -> "Dataset":
        from .dataset_formats import load_coco
        return load_coco(images_dir, annotation_file)

    def to_coco(self, output_dir: str | Path, annotation_file: str = "annotations.json", copy_images: bool = True,
                class_names: Sequence[str] | None = None):
        from .dataset_formats import save_coco
        return save_coco(self, output_dir, annotation_file, copy_images=copy_images, class_names=class_names)

    @classmethod
    def from_yolo(cls, images_dir: str | Path, labels_dir: str | Path, classes_file: str | Path) -> "Dataset":
        from .dataset_formats import load_yolo
        return load_yolo(images_dir, labels_dir, classes_file)

    def to_yolo(self, output_dir: str | Path, class_names: Sequence[str], copy_images: bool = True):
        from .dataset_formats import save_yolo
        return save_yolo(self, output_dir, class_names, copy_images=copy_images)

    @classmethod
    def from_voc(cls, images_dir: str | Path, annotations_dir: str | Path) -> "Dataset":
        from .dataset_formats import load_voc
        return load_voc(images_dir, annotations_dir)

    def to_voc(self, output_dir: str | Path, copy_images: bool = True):
        from .dataset_formats import save_voc
        return save_voc(self, output_dir, copy_images=copy_images)

    @classmethod
    def from_image_mask_folders(cls, images_dir: str | Path, masks_dir: str | Path) -> "Dataset":
        from .dataset_formats import load_image_mask_folders
        return load_image_mask_folders(images_dir, masks_dir)

    def to_image_mask_folders(self, output_dir: str | Path):
        from .dataset_formats import save_image_mask_folders
        return save_image_mask_folders(self, output_dir)

    def to_class_folders(self, output_dir: str | Path):
        from .dataset_formats import save_class_folders
        return save_class_folders(self, output_dir)