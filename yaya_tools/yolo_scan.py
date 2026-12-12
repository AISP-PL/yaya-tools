"""Read-only indexing and auditing for YOLO detection datasets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from yaya_tools.helpers.files import image_extensions

IMAGE_SUFFIXES = frozenset(image_extensions()) | {".tif", ".webp"}
ROOT_LISTS = {"classes.txt", "dataset.txt", "test.txt", "train.txt", "val.txt", "validation.txt"}
Status = Literal["annotated", "negative", "missing", "invalid", "ambiguous", "orphan"]


@dataclass(frozen=True)
class AnnotationRecord:
    """One image or orphan label with paths relative to their respective roots."""

    image: str | None
    label: str | None
    status: Status
    class_boxes: dict[int, int] = field(default_factory=dict)
    reason: str | None = None


@dataclass(frozen=True)
class ScanReport:
    """Dataset counts and a bounded sample of problems."""

    images: int
    annotated: int
    negatives: int
    missing: int
    invalid: int
    ambiguous: int
    orphan_labels: int
    class_images: dict[int, int]
    class_boxes: dict[int, int]
    examples: list[AnnotationRecord]

    @property
    def boxes(self) -> int:
        """Return the number of boxes from valid annotations."""
        return sum(self.class_boxes.values())


def _walk(root: Path, recursive: bool) -> Iterator[Path]:
    def raise_error(error: OSError) -> None:
        raise error

    for directory, children, names in os.walk(root, onerror=raise_error):
        if not recursive:
            children.clear()
        relative = Path(directory).relative_to(root)
        for name in names:
            yield relative / name


def _index(images_dir: Path, labels_dir: Path, recursive: bool) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    images: dict[str, list[Path]] = defaultdict(list)
    labels: dict[str, list[Path]] = defaultdict(list)

    def index_root(root: Path, include_images: bool, include_labels: bool) -> None:
        for path in _walk(root, recursive):
            suffix = path.suffix.lower()
            if include_images and suffix in IMAGE_SUFFIXES:
                images[path.with_suffix("").as_posix().casefold()].append(path)
            elif include_labels and suffix == ".txt":
                labels[path.with_suffix("").as_posix().casefold()].append(path)

    index_root(images_dir, include_images=True, include_labels=images_dir == labels_dir)
    if images_dir != labels_dir:
        index_root(labels_dir, include_images=False, include_labels=True)
    return images, labels


def _read_boxes(path: Path, class_count: int | None) -> dict[int, int]:
    counts: Counter[int] = Counter()
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"line {line_number}: expected class_id x_center y_center width height")
            try:
                class_id = int(fields[0])
                center_x, center_y, width, height = (float(field) for field in fields[1:])
            except ValueError as error:
                raise ValueError(f"line {line_number}: invalid numeric value") from error
            if class_id < 0 or (class_count is not None and class_id >= class_count):
                raise ValueError(f"line {line_number}: class ID {class_id} outside the allowed range")
            if not (0 <= center_x <= 1 and 0 <= center_y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError(f"line {line_number}: invalid normalized box")
            counts[class_id] += 1
    return dict(sorted(counts.items()))


def iter_yolo_annotations(
    images_dir: str | Path,
    labels_dir: str | Path | None = None,
    *,
    recursive: bool = True,
    class_count: int | None = None,
    ignore_root_lists: Collection[str] = (),
) -> Iterator[AnnotationRecord]:
    """Yield a stable audit of detection labels without opening any image files.

    A present label without boxes is an explicit negative. A missing label has
    its own status. Paths in the records are relative to the two input roots.
    """
    if class_count is not None and class_count < 1:
        raise ValueError("class_count must be positive")
    image_root = Path(images_dir).resolve()
    label_root = Path(labels_dir).resolve() if labels_dir is not None else image_root
    for root in (image_root, label_root):
        if not root.is_dir():
            raise NotADirectoryError(f"Dataset directory does not exist: {root}")

    root_lists = ROOT_LISTS | {name.casefold() for name in ignore_root_lists}
    images, labels = _index(image_root, label_root, recursive)
    for key in sorted(images.keys() | labels.keys()):
        image_paths = images.get(key, [])
        label_paths = labels.get(key, [])
        if not image_paths:
            for label_path in sorted(label_paths):
                if len(label_path.parts) != 1 or label_path.name.casefold() not in root_lists:
                    yield AnnotationRecord(None, label_path.as_posix(), "orphan")
            continue
        if len(image_paths) != 1 or len(label_paths) > 1:
            reason = f"{len(image_paths)} images and {len(label_paths)} labels share a relative stem"
            for image_path in sorted(image_paths):
                yield AnnotationRecord(image_path.as_posix(), None, "ambiguous", reason=reason)
            continue
        image = image_paths[0].as_posix()
        if not label_paths:
            yield AnnotationRecord(image, None, "missing")
            continue
        label_path = label_paths[0]
        label = label_path.as_posix()
        try:
            boxes = _read_boxes(label_root / label_path, class_count)
        except (OSError, ValueError) as error:
            yield AnnotationRecord(image, label, "invalid", reason=str(error))
        else:
            yield AnnotationRecord(image, label, "annotated" if boxes else "negative", boxes)


def scan_yolo(
    images_dir: str | Path,
    labels_dir: str | Path | None = None,
    *,
    recursive: bool = True,
    class_count: int | None = None,
    ignore_root_lists: Collection[str] = (),
    max_examples: int = 20,
) -> ScanReport:
    """Count images and boxes per class and collect a small diagnostic sample."""
    if max_examples < 0:
        raise ValueError("max_examples must be non-negative")
    statuses: Counter[Status] = Counter()
    class_images: Counter[int] = Counter()
    class_boxes: Counter[int] = Counter()
    examples: list[AnnotationRecord] = []
    for record in iter_yolo_annotations(
        images_dir, labels_dir, recursive=recursive, class_count=class_count, ignore_root_lists=ignore_root_lists
    ):
        statuses[record.status] += 1
        if record.status == "annotated":
            class_images.update(record.class_boxes.keys())
            class_boxes.update(record.class_boxes)
        elif record.status != "negative" and len(examples) < max_examples:
            examples.append(record)
    return ScanReport(
        images=statuses.total() - statuses["orphan"],
        annotated=statuses["annotated"],
        negatives=statuses["negative"],
        missing=statuses["missing"],
        invalid=statuses["invalid"],
        ambiguous=statuses["ambiguous"],
        orphan_labels=statuses["orphan"],
        class_images=dict(sorted(class_images.items())),
        class_boxes=dict(sorted(class_boxes.items())),
        examples=examples,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the dataset scan and return a script-friendly exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Image directory. Labels are paired alongside images by default.")
    parser.add_argument("--labels", type=Path, help="Separate label root with matching relative paths.")
    parser.add_argument("--flat", action="store_true", help="Scan only the given directories.")
    parser.add_argument("--classes", type=int, help="Require class IDs from 0 to this number minus one.")
    parser.add_argument(
        "--format", choices=("text", "json", "jsonl"), default="text", help="Use JSONL for individual records."
    )
    parser.add_argument("--max-examples", type=int, default=20, help="Maximum diagnostic examples in a summary.")
    parser.add_argument("--strict", action="store_true", help="Treat missing labels as errors.")
    parser.add_argument(
        "--ignore-root-list",
        action="append",
        default=[],
        metavar="NAME",
        help="Ignore an additional unpaired root TXT list. Repeat to add more names.",
    )
    args = parser.parse_args(argv)
    try:
        if args.format == "jsonl":
            problems = False
            for record in iter_yolo_annotations(
                args.images,
                args.labels,
                recursive=not args.flat,
                class_count=args.classes,
                ignore_root_lists=args.ignore_root_list,
            ):
                print(json.dumps(asdict(record), ensure_ascii=False))
                problems |= record.status in {"invalid", "ambiguous", "orphan"} or (
                    args.strict and record.status == "missing"
                )
            return int(problems)
        report = scan_yolo(
            args.images,
            args.labels,
            recursive=not args.flat,
            class_count=args.classes,
            max_examples=args.max_examples,
            ignore_root_lists=args.ignore_root_list,
        )
    except (OSError, ValueError) as error:
        print(f"yaya-scan: {error}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps({**asdict(report), "boxes": report.boxes}, ensure_ascii=False))
    else:
        print(
            f"images={report.images} annotated={report.annotated} negatives={report.negatives} missing={report.missing} "
            f"invalid={report.invalid} ambiguous={report.ambiguous} orphan_labels={report.orphan_labels} boxes={report.boxes}"
        )
        for class_id, boxes in report.class_boxes.items():
            print(f"class_id={class_id} images={report.class_images[class_id]} boxes={boxes}")
        for example in report.examples:
            print(f"{example.status}: {example.image or example.label} {example.reason or ''}".rstrip())
    return int(bool(report.invalid or report.ambiguous or report.orphan_labels or (args.strict and report.missing)))


if __name__ == "__main__":
    raise SystemExit(main())
