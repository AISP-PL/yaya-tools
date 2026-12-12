import json
from pathlib import Path

import pytest

from yaya_tools.yolo_scan import iter_yolo_annotations, main, scan_yolo


def test_scan_counts_frames_and_boxes(tmp_path: Path) -> None:
    for name in ("positive.JPEG", "negative.webp", "missing.jpg"):
        (tmp_path / name).touch()
    (tmp_path / "positive.TXT").write_text(
        "\ufeff1 0 1 0.2 0.3\n1 0.5 0.5 0.2 0.3\n2 0.5 0.5 1 1\n",
        encoding="utf-8",
    )
    (tmp_path / "negative.txt").write_text("\n \n", encoding="utf-8")
    (tmp_path / "test.txt").touch()
    (tmp_path / "stress-test.txt").touch()
    (tmp_path / "orphan.txt").touch()

    report = scan_yolo(tmp_path, class_count=3, max_examples=1, ignore_root_lists=["stress-test.txt"])

    assert (report.images, report.annotated, report.negatives, report.missing, report.orphan_labels) == (3, 1, 1, 1, 1)
    assert report.class_images == {1: 1, 2: 1}
    assert report.class_boxes == {1: 2, 2: 1}
    assert report.boxes == 3
    assert [example.status for example in report.examples] == ["missing"]


def test_pair_separate_roots_by_relative_stem(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    for split in ("a", "b"):
        (images / split).mkdir(parents=True)
        (labels / split).mkdir(parents=True)
        (images / split / "frame.png").touch()
    (labels / "b" / "FRAME.txt").touch()
    (labels / "b" / "train.txt").touch()

    records = list(iter_yolo_annotations(images, labels))

    assert [(record.image, record.label, record.status) for record in records] == [
        ("a/frame.png", None, "missing"),
        ("b/frame.png", "b/FRAME.txt", "negative"),
        (None, "b/train.txt", "orphan"),
    ]
    assert scan_yolo(images, labels, recursive=False).images == 0


@pytest.mark.parametrize(
    "bad_box",
    ["3 0.5 0.5 1 1", "-1 0.5 0.5 1 1", "0 nan 0.5 1 1", "0 0.5 0.5 inf 1", "0 0.5 0.5 0 1", "0 0.5"],
)
def test_invalid_label_does_not_count_partial_boxes(tmp_path: Path, bad_box: str) -> None:
    (tmp_path / "frame.png").touch()
    (tmp_path / "frame.txt").write_text(f"0 0.5 0.5 1 1\n{bad_box}\n", encoding="utf-8")

    report = scan_yolo(tmp_path, class_count=3)

    assert report.invalid == 1
    assert report.boxes == 0
    assert (report.examples[0].reason or "").startswith("line 2:")


def test_duplicate_image_stem_is_ambiguous(tmp_path: Path) -> None:
    for name in ("frame.png", "frame.jpg", "frame.txt"):
        (tmp_path / name).touch()

    report = scan_yolo(tmp_path)

    assert (report.images, report.ambiguous, report.negatives, report.orphan_labels) == (2, 2, 0, 0)


def test_cli_machine_readable_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "empty.jpg").touch()
    (tmp_path / "empty.txt").touch()
    (tmp_path / "missing.jpg").touch()

    assert main([str(tmp_path), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["negatives"] == 1
    assert main([str(tmp_path), "--format", "jsonl", "--strict"]) == 1
    assert [json.loads(line)["status"] for line in capsys.readouterr().out.splitlines()] == ["negative", "missing"]
    assert main([str(tmp_path / "not-a-directory"), "--format", "json"]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Dataset directory does not exist" in output.err
