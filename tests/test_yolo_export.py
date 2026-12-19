"""Tests for BDD100K -> YOLO label conversion."""

from __future__ import annotations

from pathlib import Path

import pytest

from fieldvision.data.yolo_export import IMAGE_H, IMAGE_W, to_yolo_lines

CLASSES = {"pedestrian": 0, "rider": 1, "car": 2}


def _box(cat: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"category": cat, "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}


def test_normalised_centre_format() -> None:
    lines = to_yolo_lines({"labels": [_box("car", 0, 0, 640, 360)]}, CLASSES)
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "2"
    assert float(cx) == pytest.approx(320 / IMAGE_W)
    assert float(cy) == pytest.approx(180 / IMAGE_H)
    assert float(w) == pytest.approx(0.5)
    assert float(h) == pytest.approx(0.5)


def test_legacy_names_mapped_and_unknown_classes_dropped() -> None:
    entry = {"labels": [_box("person", 10, 10, 20, 40), _box("traffic sign", 1, 1, 5, 5),
                        {"category": "drivable area", "poly2d": []}]}
    lines = to_yolo_lines(entry, CLASSES)
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_boxes_clipped_and_degenerate_dropped() -> None:
    entry = {"labels": [_box("rider", -10, -10, 10, 10), _box("car", 50, 50, 50, 80)]}
    lines = to_yolo_lines(entry, CLASSES)
    assert len(lines) == 1
    _, cx, cy, w, h = map(float, lines[0].split())
    assert cx - w / 2 >= -1e-6 and cy - h / 2 >= -1e-6


def test_missing_labels_is_background() -> None:
    assert to_yolo_lines({"name": "x.jpg"}, CLASSES) == []


def test_image_links_work_with_relative_data_path(tmp_path, monkeypatch) -> None:
    import json

    from fieldvision.data.splits import INDEX_NAME, file_sha256
    from fieldvision.data.yolo_export import export

    images = tmp_path / "data" / "bdd100k" / "images" / "100k" / "train"
    images.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"jpg")
    labels = tmp_path / "data" / "labels.json"
    labels.write_text(json.dumps([{"name": "a.jpg", "labels": [_box("car", 0, 0, 10, 10)]}]))
    config = tmp_path / "splits.yaml"
    config.write_text("label_files: [labels.json]\n")
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "s.txt").write_text("a.jpg\n")
    meta = {"sha256": file_sha256(splits / "s.txt"), "sealed": False}
    (splits / INDEX_NAME).write_text(json.dumps({"splits": {"s": meta}}))

    monkeypatch.chdir(tmp_path)
    export(Path("data"), ["s"], ["car"], Path("out"), Path("splits"), Path("splits.yaml"))
    assert (tmp_path / "out" / "images" / "a.jpg").read_bytes() == b"jpg"
