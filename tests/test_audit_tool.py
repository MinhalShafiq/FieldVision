"""Tests for audit record validation."""

from __future__ import annotations

from fieldvision.audit_tool import validate

ITEM = {"boxes": [
    {"id": 0, "category": "pedestrian", "person": True, "box": [0, 0, 50, 100]},
    {"id": 3, "category": "car", "person": False, "box": [100, 100, 300, 200]},
]}


def _rec(boxes, missing=()):
    return {"boxes": boxes, "missing": list(missing)}


def test_all_ok_is_valid() -> None:
    assert validate(_rec([{"id": 0, "verdict": "ok"}, {"id": 3, "verdict": "ok"}]), ITEM) is None


def test_every_box_needs_a_verdict() -> None:
    assert "every original box" in validate(_rec([{"id": 0, "verdict": "ok"}]), ITEM)


def test_misplaced_needs_a_corrected_box_inside_the_image() -> None:
    bad = _rec([{"id": 0, "verdict": "misplaced"}, {"id": 3, "verdict": "ok"}])
    assert validate(bad, ITEM)
    good = _rec([{"id": 0, "verdict": "misplaced", "new_box": [1, 1, 40, 90]}, {"id": 3, "verdict": "ok"}])
    assert validate(good, ITEM) is None


def test_non_person_box_can_only_become_a_person() -> None:
    assert validate(_rec([{"id": 0, "verdict": "ok"}, {"id": 3, "verdict": "spurious"}]), ITEM)
    assert validate(_rec([{"id": 0, "verdict": "ok"},
                          {"id": 3, "verdict": "wrong_class", "new_category": "truck"}]), ITEM)
    assert validate(_rec([{"id": 0, "verdict": "ok"},
                          {"id": 3, "verdict": "wrong_class", "new_category": "rider"}]), ITEM) is None


def test_wrong_class_must_change_the_class() -> None:
    rec = _rec([{"id": 0, "verdict": "wrong_class", "new_category": "pedestrian"}, {"id": 3, "verdict": "ok"}])
    assert validate(rec, ITEM)


def test_missing_boxes_must_be_persons_inside_the_image() -> None:
    ok = [{"id": 0, "verdict": "ok"}, {"id": 3, "verdict": "ok"}]
    assert validate(_rec(ok, [{"category": "rider", "box": [10, 10, 30, 60]}]), ITEM) is None
    assert validate(_rec(ok, [{"category": "car", "box": [10, 10, 30, 60]}]), ITEM)
    assert validate(_rec(ok, [{"category": "rider", "box": [10, 10, 1300, 60]}]), ITEM)
