"""Tests for the audit sample draw."""

from __future__ import annotations

from fieldvision.audit_sample import allocate, density_group, draw, scene_group


def test_allocation_is_proportional_and_exact() -> None:
    alloc = allocate({"a": 500, "b": 300, "c": 200}, 100)
    assert alloc == {"a": 50, "b": 30, "c": 20}
    assert sum(allocate({"a": 1, "b": 1, "c": 1}, 2).values()) == 2


def test_draw_is_deterministic_and_within_strata() -> None:
    strata = {"x": [f"x{i}" for i in range(50)], "y": [f"y{i}" for i in range(50)]}
    s1, alloc = draw(strata, 10, 7)
    s2, _ = draw(strata, 10, 7)
    assert s1 == s2 and alloc == {"x": 5, "y": 5}
    assert sum(n.startswith("x") for n in s1) == 5


def test_groups() -> None:
    assert scene_group("tunnel") == "residential+other"
    assert [density_group(n) for n in (7, 8, 13, 14)] == ["<=7", "8-13", "8-13", ">=14"]
