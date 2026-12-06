"""Tests for split construction and the sealed-split guard, on synthetic BDD100K-style labels."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from fieldvision import sealed
from fieldvision.data import splits

CONFIG = {
    "seed": 7,
    "label_files": ["labels/train.json", "labels/val.json"],
    "clear_weather": ["clear", "overcast", "partly cloudy"],
    "groups": {
        "day_clear": {"timeofday": ["daytime"], "weather": "clear_weather"},
        "night_clear": {"timeofday": ["night"], "weather": "clear_weather"},
        "day_rain": {"timeofday": ["daytime"], "weather": ["rainy"]},
    },
    "splits": {
        "day_clear": [{"name": "det_dev", "size": 5}, {"name": "det_train", "size": "rest"}],
        "night_clear": [
            {"name": "night_sealed", "size": 10, "sealed": True},
            {"name": "night_calib", "size": "rest"},
        ],
        "day_rain": [
            {"name": "rain_probe", "size": 3},
            {"name": "rain_sealed", "size": "rest", "sealed": True},
        ],
    },
}


def _frame(name: str, tod: str, weather: str) -> dict:
    return {"name": name, "attributes": {"timeofday": tod, "weather": weather}, "labels": []}


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    train = (
        [_frame(f"d{i}.jpg", "daytime", "clear") for i in range(20)]
        + [_frame(f"n{i}.jpg", "night", "overcast") for i in range(25)]
        + [_frame(f"r{i}.jpg", "daytime", "rainy") for i in range(8)]
        # Excluded everywhere: rainy night, dawn/dusk, foggy, undefined.
        + [_frame("rn.jpg", "night", "rainy"), _frame("dd.jpg", "dawn/dusk", "clear"),
           _frame("fg.jpg", "daytime", "foggy"), _frame("ud.jpg", "undefined", "undefined")]
    )
    val = [_frame(f"vd{i}.jpg", "daytime", "partly cloudy") for i in range(5)]
    (tmp_path / "data" / "labels").mkdir(parents=True)
    (tmp_path / "data" / "labels" / "train.json").write_text(json.dumps(train))
    (tmp_path / "data" / "labels" / "val.json").write_text(json.dumps(val))
    (tmp_path / "splits.yaml").write_text(yaml.safe_dump(CONFIG))
    return tmp_path


def _build(ws: Path, out: str = "splits") -> dict:
    return splits.build(ws / "splits.yaml", ws / "data", ws / out)


def test_predicates_sizes_and_exclusions(workspace: Path) -> None:
    index = _build(workspace)
    counts = {k: v["count"] for k, v in index["splits"].items()}
    assert counts == {
        "det_dev": 5, "det_train": 20,
        "night_sealed": 10, "night_calib": 15,
        "rain_probe": 3, "rain_sealed": 5,
    }
    assert index["excluded_frames"] == 4
    night = (workspace / "splits" / "night_sealed.txt").read_text().split()
    assert all(n.startswith("n") for n in night)


def test_build_is_deterministic(workspace: Path) -> None:
    a = _build(workspace, "a")
    b = _build(workspace, "b")
    assert {k: v["sha256"] for k, v in a["splits"].items()} == {
        k: v["sha256"] for k, v in b["splits"].items()
    }


def test_rebuild_refused_and_verify_detects_tampering(workspace: Path) -> None:
    _build(workspace)
    with pytest.raises(splits.SplitError):
        _build(workspace)
    assert splits.verify(workspace / "splits") == []
    with open(workspace / "splits" / "det_dev.txt", "a") as fh:
        fh.write("n0.jpg\n")
    problems = splits.verify(workspace / "splits")
    assert any("changed" in p for p in problems)
    assert any("in both" in p for p in problems)


def test_too_small_group_raises(workspace: Path) -> None:
    cfg = yaml.safe_load((workspace / "splits.yaml").read_text())
    cfg["splits"]["day_rain"][0]["size"] = 100
    (workspace / "splits.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(splits.SplitError):
        _build(workspace)


def test_sealed_split_refused_without_final_eval(workspace: Path) -> None:
    _build(workspace)
    d = workspace / "splits"
    assert len(sealed.load_split("night_calib", d)) == 15
    with pytest.raises(sealed.SealedSplitError):
        sealed.load_split("night_sealed", d)


def test_sealed_split_is_single_use(workspace: Path) -> None:
    _build(workspace)
    d = workspace / "splits"
    sealed._opened_this_process.clear()
    names = sealed.load_split("rain_sealed", d, final_eval=True, require_clean_git=False)
    assert len(names) == 5
    # Same process may re-read it ...
    sealed.load_split("rain_sealed", d, final_eval=True, require_clean_git=False)
    # ... but a new process (simulated by clearing the cache) may not.
    sealed._opened_this_process.clear()
    with pytest.raises(sealed.SealedSplitError, match="already opened"):
        sealed.load_split("rain_sealed", d, final_eval=True, require_clean_git=False)
    log = (d / sealed.LOG_NAME).read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["split"] == "rain_sealed"


def test_tampered_manifest_refused_by_loader(workspace: Path) -> None:
    _build(workspace)
    d = workspace / "splits"
    (d / "night_calib.txt").write_text("x.jpg\n")
    with pytest.raises(sealed.SealedSplitError, match="hash"):
        sealed.load_split("night_calib", d)
