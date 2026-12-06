"""Build and verify the FieldVision split manifests from BDD100K attributes.

    python -m fieldvision.data.splits build  --config configs/splits.yaml --data $FV_DATA --out splits
    python -m fieldvision.data.splits verify --out splits

`build` writes one manifest per split (`splits/<name>.txt`, one image name per
line, sorted) and `splits/index.json` with each manifest's size, group, sealed
flag and SHA-256. Commit both. From then on, `verify` (and every loader in
fieldvision.sealed) checks that no manifest has changed.

BDD100K has one keyframe per video, so splitting by image name cannot put two
frames of the same video on both sides of a split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

INDEX_NAME = "index.json"


class SplitError(RuntimeError):
    pass


# --------------------------------------------------------------------------- loading

def load_frames(label_paths: list[Path]) -> list[dict]:
    """Read BDD100K label JSON files and return one record per image.

    Works with the det_20 files (`det_train.json`, `det_val.json`) and the older
    `bdd100k_labels_images_*.json` files: both store `attributes.timeofday` and
    `attributes.weather` per image.
    """
    frames: list[dict] = []
    seen: dict[str, str] = {}
    for path in label_paths:
        with open(path) as fh:
            entries = json.load(fh)
        for entry in entries:
            name = entry["name"]
            if name in seen:
                raise SplitError(f"image {name} appears in both {seen[name]} and {path.name}")
            seen[name] = path.name
            attrs = entry.get("attributes") or {}
            frames.append(
                {
                    "name": name,
                    "timeofday": attrs.get("timeofday", "undefined"),
                    "weather": attrs.get("weather", "undefined"),
                    "source": path.name,
                }
            )
    return frames


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- grouping

def _resolve(values, config: dict) -> set[str]:
    """A predicate value is either a list or the name of a list defined at top level."""
    if isinstance(values, str):
        values = config[values]
    return set(values)


def assign_groups(frames: list[dict], config: dict) -> dict[str, list[str]]:
    """Map each group name to the sorted image names whose attributes match it."""
    predicates = {
        group: (_resolve(spec["timeofday"], config), _resolve(spec["weather"], config))
        for group, spec in config["groups"].items()
    }
    groups: dict[str, list[str]] = {g: [] for g in predicates}
    for frame in frames:
        matches = [
            g for g, (tod, weather) in predicates.items()
            if frame["timeofday"] in tod and frame["weather"] in weather
        ]
        if len(matches) > 1:
            raise SplitError(f"{frame['name']} matches several groups: {matches}")
        if matches:
            groups[matches[0]].append(frame["name"])
    return {g: sorted(names) for g, names in groups.items()}


def carve(names: list[str], specs: list[dict], seed: int, group: str) -> dict[str, list[str]]:
    """Shuffle one group deterministically and cut it into the listed splits in order."""
    order = sorted(names)
    random.Random(f"{seed}:{group}").shuffle(order)
    out: dict[str, list[str]] = {}
    cursor = 0
    for i, spec in enumerate(specs):
        size = spec["size"]
        if size == "rest":
            if i != len(specs) - 1:
                raise SplitError(f"'rest' must be the last split in group {group}")
            chunk = order[cursor:]
        else:
            if cursor + size > len(order):
                raise SplitError(
                    f"group {group} has {len(order)} frames, not enough for "
                    f"{spec['name']} (needs {size} after {cursor} already taken)"
                )
            chunk = order[cursor:cursor + size]
        cursor += len(chunk)
        out[spec["name"]] = sorted(chunk)
    return out


# --------------------------------------------------------------------------- build / verify

def build(config_path: Path, data_root: Path, out_dir: Path) -> dict:
    config = yaml.safe_load(config_path.read_text())
    label_paths = [data_root / p for p in config["label_files"]]
    missing = [str(p) for p in label_paths if not p.exists()]
    if missing:
        raise SplitError(f"label files not found: {missing}")

    frames = load_frames(label_paths)
    groups = assign_groups(frames, config)

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / INDEX_NAME).exists():
        raise SplitError(
            f"{out_dir / INDEX_NAME} already exists. Manifests are frozen once built; "
            "delete them deliberately (and say why in the pre-registration) to rebuild."
        )

    index: dict = {
        "config_sha256": file_sha256(config_path),
        "label_files": {p.name: file_sha256(p) for p in label_paths},
        "total_frames": len(frames),
        "excluded_frames": len(frames) - sum(len(v) for v in groups.values()),
        "attribute_counts": {
            "timeofday": dict(Counter(f["timeofday"] for f in frames)),
            "weather": dict(Counter(f["weather"] for f in frames)),
        },
        "splits": {},
    }
    for group, specs in config["splits"].items():
        for name, members in carve(groups[group], specs, config["seed"], group).items():
            path = out_dir / f"{name}.txt"
            path.write_text("".join(f"{m}\n" for m in members))
            sealed = next(bool(s.get("sealed", False)) for s in specs if s["name"] == name)
            index["splits"][name] = {
                "group": group,
                "sealed": sealed,
                "count": len(members),
                "sha256": file_sha256(path),
            }
    (out_dir / INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index


def verify(out_dir: Path) -> list[str]:
    """Return a list of problems; empty means every manifest matches its recorded hash."""
    index = json.loads((out_dir / INDEX_NAME).read_text())
    problems = []
    seen: dict[str, str] = {}
    for name, meta in index["splits"].items():
        path = out_dir / f"{name}.txt"
        if not path.exists():
            problems.append(f"{name}: manifest missing")
            continue
        if file_sha256(path) != meta["sha256"]:
            problems.append(f"{name}: manifest changed since it was hashed")
        for line in path.read_text().splitlines():
            if line in seen:
                problems.append(f"{line} is in both {seen[line]} and {name}")
            seen[line] = name
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", type=Path, default=Path("configs/splits.yaml"))
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out", type=Path, default=Path("splits"))
    v = sub.add_parser("verify")
    v.add_argument("--out", type=Path, default=Path("splits"))
    args = parser.parse_args(argv)

    if args.cmd == "build":
        index = build(args.config, args.data, args.out)
        width = max(len(n) for n in index["splits"])
        for name, meta in index["splits"].items():
            flag = "SEALED" if meta["sealed"] else ""
            print(f"{name:<{width}}  {meta['count']:>6}  {flag}")
        print(f"excluded (no matching group): {index['excluded_frames']}")
        return 0

    problems = verify(args.out)
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if not problems:
        print("OK: all manifests match their recorded hashes and are disjoint")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
