"""Export BDD100K detection labels for a set of splits into the YOLO format.

    python -m fieldvision.data.yolo_export --data $FV_DATA --splits det_train det_dev \
        --classes-config configs/classes.yaml --out $FV_DATA/yolo

Layout written (ultralytics finds a label by swapping /images/ for /labels/):

    <out>/images/<name>.jpg     symlink to the original BDD100K image
    <out>/labels/<name>.txt     one "class cx cy w h" line per box, normalised to [0, 1]
    <out>/<split>.txt           list of ./images/<name>.jpg for that split
    <out>/dataset.yaml          ultralytics data config (train/val = the first two splits)

Splits are read through fieldvision.sealed, so a sealed split cannot be exported
by accident. Boxes of classes outside the configured set are dropped; images with
no remaining boxes get an empty label file and count as background.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import yaml

from fieldvision.sealed import load_split

# All BDD100K images are 1280 x 720.
IMAGE_W, IMAGE_H = 1280, 720

# Older BDD100K label files use different category names for the same classes.
LEGACY_NAMES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle"}


def load_classes(path: Path) -> list[str]:
    classes = yaml.safe_load(path.read_text())["classes"]
    if not classes or any("TODO" in str(c) for c in classes):
        raise SystemExit(f"{path}: the class list is not filled in yet")
    return list(classes)


def to_yolo_lines(entry: dict, class_index: dict[str, int]) -> list[str]:
    lines = []
    for label in entry.get("labels") or []:
        box = label.get("box2d")
        if box is None:
            continue
        category = LEGACY_NAMES.get(label["category"], label["category"])
        if category not in class_index:
            continue
        x1, y1 = max(0.0, box["x1"]), max(0.0, box["y1"])
        x2, y2 = min(float(IMAGE_W), box["x2"]), min(float(IMAGE_H), box["y2"])
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / IMAGE_W, (y1 + y2) / 2 / IMAGE_H
        w, h = (x2 - x1) / IMAGE_W, (y2 - y1) / IMAGE_H
        lines.append(f"{class_index[category]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def export(data_root: Path, split_names: list[str], classes: list[str], out: Path,
           splits_dir: Path = Path("splits"),
           splits_config: Path = Path("configs/splits.yaml")) -> dict:
    """Label files come from configs/splits.yaml, so the 2018 and det_20 releases both work.

    The image pool (train or val) is inferred from each label file's name.
    """
    data_root = data_root.resolve()  # symlinks must be absolute to work from out/
    bdd = data_root / "bdd100k"
    entries: dict[str, dict] = {}
    image_dir_of: dict[str, Path] = {}
    for rel in yaml.safe_load(splits_config.read_text())["label_files"]:
        pool = "val" if "val" in Path(rel).name else "train"
        for entry in json.loads((data_root / rel).read_text()):
            entries[entry["name"]] = entry
            image_dir_of[entry["name"]] = bdd / "images" / "100k" / pool

    class_index = {c: i for i, c in enumerate(classes)}
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    stats: dict = {}
    for split in split_names:
        names = load_split(split, splits_dir)
        boxes: Counter = Counter()
        background = 0
        with open(out / f"{split}.txt", "w") as listing:
            for name in names:
                link = out / "images" / name
                if not link.exists():
                    os.symlink(image_dir_of[name] / name, link)
                lines = to_yolo_lines(entries[name], class_index)
                (out / "labels" / f"{Path(name).stem}.txt").write_text("".join(f"{l}\n" for l in lines))
                background += not lines
                boxes.update(classes[int(l.split()[0])] for l in lines)
                listing.write(f"./images/{name}\n")
        stats[split] = {"images": len(names), "background": background, "boxes": dict(boxes)}

    dataset = {
        "path": str(out.resolve()),
        "train": f"{split_names[0]}.txt",
        "val": f"{split_names[1] if len(split_names) > 1 else split_names[0]}.txt",
        "names": dict(enumerate(classes)),
    }
    (out / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False))
    (out / "export_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True, help="first = train, second = val")
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    stats = export(args.data, args.splits, load_classes(args.classes_config), args.out,
                   args.splits_dir, args.splits_config)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
