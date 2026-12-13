"""Prepare the throwaway subset used to time one training epoch (decision: timing run).

    python scripts/prepare_timing_subset.py --data $FV_DATA --labels-train <json> --labels-val <json> \
        --out $FV_DATA/timing

Uses only the `day_clear` group from configs/splits.yaml (daytime, clear, overcast
or partly cloudy). Those frames are detector-training material under every split,
and are never part of a sealed set, so this subset cannot leak test data. It does
not go through the split builder: nothing here is frozen or hashed, and the real
splits are built separately.

Writes:
    <out>/labels/<stem>.txt   YOLO labels for the configured classes
    <out>/train.txt           ./images/<name> for every day-clear training-pool frame
    <out>/val.txt             ./images/<name> for a fixed random 500 day-clear val-pool frames
    <out>/sources.txt         absolute path of every image to stage, one per line
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from fieldvision.data.splits import assign_groups
from fieldvision.data.yolo_export import load_classes, to_yolo_lines

VAL_SIZE = 500


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels-train", type=Path, required=True)
    parser.add_argument("--labels-val", type=Path, required=True)
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.splits_config.read_text())
    classes = load_classes(args.classes_config)
    class_index = {c: i for i, c in enumerate(classes)}
    (args.out / "labels").mkdir(parents=True, exist_ok=True)

    sources: list[str] = []
    counts = {}
    for pool, label_file in (("train", args.labels_train), ("val", args.labels_val)):
        entries = {e["name"]: e for e in json.loads(label_file.read_text())}
        frames = [
            {"name": n, "timeofday": (e.get("attributes") or {}).get("timeofday", "undefined"),
             "weather": (e.get("attributes") or {}).get("weather", "undefined")}
            for n, e in entries.items()
        ]
        names = assign_groups(frames, config)["day_clear"]
        if pool == "val":
            names = sorted(random.Random(config["seed"]).sample(names, VAL_SIZE))
        image_dir = args.data / "bdd100k" / "images" / "100k" / pool
        with open(args.out / f"{pool}.txt", "w") as listing:
            for name in names:
                lines = to_yolo_lines(entries[name], class_index)
                (args.out / "labels" / f"{Path(name).stem}.txt").write_text("".join(f"{l}\n" for l in lines))
                listing.write(f"./images/{name}\n")
                sources.append(str(image_dir / name))
        counts[pool] = len(names)

    (args.out / "sources.txt").write_text("".join(f"{s}\n" for s in sources))
    print(f"timing subset: {counts['train']} train, {counts['val']} val images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
