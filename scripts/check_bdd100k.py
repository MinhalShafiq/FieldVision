"""Check that BDD100K is laid out where FieldVision expects it.

    python scripts/check_bdd100k.py --data $FV_DATA

Expected layout (the official zips unpack to this):

    $FV_DATA/bdd100k/images/100k/train/*.jpg    70,000 images
    $FV_DATA/bdd100k/images/100k/val/*.jpg      10,000 images
    $FV_DATA/bdd100k/labels/det_20/det_train.json
    $FV_DATA/bdd100k/labels/det_20/det_val.json
    (or the 2018 release: $FV_DATA/bdd100k/labels/bdd100k_labels_images_{train,val}.json)

Prints image counts, label-entry counts, attribute counts and any labelled image
whose JPEG is missing. Exits non-zero if anything required is absent.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.data / "bdd100k"
    ok = True

    for split in ("train", "val"):
        img_dir = root / "images" / "100k" / split
        candidates = [root / "labels" / "det_20" / f"det_{split}.json",
                      root / "labels" / f"bdd100k_labels_images_{split}.json"]
        label_file = next((c for c in candidates if c.is_file()), candidates[0])
        if not img_dir.is_dir():
            print(f"MISSING: {img_dir}")
            ok = False
            continue
        if not label_file.is_file():
            print(f"MISSING: {label_file}")
            ok = False
            continue

        images = {p.name for p in img_dir.glob("*.jpg")}
        entries = json.loads(label_file.read_text())
        names = [e["name"] for e in entries]
        missing = [n for n in names if n not in images]
        tod = Counter((e.get("attributes") or {}).get("timeofday", "undefined") for e in entries)
        weather = Counter((e.get("attributes") or {}).get("weather", "undefined") for e in entries)
        with_boxes = sum(1 for e in entries if any("box2d" in l for l in e.get("labels") or []))

        print(f"   labels: {label_file.relative_to(args.data)}")
        print(f"== {split}: {len(images)} images, {len(entries)} label entries, {with_boxes} with boxes")
        print(f"   timeofday: {dict(tod.most_common())}")
        print(f"   weather:   {dict(weather.most_common())}")
        if missing:
            print(f"   {len(missing)} labelled images have no JPEG, e.g. {missing[:3]}")
            ok = False

    print("OK: BDD100K layout looks complete" if ok else "FAIL: see messages above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
