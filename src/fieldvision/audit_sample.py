"""Draw the label-audit sample from the night sealed set (labels only, no model).

    python -m fieldvision.audit_sample --data $FV_DATA --out audit

Stratified random sample (D-021):

    strata  scene (city street / highway / residential+other)
            x object density (boxes of the 6 classes: <=7, 8-13, >=14)
    size    1,000 images, allocated proportionally (largest remainder)
    seed    20230660 (configs/splits.yaml); each stratum uses its own RNG stream

Also draws the 100-image agreement subset from the sample. Writes
<out>/night_audit_sample.txt, <out>/night_agreement_subset.txt and
<out>/sample_meta.json (stratum sizes, allocation, weights, manifest hash).

Reading sealed *labels* is allowed by the sealing rules; this module never
touches images or models. It verifies the night_sealed manifest hash itself
instead of going through fieldvision.sealed.load_split, which only opens sealed
splits for the final evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from fieldvision.data.splits import INDEX_NAME, file_sha256
from fieldvision.data.yolo_export import LEGACY_NAMES, load_classes

SPLIT = "night_sealed"
SAMPLE_SIZE = 1000
AGREEMENT_SIZE = 100


def scene_group(scene: str) -> str:
    return scene if scene in ("city street", "highway") else "residential+other"


def density_group(n_boxes: int) -> str:
    return "<=7" if n_boxes <= 7 else ("8-13" if n_boxes <= 13 else ">=14")


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Proportional allocation with largest remainders; sums exactly to total."""
    n = sum(sizes.values())
    exact = {k: total * v / n for k, v in sizes.items()}
    alloc = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - alloc[k]), k))[: total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def draw(strata: dict[str, list[str]], total: int, seed: int) -> tuple[list[str], dict[str, int]]:
    alloc = allocate({k: len(v) for k, v in strata.items()}, total)
    sample = []
    for key in sorted(strata):
        sample += random.Random(f"{seed}:audit:{key}").sample(sorted(strata[key]), alloc[key])
    return sorted(sample), alloc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("audit"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes.yaml"))
    args = parser.parse_args(argv)

    index = json.loads((args.splits_dir / INDEX_NAME).read_text())["splits"][SPLIT]
    manifest = args.splits_dir / f"{SPLIT}.txt"
    if file_sha256(manifest) != index["sha256"]:
        raise SystemExit(f"{manifest} does not match its recorded hash")
    names = set(manifest.read_text().split())
    config = yaml.safe_load(args.splits_config.read_text())
    classes = set(load_classes(args.classes_config))
    seed = int(config["seed"])

    strata: dict[str, list[str]] = {}
    for rel in config["label_files"]:
        for entry in json.loads((args.data / rel).read_text()):
            if entry["name"] not in names:
                continue
            n_boxes = sum(1 for l in entry.get("labels") or []
                          if "box2d" in l and LEGACY_NAMES.get(l["category"], l["category"]) in classes)
            key = f"{scene_group(entry['attributes']['scene'])} | {density_group(n_boxes)}"
            strata.setdefault(key, []).append(entry["name"])
    if sum(len(v) for v in strata.values()) != len(names):
        raise SystemExit("not every night_sealed frame was found in the label files")

    sample, alloc = draw(strata, SAMPLE_SIZE, seed)
    agreement = sorted(random.Random(f"{seed}:audit:agreement").sample(sample, AGREEMENT_SIZE))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "night_audit_sample.txt").write_text("\n".join(sample) + "\n")
    (args.out / "night_agreement_subset.txt").write_text("\n".join(agreement) + "\n")
    meta = {
        "split": SPLIT, "split_sha256": index["sha256"], "seed": seed,
        "sample_size": SAMPLE_SIZE, "agreement_size": AGREEMENT_SIZE,
        "strata": {k: {"population": len(strata[k]), "sampled": alloc[k],
                       "weight": len(strata[k]) / alloc[k] if alloc[k] else None}
                   for k in sorted(strata)},
        "sample_sha256": file_sha256(args.out / "night_audit_sample.txt"),
        "agreement_sha256": file_sha256(args.out / "night_agreement_subset.txt"),
    }
    (args.out / "sample_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for k, v in meta["strata"].items():
        print(f"{k:32} population {v['population']:5}  sampled {v['sampled']:4}")
    print(f"sample {len(sample)}, agreement {len(agreement)}, sha256 {meta['sample_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
