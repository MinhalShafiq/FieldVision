"""Failure-rate survey on non-sealed splits, to fix the pre-registered numbers.

    python scripts/failure_survey.py outputs/detections/yolo11s_seed0_last [more dirs] \
        --out outputs/failure_survey.md

For each detections directory (fieldvision.detect output) it reports:

* the confidence threshold that maximises person F1 on det_dev
* the share of failure frames per split, for a grid of minimum person-box areas
  and two confidence thresholds, with 95% Wilson intervals
* the failure frames each sealed set is expected to hold, from its size and the
  rate on the matching non-sealed split, and the recall interval that gives
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fieldvision.failures import PERSON, frame_failures, person_f1_threshold, wilson

AREAS = [0, 16 * 16, 24 * 24, 32 * 32, 48 * 48, 64 * 64]
SPLITS = ["det_dev", "night_dev", "rain_probe", "snow_probe"]
# sealed set -> (non-sealed split with the same predicate)
SEALED = {"night_sealed": "night_dev", "rain_sealed": "rain_probe", "snow_sealed": "snow_probe"}


def recall_half_width(n_fail: float, recall: float = 0.5) -> float:
    """Worst-case 95% half-width of a recall estimated on n_fail failure frames."""
    return 1.96 * np.sqrt(recall * (1 - recall) / max(n_fail, 1))


def survey(det_dir: Path, sealed_sizes: dict[str, int]) -> list[str]:
    data = {s: dict(np.load(det_dir / f"{s}.npz")) for s in SPLITS}
    meta = json.loads((det_dir / "meta.json").read_text())
    f1_t, curve = person_f1_threshold(data["det_dev"])
    out = [f"## {det_dir.name}", "",
           f"Weights `{meta['weights']}` (sha256 {meta['weights_sha256'][:12]}), "
           f"run on {meta['gpu']}, detections kept down to conf {meta['conf']}.", ""]

    out += ["### Confidence threshold (det_dev, persons, IoU 0.5)", "",
            "| Threshold | Precision | Recall | F1 |", "| ---: | ---: | ---: | ---: |"]
    for t in sorted({0.25, f1_t, 0.4, 0.5}):
        c = curve[min(curve, key=lambda k: abs(k - t))]
        mark = " **(best F1)**" if t == f1_t else ""
        out.append(f"| {t:.2f}{mark} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} |")
    out.append("")

    out += ["### Person boxes per split", "",
            "| Split | Images | With a person | Person boxes | Median area (px) | Share ≥ 32×32 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in SPLITS:
        z = data[s]
        gp = np.isin(z["gt_cls"], PERSON)
        b = z["gt_box"][gp]
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        out.append(f"| {s} | {len(z['names'])} | {len(np.unique(z['gt_img'][gp]))} | {gp.sum()} "
                   f"| {np.median(area):.0f} | {np.mean(area >= 1024):.0%} |")
    out.append("")

    rates: dict[tuple, tuple[int, int]] = {}
    for conf in sorted({0.25, f1_t}):
        out += [f"### Share of failure frames at conf {conf:.2f}", "",
                "| Min person area | " + " | ".join(SPLITS) + " |",
                "| --- |" + " ---: |" * len(SPLITS)]
        for area in AREAS:
            cells = []
            for s in SPLITS:
                f = frame_failures(data[s], conf, area)
                k, n = int(f.sum()), len(f)
                rates[(conf, area, s)] = (k, n)
                lo, hi = wilson(k, n)
                cells.append(f"{k / n:.1%} ({lo:.0%}–{hi:.0%})")
            side = int(round(area ** 0.5))
            out.append(f"| {'any' if area == 0 else f'{side}×{side} = {area}'} | " + " | ".join(cells) + " |")
        out.append("")

    out += ["### Expected failure frames in the sealed sets", "",
            "Expected count = sealed size × rate on the matching non-sealed split "
            "(95% Wilson range). Recall ± is the worst-case 95% half-width at that count; "
            "the plan's target is at least 300 failure frames (about ±5.7 points).", "",
            "| Conf | Min area | " + " | ".join(f"{k} ({v})" for k, v in sealed_sizes.items()) + " |",
            "| ---: | ---: |" + " ---: |" * len(sealed_sizes)]
    for conf in sorted({0.25, f1_t}):
        for area in AREAS:
            cells = []
            for sealed, size in sealed_sizes.items():
                k, n = rates[(conf, area, SEALED[sealed])]
                lo, hi = wilson(k, n)
                exp = size * k / n
                cells.append(f"{exp:.0f} ({size * lo:.0f}–{size * hi:.0f}), ±{100 * recall_half_width(exp):.1f}")
            out.append(f"| {conf:.2f} | {area} | " + " | ".join(cells) + " |")
    out.append("")

    agn = frame_failures(data["night_dev"], f1_t, 1024)
    awr = frame_failures(data["night_dev"], f1_t, 1024, class_aware=True)
    out += ["### Class-aware matching (night_dev, best-F1 conf, area ≥ 1024)", "",
            f"Person-agnostic (a rider detection may find a pedestrian): {agn.mean():.1%} failure frames. "
            f"Class-aware: {awr.mean():.1%}.", ""]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.splits_dir / "index.json").read_text())["splits"]
    sizes = {k: index[k]["count"] for k in SEALED}
    lines = ["# Failure survey (non-sealed splits only)", ""]
    for d in args.dirs:
        lines += survey(d, sizes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(args.out.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
