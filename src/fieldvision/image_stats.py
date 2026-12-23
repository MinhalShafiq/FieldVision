"""Grayscale brightness (mean, standard deviation) per image, for non-sealed splits.

    python -m fieldvision.image_stats --splits night_calib night_dev --data $FV_DATA \
        --out outputs/image_stats

Plain pixel statistics, no model: 8-bit grayscale (PIL "L"), full 1280x720 image.
Writes <out>/<split>.npz with `names` and `stats` (N x 2: mean, std).
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from fieldvision.detect import load_entries
from fieldvision.sealed import load_split


def gray_stats(path: str) -> tuple[float, float]:
    from PIL import Image

    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return float(g.mean()), float(g.std())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    args = parser.parse_args(argv)

    _, image_of = load_entries(args.data.resolve(), args.splits_config)
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for split in args.splits:
            names = load_split(split, args.splits_dir)
            stats = np.array(pool.map(gray_stats, [str(image_of[n]) for n in names], chunksize=64),
                             dtype=np.float32)
            np.savez_compressed(args.out / f"{split}.npz", names=np.asarray(names), stats=stats)
            print(f"{split}: {len(names)} images, mean brightness {stats[:, 0].mean():.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
