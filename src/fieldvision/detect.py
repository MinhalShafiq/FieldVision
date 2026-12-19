"""Run one trained detector on non-sealed splits and save every raw detection.

    python -m fieldvision.detect --weights runs/det/yolo11s_seed0/weights/last.pt \
        --splits det_dev night_dev rain_probe snow_probe --data $FV_DATA \
        --out outputs/detections/yolo11s_seed0_last

Writes, per split, <out>/<split>.npz with

    names       image names, in split order
    det_img     index into names, one entry per detection
    det_cls     class index (configs/classes.yaml order)
    det_conf    confidence
    det_box     x1 y1 x2 y2 in original image pixels (1280 x 720)
    gt_img, gt_cls, gt_box   the ground-truth boxes, same conventions

and <out>/meta.json (weights hash, versions, settings, git commit).

Detections are kept down to a very low confidence (0.001 by default), so every
later choice of threshold, failure definition or monitor feature is computed from
these files without running the model again.

Splits are read through fieldvision.sealed: this script cannot open a sealed split.
The single final evaluation has its own entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from fieldvision.data.yolo_export import IMAGE_H, IMAGE_W, LEGACY_NAMES, load_classes
from fieldvision.sealed import load_split


def ground_truth(entries: dict[str, dict], names: list[str],
                 class_index: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth boxes of the configured classes, clipped to the image, in pixels."""
    img, cls, box = [], [], []
    for i, name in enumerate(names):
        for label in entries[name].get("labels") or []:
            b = label.get("box2d")
            if b is None:
                continue
            category = LEGACY_NAMES.get(label["category"], label["category"])
            if category not in class_index:
                continue
            x1, y1 = max(0.0, b["x1"]), max(0.0, b["y1"])
            x2, y2 = min(float(IMAGE_W), b["x2"]), min(float(IMAGE_H), b["y2"])
            if x2 <= x1 or y2 <= y1:
                continue
            img.append(i)
            cls.append(class_index[category])
            box.append((x1, y1, x2, y2))
    return (np.asarray(img, dtype=np.int32), np.asarray(cls, dtype=np.int16),
            np.asarray(box, dtype=np.float32).reshape(-1, 4))


def load_entries(data_root: Path, splits_config: Path) -> tuple[dict[str, dict], dict[str, Path]]:
    bdd = data_root / "bdd100k"
    entries: dict[str, dict] = {}
    image_of: dict[str, Path] = {}
    for rel in yaml.safe_load(splits_config.read_text())["label_files"]:
        pool = "val" if "val" in Path(rel).name else "train"
        for entry in json.loads((data_root / rel).read_text()):
            entries[entry["name"]] = entry
            image_of[entry["name"]] = bdd / "images" / "100k" / pool / entry["name"]
    return entries, image_of


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0", help="CUDA device index; CPU is refused")
    parser.add_argument("--classes-config", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    args = parser.parse_args(argv)

    import torch
    import ultralytics
    from ultralytics import YOLO, RTDETR

    # Every result in this project comes from GPUs; a CPU run would differ in
    # precision (fp32 vs fp16) and is refused rather than silently mixed in.
    if args.device == "cpu" or not torch.cuda.is_available():
        raise SystemExit("fieldvision.detect runs on a GPU only (no CUDA device found or --device cpu)")

    classes = load_classes(args.classes_config)
    class_index = {c: i for i, c in enumerate(classes)}
    entries, image_of = load_entries(args.data.resolve(), args.splits_config)
    model = (RTDETR if "rtdetr" in args.weights.name or "rtdetr" in str(args.weights.parent.parent)
             else YOLO)(str(args.weights))
    if list(model.names.values()) != classes:
        raise SystemExit(f"model classes {list(model.names.values())} != configured {classes}")
    half = True

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "weights": str(args.weights), "weights_sha256": sha256(args.weights),
        "conf": args.conf, "imgsz": args.imgsz, "half": half, "device": args.device,
        "classes": classes, "git_commit": git_commit(),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "splits": {},
    }
    for split in args.splits:
        names = load_split(split, args.splits_dir)
        start = time.time()
        d_img, d_cls, d_conf, d_box = [], [], [], []
        for lo in range(0, len(names), args.batch):
            chunk = names[lo:lo + args.batch]
            results = model.predict([str(image_of[n]) for n in chunk], conf=args.conf,
                                    imgsz=args.imgsz, device=args.device, quantize="fp16",
                                    max_det=300, verbose=False)
            for j, r in enumerate(results):
                b = r.boxes
                n = len(b)
                d_img.append(np.full(n, lo + j, dtype=np.int32))
                d_cls.append(b.cls.cpu().numpy().astype(np.int16))
                d_conf.append(b.conf.cpu().numpy().astype(np.float32))
                d_box.append(b.xyxy.cpu().numpy().astype(np.float32))
        g_img, g_cls, g_box = ground_truth(entries, names, class_index)
        np.savez_compressed(
            args.out / f"{split}.npz", names=np.asarray(names),
            det_img=np.concatenate(d_img), det_cls=np.concatenate(d_cls),
            det_conf=np.concatenate(d_conf), det_box=np.concatenate(d_box).reshape(-1, 4),
            gt_img=g_img, gt_cls=g_cls, gt_box=g_box,
        )
        meta["splits"][split] = {"images": len(names), "seconds": round(time.time() - start, 1)}
        print(f"{split}: {len(names)} images, {sum(len(x) for x in d_img)} detections, "
              f"{len(g_img)} ground-truth boxes, {time.time() - start:.0f} s", flush=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
