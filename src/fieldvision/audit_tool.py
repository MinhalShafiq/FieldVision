"""Prediction-blind label-audit page (D-021, D-022; PREREGISTRATION.md section 9).

    python -m fieldvision.audit_tool --pass 1          # the 1,000-image audit
    python -m fieldvision.audit_tool --pass 2          # the 100-image re-audit, >= 7 days later

then open http://127.0.0.1:8765 in a browser on the same machine.

Shows each sampled night_sealed image with its ORIGINAL BDD100K labels only. This
module reads label JSON and image files and nothing else: it has no code path that
could load detector outputs, which is how the audit stays prediction-blind.

Each finished image is saved as audit/pass<N>/<image>.json:

    boxes    one entry per original box of the 6 classes, with a verdict:
             ok | spurious | wrong_class | misplaced  (person boxes),
             ok | wrong_class                         (other classes: "is actually a person")
             plus new_category / new_box where the verdict needs them
    missing  person boxes that should exist but don't: category and box

Pass 2 shows nothing from pass 1, and refuses to start until 7 days after the
last pass-1 save.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from fieldvision.data.splits import file_sha256
from fieldvision.data.yolo_export import IMAGE_H, IMAGE_W, LEGACY_NAMES, load_classes

PERSON = {"pedestrian", "rider"}
VERDICTS_PERSON = {"ok", "spurious", "wrong_class", "misplaced"}
VERDICTS_OTHER = {"ok", "wrong_class"}
WAIT_DAYS = 7
PAGE = Path(__file__).with_name("audit_page.html")


def load_items(data: Path, names: set[str], splits_config: Path, classes: set[str]) -> dict:
    """Original boxes (6 classes) and image path for each sampled name."""
    bdd = data / "bdd100k"
    items = {}
    for rel in yaml.safe_load(splits_config.read_text())["label_files"]:
        pool = "val" if "val" in Path(rel).name else "train"
        for entry in json.loads((data / rel).read_text()):
            if entry["name"] not in names:
                continue
            boxes = []
            for i, label in enumerate(entry.get("labels") or []):
                b = label.get("box2d")
                category = LEGACY_NAMES.get(label["category"], label["category"])
                if b is None or category not in classes:
                    continue
                boxes.append({"id": i, "category": category, "person": category in PERSON,
                              "box": [round(b["x1"], 1), round(b["y1"], 1),
                                      round(b["x2"], 1), round(b["y2"], 1)]})
            items[entry["name"]] = {"path": bdd / "images" / "100k" / pool / entry["name"],
                                    "boxes": boxes}
    missing = names - items.keys()
    if missing:
        raise SystemExit(f"{len(missing)} sampled images not found in the label files")
    return items


def _valid_box(b) -> bool:
    return (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
            and 0 <= b[0] < b[2] <= IMAGE_W and 0 <= b[1] < b[3] <= IMAGE_H)


def validate(record: dict, item: dict) -> str | None:
    """Return an error message, or None if the record is complete and consistent."""
    originals = {b["id"]: b for b in item["boxes"]}
    seen = set()
    for v in record.get("boxes", []):
        orig = originals.get(v.get("id"))
        if orig is None or v["id"] in seen:
            return f"unknown or repeated box id {v.get('id')}"
        seen.add(v["id"])
        allowed = VERDICTS_PERSON if orig["person"] else VERDICTS_OTHER
        if v.get("verdict") not in allowed:
            return f"box {v['id']}: verdict {v.get('verdict')!r} not allowed"
        if v["verdict"] == "wrong_class":
            new = v.get("new_category")
            if orig["person"] and (new == orig["category"] or not isinstance(new, str)):
                return f"box {v['id']}: wrong_class needs a different category"
            if not orig["person"] and new not in PERSON:
                return f"box {v['id']}: a non-person box can only be corrected to a person class"
        if v["verdict"] == "misplaced" and not _valid_box(v.get("new_box")):
            return f"box {v['id']}: misplaced needs a corrected box"
    if seen != originals.keys():
        return "every original box needs a verdict"
    for m in record.get("missing", []):
        if m.get("category") not in PERSON or not _valid_box(m.get("box")):
            return "missing boxes need a person category and a box inside the image"
    return None


class Audit:
    def __init__(self, root: Path, data: Path, pass_no: int):
        meta = json.loads((root / "audit" / "sample_meta.json").read_text())
        sample_file = root / "audit" / ("night_audit_sample.txt" if pass_no == 1
                                        else "night_agreement_subset.txt")
        key = "sample_sha256" if pass_no == 1 else "agreement_sha256"
        if file_sha256(sample_file) != meta[key]:
            raise SystemExit(f"{sample_file} does not match the hash in sample_meta.json")
        self.names = sample_file.read_text().split()
        self.out = root / "audit" / f"pass{pass_no}"
        self.pass_no = pass_no
        if pass_no == 2:
            self._check_wait(root / "audit" / "pass1")
        self.out.mkdir(parents=True, exist_ok=True)
        classes = set(load_classes(root / "configs" / "classes.yaml"))
        self.items = load_items(data, set(self.names), root / "configs" / "splits.yaml", classes)

    def _check_wait(self, pass1: Path) -> None:
        records = list(pass1.glob("*.json")) if pass1.exists() else []
        if len(records) < 1000:
            raise SystemExit(f"pass 1 has {len(records)} of 1000 images; finish it first")
        last = max(json.loads(p.read_text())["saved_at_unix"] for p in records)
        ready = last + WAIT_DAYS * 86400
        if time.time() < ready:
            raise SystemExit("pass 2 opens on "
                             f"{datetime.fromtimestamp(ready).strftime('%Y-%m-%d %H:%M')}"
                             f" ({WAIT_DAYS} days after the last pass-1 save)")

    def done(self) -> list[str]:
        return sorted(p.stem for p in self.out.glob("*.json"))

    def record(self, name: str) -> dict | None:
        path = self.out / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def save(self, record: dict) -> str | None:
        name = record.get("image")
        if name not in self.items:
            return "unknown image"
        error = validate(record, self.items[name])
        if error:
            return error
        record = {"image": name, "pass": self.pass_no, "boxes": record["boxes"],
                  "missing": record.get("missing", []), "notes": str(record.get("notes", ""))[:2000],
                  "seconds_on_image": float(record.get("seconds_on_image", 0)),
                  "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "saved_at_unix": time.time()}
        tmp = self.out / f".{name}.json.tmp"
        tmp.write_text(json.dumps(record, indent=1) + "\n")
        os.replace(tmp, self.out / f"{name}.json")
        return None


def make_handler(audit: Audit):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, status, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status=HTTPStatus.OK):
            self._send(status, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json({"pass": audit.pass_no, "names": audit.names, "done": audit.done()})
            elif url.path == "/api/item":
                name = q.get("name", [""])[0]
                if name not in audit.items:
                    return self._json({"error": "unknown image"}, HTTPStatus.NOT_FOUND)
                self._json({"name": name, "boxes": audit.items[name]["boxes"],
                            "record": audit.record(name), "width": IMAGE_W, "height": IMAGE_H})
            elif url.path == "/img":
                name = q.get("name", [""])[0]
                if name not in audit.items:
                    return self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
                self._send(HTTPStatus.OK, audit.items[name]["path"].read_bytes(), "image/jpeg")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
            try:
                record = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "bad JSON"}, HTTPStatus.BAD_REQUEST)
            error = audit.save(record)
            if error:
                return self._json({"error": error}, HTTPStatus.BAD_REQUEST)
            self._json({"ok": True, "done": len(audit.done())})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pass", dest="pass_no", type=int, choices=(1, 2), required=True)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("FV_DATA", "data")))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    audit = Audit(args.root.resolve(), args.data.resolve(), args.pass_no)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(audit))
    print(f"Audit pass {args.pass_no}: {len(audit.done())} of {len(audit.names)} images done.")
    print(f"Open http://127.0.0.1:{args.port} in a browser on this machine. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
