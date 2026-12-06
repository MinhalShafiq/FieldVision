"""The only way FieldVision code should read a split manifest.

Rules enforced here:

* Every manifest is checked against the SHA-256 recorded in `splits/index.json`.
* A sealed split (night_sealed, rain_sealed, snow_sealed, ...) can only be loaded
  with `final_eval=True`, which scripts expose as a `--final-eval` flag.
* A sealed split can be opened for final evaluation exactly once, across all
  processes. Each opening is appended to `splits/final_eval_log.jsonl` with the
  git commit and time, and that log is committed with the results.
* Final evaluation refuses to run from a git tree with uncommitted changes, so
  the recorded commit is the code that produced the number.

Reviewing sealed *labels* without running any model (the prediction-blind
audit) does not go through this module and is allowed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
from pathlib import Path

from fieldvision.data.splits import INDEX_NAME, file_sha256

LOG_NAME = "final_eval_log.jsonl"

# Splits already opened for final evaluation by this process: allows one
# evaluation script to read the same sealed split more than once.
_opened_this_process: set[str] = set()


class SealedSplitError(RuntimeError):
    pass


def add_final_eval_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="open sealed splits for the single, final evaluation (logged, one use only)",
    )


def _git_state(repo: Path) -> tuple[str, bool]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    commit = run("git", "rev-parse", "HEAD")
    dirty = bool(run("git", "status", "--porcelain", "--untracked-files=no"))
    return commit, dirty


def _previous_uses(log_path: Path, name: str) -> list[dict]:
    if not log_path.exists():
        return []
    entries = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    return [e for e in entries if e["split"] == name]


def load_split(
    name: str,
    splits_dir: Path = Path("splits"),
    *,
    final_eval: bool = False,
    purpose: str = "",
    require_clean_git: bool = True,
) -> list[str]:
    """Return the image names of one split, enforcing hashes and the sealing rules."""
    splits_dir = Path(splits_dir)
    index = json.loads((splits_dir / INDEX_NAME).read_text())
    if name not in index["splits"]:
        raise KeyError(f"unknown split {name!r}; known: {sorted(index['splits'])}")
    meta = index["splits"][name]
    path = splits_dir / f"{name}.txt"
    if file_sha256(path) != meta["sha256"]:
        raise SealedSplitError(f"manifest {path} does not match its recorded hash")

    if meta["sealed"]:
        if not final_eval:
            raise SealedSplitError(
                f"{name} is sealed. It can only be opened by the final evaluation "
                "with --final-eval, once."
            )
        if name not in _opened_this_process:
            log_path = splits_dir / LOG_NAME
            previous = _previous_uses(log_path, name)
            if previous:
                raise SealedSplitError(
                    f"{name} was already opened for final evaluation at "
                    f"{previous[0]['time']} (commit {previous[0]['commit']}). "
                    "Sealed splits are single use."
                )
            commit, dirty = ("unknown", False)
            if require_clean_git:
                commit, dirty = _git_state(splits_dir.resolve().parent)
                if dirty:
                    raise SealedSplitError(
                        "refusing final evaluation with uncommitted changes; commit first "
                        "so the recorded commit is the code that produced the result"
                    )
            record = {
                "split": name,
                "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "commit": commit,
                "purpose": purpose,
            }
            with open(log_path, "a") as fh:
                fh.write(json.dumps(record) + "\n")
            _opened_this_process.add(name)

    return path.read_text().splitlines()
