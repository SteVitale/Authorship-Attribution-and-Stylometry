#!/usr/bin/env python
"""Collect the key CSVs of the four experiments in ONE folder, without ambiguity.

    python collect_results.py                       # default: bert/analysis/collected_results
    python collect_results.py --dest bert/analysis/run_2026-11-22 --force

What it does:
  * COPIES (never moves) the files; the sources are not touched.
  * Every file is renamed  <experiment>__<original name>, e.g. lora_from_frozen30__test_results.csv
  * Writes MANIFEST.csv: where each file comes from, its modification time, size and a short hash.
  * Warns if a test_results.csv is OLDER than the best_params.csv of the same experiment
    (= the assessment was not re-run after the last selection: the test results are stale).
  * If a file name is found in more than one place with DIFFERENT content, it copies all of them
    (path encoded in the name) and warns, instead of silently choosing one.

Collected per experiment:
  core   best_params.csv  search_results.csv  test_results.csv  test_mcnemar.csv
  split  svm_books_report.csv (frozen, 30%)  books_split_*.csv (LoRA)   -- optional, only if present
  --also "test_predictions_*.csv"  adds any other glob (repeatable)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

EXPERIMENTS = {
    "frozen100": "bert/frozen_outputs_books100",
    "frozen30": "bert/frozen_outputs_books30",
    "lora_from_frozen100": "bert/lora_outputs_from_frozen100",
    "lora_from_frozen30": "bert/lora_outputs_from_frozen30",
}
CORE = ("best_params.csv", "search_results.csv", "test_results.csv", "test_mcnemar.csv")
SPLIT = ("svm_books_report.csv", "books_split_*.csv")
IGNORED_DIRS = {"runs", "models", "smoke"}


def sha12(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def fmt(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def find(root: Path, pattern: str) -> list:
    return sorted(
        (p for p in root.rglob(pattern)
         if p.is_file() and not (set(p.relative_to(root).parts[:-1]) & IGNORED_DIRS)),
        key=lambda p: (len(p.relative_to(root).parts), str(p)),
    )


def pick(root: Path, pattern: str):
    """Return [(path, dest_suffix)] for one pattern; warns on conflicting duplicates."""
    found = find(root, pattern)
    if not found:
        return [], None
    # group by (file name, content hash): identical copies (e.g. search_results.csv at root and in
    # checkpoint/) collapse onto the shallowest one
    by_name: dict = {}
    for p in found:
        by_name.setdefault(p.name, {}).setdefault(sha12(p), []).append(p)
    out, warn = [], None
    for name, variants in by_name.items():
        if len(variants) == 1:
            out.append((next(iter(variants.values()))[0], name))
        else:
            warn = f"{name} found with DIFFERENT content in {len(variants)} places: copying all"
            for paths in variants.values():
                p = paths[0]
                out.append((p, "--".join(p.relative_to(root).parts)))
    return out, warn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="bert/analysis/collected_results")
    ap.add_argument("--exp", action="append", default=[], metavar="NAME=PATH",
                    help="add/override an experiment folder (repeatable)")
    ap.add_argument("--also", action="append", default=[], metavar="GLOB", help="extra file pattern (repeatable)")
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty destination")
    args = ap.parse_args()

    experiments = dict(EXPERIMENTS)
    for item in args.exp:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--exp expects NAME=PATH, got '{item}'")
        experiments[name] = path

    dest = Path(args.dest)
    if dest.exists() and any(dest.iterdir()):
        if not args.force:
            print(f"{dest} is not empty. Use --force to overwrite or choose another --dest.", file=sys.stderr)
            return 1
        for f in dest.glob("*.csv"):
            f.unlink()
    dest.mkdir(parents=True, exist_ok=True)

    manifest, problems = [], []
    for exp, folder in experiments.items():
        root = Path(folder)
        print(f"\n== {exp}  ({root})")
        if not root.is_dir():
            print("   !! folder not found")
            problems.append(f"{exp}: folder not found ({root})")
            continue
        mtimes = {}
        for kind, patterns in (("core", CORE), ("split", SPLIT), ("extra", tuple(args.also))):
            for pattern in patterns:
                items, warn = pick(root, pattern)
                if warn:
                    print(f"   !! {warn}")
                    problems.append(f"{exp}: {warn}")
                if not items:
                    if kind == "core":
                        print(f"   !! MISSING {pattern}")
                        problems.append(f"{exp}: missing {pattern}")
                    continue
                for src, suffix in items:
                    target = dest / f"{exp}__{suffix}"
                    shutil.copy2(src, target)
                    st = src.stat()
                    mtimes[src.name] = st.st_mtime
                    manifest.append({"experiment": exp, "kind": kind, "file": target.name,
                                     "source": str(src), "mtime": fmt(st.st_mtime),
                                     "size_bytes": st.st_size, "sha256_12": sha12(src)})
                    print(f"   ok  {target.name:<58} {fmt(st.st_mtime)}")
        if "test_results.csv" in mtimes and "best_params.csv" in mtimes \
                and mtimes["test_results.csv"] < mtimes["best_params.csv"]:
            msg = (f"{exp}: test_results.csv ({fmt(mtimes['test_results.csv'])}) is OLDER than "
                   f"best_params.csv ({fmt(mtimes['best_params.csv'])}) -> STALE test results?")
            print(f"   !! {msg}")
            problems.append(msg)

    with open(dest / "MANIFEST.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["experiment", "kind", "file", "source", "mtime", "size_bytes", "sha256_12"])
        w.writeheader()
        w.writerows(manifest)

    print(f"\n{len(manifest)} files copied to {dest} (see MANIFEST.csv)")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("No problems found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())