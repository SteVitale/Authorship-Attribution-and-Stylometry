#!/usr/bin/env python
"""Verify that a folder made by collect_results.py is a faithful, correctly-sourced copy.

    python verify_collection.py --dest bert/analysis/run_2026-11-22

It does NOT trust MANIFEST.csv blindly. For every collected file it checks, independently:

  FAIL (exit code 1)
    1. the source file still exists and the copy exists
    2. SHA-256 of source == SHA-256 of copy (full hash, byte-identical)
    3. the copy still matches the hash recorded at collection time (not edited afterwards)
    4. the source lies INSIDE the folder of the experiment it is labelled with (wrong-directory check),
       and not in runs/, models/ or smoke/
    5. the copy's name is  <experiment>__<source name>  (or the path-encoded form)
    6. the same source file is not used for two different experiments
    7. no stray file in the destination that the manifest does not list; no listed file missing
    8. every experiment has all four core files (best_params, search_results, test_results, test_mcnemar)

  WARN (printed, exit code 0 unless --strict)
    - source modified since collection (even if the content is still identical)
    - the source is not the canonical location (e.g. a duplicate was chosen)
    - two experiments have the byte-identical file of the same kind (copied from the same place?)
    - content does not look like its experiment (LoRA best_params must have `lora_val_chunk_f1`,
      frozen ones must not)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
CANONICAL = {"best_params.csv": "checkpoint/best_params.csv"}   # everything else lives in the folder root
IGNORED_DIRS = {"runs", "models", "smoke"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fmt(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def header(p: Path) -> list:
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return next(csv.reader(fh), [])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="bert/analysis/collected_results")
    ap.add_argument("--exp", action="append", default=[], metavar="NAME=PATH",
                    help="add/override an experiment folder (same syntax as collect_results.py)")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    args = ap.parse_args()

    experiments = dict(EXPERIMENTS)
    for item in args.exp:
        name, _, path = item.partition("=")
        if not path:
            ap.error(f"--exp expects NAME=PATH, got '{item}'")
        experiments[name] = path

    dest = Path(args.dest)
    manifest_path = dest / "MANIFEST.csv"
    if not manifest_path.exists():
        print(f"MANIFEST.csv not found in {dest}", file=sys.stderr)
        return 1
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    roots = {e: Path(p).resolve() for e, p in experiments.items()}

    fails, warns = [], []
    n_ok = 0
    src_owner: dict = {}      # resolved source -> experiment
    by_kind: dict = {}        # (file suffix) -> {sha: [experiments]}

    for r in rows:
        exp, fname, src, copy = r["experiment"], r["file"], Path(r["source"]), dest / r["file"]
        problems = []
        tag = f"{exp} / {fname}"

        if exp not in roots:
            fails.append(f"{tag}: experiment '{exp}' is not a known experiment")
            continue
        if not src.is_file():
            fails.append(f"{tag}: source missing ({src})")
            continue
        if not copy.is_file():
            fails.append(f"{tag}: copy missing")
            continue

        # 2-3. byte identity, and unchanged since collection
        h_src, h_copy = sha256(src), sha256(copy)
        if h_src != h_copy:
            problems.append(f"content differs from source ({src.stat().st_size} B vs {copy.stat().st_size} B)")
        if not h_copy.startswith(r["sha256_12"]):
            problems.append("copy no longer matches the hash recorded at collection time")

        # 4. wrong-directory check
        rsrc = src.resolve()
        try:
            rel = rsrc.relative_to(roots[exp])
        except ValueError:
            problems.append(f"source is OUTSIDE the folder of '{exp}' ({roots[exp]}): {rsrc}")
            rel = None
        if rel is not None:
            if set(rel.parts[:-1]) & IGNORED_DIRS:
                problems.append(f"source is in an ignored folder ({'/'.join(rel.parts[:-1])})")
            canon = CANONICAL.get(src.name, src.name)
            if rel.as_posix() != canon and (roots[exp] / canon).is_file():
                warns.append(f"{tag}: not the canonical location (used {rel.as_posix()}, but {canon} exists)")

        # 5. name consistency
        expected_names = {f"{exp}__{src.name}"}
        if rel is not None:
            expected_names.add(f"{exp}__" + "--".join(rel.parts))
        if fname not in expected_names:
            problems.append(f"copy name does not match source name {src.name}")

        # 6. same source for two experiments
        if rsrc in src_owner and src_owner[rsrc] != exp:
            problems.append(f"same source file also used for '{src_owner[rsrc]}'")
        src_owner.setdefault(rsrc, exp)

        # warnings
        if fmt(src.stat().st_mtime) != r["mtime"]:
            warns.append(f"{tag}: source modified since collection ({r['mtime']} -> {fmt(src.stat().st_mtime)})")
        kind = fname[len(exp) + 2:] if fname.startswith(exp + "__") else fname
        by_kind.setdefault(kind, {}).setdefault(h_copy, []).append(exp)
        if src.name == "best_params.csv":
            has = "lora_val_chunk_f1" in header(copy)
            if exp.startswith("lora") and not has:
                warns.append(f"{tag}: labelled LoRA but has no `lora_val_chunk_f1` column (frozen file?)")
            if exp.startswith("frozen") and has:
                warns.append(f"{tag}: labelled frozen but has `lora_val_chunk_f1` (LoRA file?)")

        if problems:
            fails.extend(f"{tag}: {p}" for p in problems)
        else:
            n_ok += 1

    # 7. orphans / listed
    listed = {r["file"] for r in rows}
    for f in sorted(dest.iterdir()):
        if f.is_file() and f.name != "MANIFEST.csv" and f.name not in listed:
            fails.append(f"{f.name}: file in the destination that is NOT in the manifest")

    # 8. completeness
    for exp in experiments:
        present = {r["file"][len(exp) + 2:] for r in rows if r["experiment"] == exp and r["file"].startswith(exp + "__")}
        for core in CORE:
            if core not in present:
                fails.append(f"{exp}: core file {core} not collected")

    # identical content across experiments
    for kind, groups in by_kind.items():
        for sha, exps in groups.items():
            if len(set(exps)) > 1:
                warns.append(f"{kind}: byte-identical in {sorted(set(exps))} (copied from the same place?)")

    print(f"Checked {len(rows)} files in {dest}: {n_ok} OK, {len(fails)} FAIL, {len(warns)} WARN\n")
    for exp in experiments:
        n = sum(r["experiment"] == exp for r in rows)
        bad = sum(f.startswith(exp + " ") or f.startswith(exp + ":") for f in fails)
        print(f"  {'OK  ' if not bad else 'FAIL'} {exp:<22} {n} files")
    if fails:
        print("\nFAILURES:")
        for f in fails:
            print(f"  x {f}")
    if warns:
        print("\nWARNINGS:")
        for w in warns:
            print(f"  ! {w}")
    if not fails and not warns:
        print("\nAll copies are byte-identical to their sources, and every source is in the right folder.")
    return 1 if fails or (args.strict and warns) else 0


if __name__ == "__main__":
    raise SystemExit(main())
