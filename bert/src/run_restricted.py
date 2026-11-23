"""Run BertAA only on the encoder settings listed in a CSV (e.g. the frozen model's best_params.csv).

Zero changes to the repo: this wrapper sits next to run.py, replaces `LoraConfig.encoder_points`
with a filtered version, then calls run.main() unchanged.

    python run_restricted.py --from-frozen ../frozen_outputs/checkpoint/best_params.csv \
        --model lora --selection --seeds 42 43 44

Everything after --from-frozen <csv> is passed to run.py as usual.

The CSV must have the columns mask_mode, chunk_size, pooling, layer_group (best_params.csv has them).
Only the ENCODER part (one LoRA fine-tuning each) is restricted; the SVM-head grid
(center, scale_by_genre, l2_normalize, C) is still searched in full: it is cheap.

Safe by construction:
  * a tuple that is not in the grid raises an error (no silent skipping);
  * the seed of a LoRA run depends on its run_key, not on the grid order (BertAA._run_seed), so a
    restricted run reproduces exactly the same runs of the full grid;
  * finished runs on disk are resumed as usual (same fingerprint).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import run  # noqa: F401  (adds the repo root to sys.path, so `bert.src...` is importable)

ENCODER_KEYS = ("mask_mode", "chunk_size", "pooling", "layer_group")

EXPANDED_C_GRID = [1e-4, 1e-3, 3e-3, 0.01, 0.1, 1.0, 3.0, 10.0]

def _key(p) -> tuple:
    return (str(p["mask_mode"]), int(p["chunk_size"]), str(p["pooling"]), str(p["layer_group"]))


def load_allowlist(csv_path: str) -> set:
    df = pd.read_csv(csv_path, keep_default_na=False)
    absent = [c for c in ENCODER_KEYS if c not in df.columns]
    if absent:
        raise ValueError(f"{csv_path} lacks the columns {absent}; found {list(df.columns)}")
    allowed = {_key(r) for r in df[list(ENCODER_KEYS)].to_dict("records")}
    if not allowed:
        raise ValueError(f"{csv_path} is empty")
    return allowed

def restrict_encoder_points(allowed: set, output_dir: str | None = None) -> None:
    from bert.src.bert_lora.config import LoraConfig

    orig_post_init = LoraConfig.__post_init__

    def patched_post_init(self):
        orig_post_init(self)
        self.grid["C"] = list(EXPANDED_C_GRID)
        if output_dir is not None:
            self.output_dir = str(output_dir)

    LoraConfig.__post_init__ = patched_post_init

    original = LoraConfig.encoder_points

    def restricted(self):
        points = list(original(self))
        unknown = allowed - {_key(p) for p in points}
        if unknown:
            raise ValueError(f"allow-list entries not in the grid: {sorted(unknown)}")
        kept = [p for p in points if _key(p) in allowed]
        out = Path(self.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "encoder_allowlist.json").write_text(json.dumps([list(k) for k in sorted(allowed)], indent=2))
        yield from kept

    LoraConfig.encoder_points = restricted
    print(f"[run_restricted] BertAA restricted to {len(allowed)} encoder settings (C grid: {EXPANDED_C_GRID}):")
    for k in sorted(allowed):
        print("   ", dict(zip(ENCODER_KEYS, k)))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--from-frozen", required=True, metavar="CSV",
                        help="CSV with columns mask_mode, chunk_size, pooling, layer_group "
                             "(typically <frozen_outputs>/checkpoint/best_params.csv)")
    parser.add_argument("--output-dir", default=None,
                        help="Override LoraConfig.output_dir before calling run.main()")
    own, rest = parser.parse_known_args()
    restrict_encoder_points(load_allowlist(own.from_frozen), output_dir=own.output_dir)
    sys.argv = [sys.argv[0], *rest]
    run.main()


if __name__ == "__main__":
    main()