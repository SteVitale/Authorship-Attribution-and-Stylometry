import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from encoder_bert_embedding.src.bert_frozen.frozen_bert import FrozenBert, load_config, load_data

BERT_DIR = Path(__file__).resolve().parents[2]   # .../bert
REPO_ROOT = BERT_DIR.parent                      # .../Authorship-Attribution-and-Stylometry


def _diff_meta(stored_raw: str, expected_raw: str) -> str:
    """Identify which keys differ between stored and expected __meta__ JSON."""
    try:
        stored = json.loads(stored_raw)
        expected = json.loads(expected_raw)
    except Exception:
        return "unreadable JSON"
    diff_keys = [k for k in set(stored) | set(expected) if stored.get(k) != expected.get(k)]
    return f"diff keys: {sorted(diff_keys)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifica integrità e completezza di frozen_cache.")
    parser.add_argument("--masked-root", default=str(REPO_ROOT / "dataset/masked_dataset"))
    parser.add_argument("--cache-dir", default=str(BERT_DIR / "frozen_cache"))
    args = parser.parse_args()

    config = load_config(masked_root=args.masked_root, cache_dir=args.cache_dir)
    cache_dir = Path(config.cache_dir)
    if not cache_dir.exists():
        print(f"ERRORE: la cartella cache '{cache_dir}' non esiste.")
        sys.exit(1)

    print("=== 1. Caricamento configurazione e verifica dataset ===")
    data = load_data(config)
    model = FrozenBert(data, config)

    modes = config.grid["mask_mode"]
    chunk_sizes = [int(c) for c in config.grid["chunk_size"]]
    poolings = config.grid["pooling"]
    expected_lgs = list(config.layer_groups.keys())
    grid_lgs = config.grid["layer_group"]

    print(f"\nGrid mask_mode   : {modes}")
    print(f"Grid chunk_size  : {chunk_sizes}")
    print(f"Grid pooling     : {poolings}")
    print(f"Grid layer_group : {grid_lgs} (salvati in ogni .npz: {expected_lgs})")

    print("\n=== 2. Calcolo ground-truth chunk e metadati dal dataset ===")
    expected_chunks = {}
    for mode, cs in itertools.product(modes, chunk_sizes):
        docs = data[mode]
        chunks_df = model._get_chunks(mode, cs)
        doc_id_to_row = pd.Series(np.arange(len(docs)), index=docs["doc_id"]).to_dict()
        expected_chunks[(mode, cs)] = {
            "n_chunks": len(chunks_df),
            "chunk_doc": chunks_df["doc_id"].map(doc_id_to_row).to_numpy(),
            "genre": pd.factorize(chunks_df["genre"])[0],
        }

    expected_paths = set()
    all_ok = True

    print("\n=== 3. Controllo file metadati chunk (*__meta.npz) ===")
    meta_rows = []
    for mode, cs in itertools.product(modes, chunk_sizes):
        path = model._meta_cache_path(mode, cs)
        expected_paths.add(path.resolve())
        gt = expected_chunks[(mode, cs)]
        n_expected = gt["n_chunks"]

        if not path.exists():
            all_ok = False
            meta_rows.append({
                "mask_mode": mode,
                "chunk_size": cs,
                "file": path.name,
                "status": "MISSING",
                "n_chunks": f"expected {n_expected}",
                "size_kb": 0.0,
                "note": "File metadati non trovato su disco",
            })
            continue

        size_kb = path.stat().st_size / 1024
        notes = []
        status = "OK"
        n_found = "-"

        try:
            with np.load(path, allow_pickle=False) as npz:
                expected_header = model._expected_chunk_meta_header(mode, cs)
                if "__meta__" not in npz.files:
                    status = "INVALID"
                    notes.append("__meta__ assente")
                else:
                    stored_header = str(npz["__meta__"].item())
                    if stored_header != expected_header:
                        status = "STALE"
                        notes.append(_diff_meta(stored_header, expected_header))

                for key in ("chunk_doc", "genre"):
                    if key not in npz.files:
                        status = "INVALID"
                        notes.append(f"chiave mancante: {key}")
                        continue
                    arr = npz[key]
                    if arr.ndim != 1 or len(arr) != n_expected:
                        status = "INVALID"
                        notes.append(f"{key} len={len(arr)} != {n_expected}")
                    elif not np.array_equal(arr, gt[key]):
                        status = "STALE"
                        notes.append(f"{key} non combacia con i documenti attuali")

                if "chunk_doc" in npz.files:
                    n_found = len(npz["chunk_doc"])

        except Exception as exc:
            status = "CORRUPT"
            notes.append(repr(exc))

        if status != "OK":
            all_ok = False

        meta_rows.append({
            "mask_mode": mode,
            "chunk_size": cs,
            "file": path.name,
            "status": status,
            "n_chunks": n_found,
            "size_kb": round(size_kb, 1),
            "note": "; ".join(notes) if notes else "OK",
        })

    print(pd.DataFrame(meta_rows).to_string(index=False))

    print("\n=== 4. Controllo file embedding (*.npz: middle + last) ===")
    emb_rows = []
    for mode, cs, pooling in itertools.product(modes, chunk_sizes, poolings):
        path = model._cache_path(mode, cs, pooling)
        expected_paths.add(path.resolve())
        n_expected = expected_chunks[(mode, cs)]["n_chunks"]

        if not path.exists():
            all_ok = False
            emb_rows.append({
                "mask_mode": mode,
                "chunk_size": cs,
                "pooling": pooling,
                "file": path.name,
                "status": "MISSING",
                "layers": "-",
                "shape": f"expected ({n_expected}, ?)",
                "dtype": "-",
                "size_mb": 0.0,
                "note": "File non trovato su disco",
            })
            continue

        size_mb = path.stat().st_size / (1024 ** 2)
        notes = []
        status = "OK"

        try:
            with np.load(path, allow_pickle=False) as npz:
                expected_meta = model._expected_cache_meta(mode, cs, pooling)
                if "__meta__" not in npz.files:
                    status = "INVALID"
                    notes.append("__meta__ assente")
                else:
                    stored_meta = str(npz["__meta__"].item())
                    if stored_meta != expected_meta:
                        status = "STALE"
                        notes.append(_diff_meta(stored_meta, expected_meta))

                missing_lgs = [lg for lg in expected_lgs if lg not in npz.files]
                if missing_lgs:
                    status = "INVALID"
                    notes.append(f"layer mancanti: {missing_lgs}")

                shapes, dtypes = [], []
                for lg in expected_lgs:
                    if lg not in npz.files:
                        continue
                    mat = npz[lg]
                    shapes.append(f"{lg}:{tuple(mat.shape)}")
                    dtypes.append(str(mat.dtype))

                    if mat.ndim != 2 or mat.shape[0] != n_expected:
                        status = "INVALID"
                        notes.append(f"{lg} righe={mat.shape[0]} != {n_expected}")
                    if mat.dtype != np.float32:
                        status = "INVALID"
                        notes.append(f"{lg} dtype={mat.dtype} != float32")
                    if not np.isfinite(mat).all():
                        status = "INVALID"
                        notes.append(f"{lg} contiene NaN/Inf")
                    zero_rows = int((np.abs(mat).sum(axis=1) == 0).sum())
                    if zero_rows > 0:
                        status = "INVALID"
                        notes.append(f"{lg} ha {zero_rows} righe tutte a zero")

                layers_str = ",".join(k for k in npz.files if k != "__meta__")
                shape_str = " | ".join(shapes) if shapes else "-"
                dtype_str = ",".join(sorted(set(dtypes))) if dtypes else "-"

        except Exception as exc:
            status = "CORRUPT"
            layers_str, shape_str, dtype_str = "-", "-", "-"
            notes.append(repr(exc))

        if status != "OK":
            all_ok = False

        emb_rows.append({
            "mask_mode": mode,
            "chunk_size": cs,
            "pooling": pooling,
            "file": path.name,
            "status": status,
            "layers": layers_str,
            "shape": shape_str,
            "dtype": dtype_str,
            "size_mb": round(size_mb, 1),
            "note": "; ".join(notes) if notes else "OK",
        })

    print(pd.DataFrame(emb_rows).to_string(index=False))

    actual_files = sorted(cache_dir.glob("*.npz"))
    extra_files = [f.name for f in actual_files if f.resolve() not in expected_paths]
    tmp_files = [f.name for f in cache_dir.glob("*.tmp*")]

    total_expected = len(meta_rows) + len(emb_rows)
    total_valid = sum(r["status"] == "OK" for r in meta_rows) + sum(r["status"] == "OK" for r in emb_rows)
    total_gb = (sum(r["size_kb"] for r in meta_rows) / 1024 + sum(r["size_mb"] for r in emb_rows)) / 1024
    print(f"\nFile attesi: {total_expected} (6 meta + 12 embedding) | Validi (OK): {total_valid} | Spazio totale: {total_gb:.2f} GB")

    if tmp_files:
        all_ok = False
        print(f"ATTENZIONE: trovati file temporanei incompleti: {tmp_files}")
    if extra_files:
        print(f"NOTA: trovati {len(extra_files)} file .npz extra non richiesti dalla grid attuale: {extra_files}")

    if not all_ok:
        print("\nESITO: ALCUNE CACHE MANCANO O NON SONO VALIDE.")
        sys.exit(1)

    print("\nESITO: TUTTE LE 18 CACHE SONO PRESENTI, ALLINEATE E VALIDE AL 100%.")


if __name__ == "__main__":
    main()