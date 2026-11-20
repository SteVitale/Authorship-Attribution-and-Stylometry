"""Load the PRE-MASKED datasets: <masked_root>/{none,ner,content}/.

The texts are already cleaned (Gutenberg boilerplate, author name) and masked, so they are read as they are.
Result: a DataFrame with one row per document and columns
    doc_id, split, author, genre, text
"""
import re
from pathlib import Path

import pandas as pd

from bert.src.config.config import MASK_MODES

REQUIRED_COLUMNS = ("split", "author", "genre", "gutenberg_id")


def safe_author_directory(author) -> str:
    """Same rule used by the dataset script to turn an author name into a folder name."""
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def list_documents(cfg, mask_mode: str, verbose: bool = True) -> pd.DataFrame:
    """Documents of <masked_root>/<mask_mode>/ described by its manifest, WITHOUT reading the texts.

    Expected layout:
        <masked_root>/<mask_mode>/dataset_manifest.csv        columns: split, author, genre, gutenberg_id, [status]
        <masked_root>/<mask_mode>/<split>/<author>/<id>.txt   split is "train", "validation" or "test"

    The manifest is the only place where the genre of a document is stored.
    Rows with status "failed" and rows whose file does not exist are skipped (with a warning).
    Columns: doc_id, split, author, genre, path
    """
    if mask_mode not in MASK_MODES:
        raise ValueError(f"mask_mode must be one of {MASK_MODES}, got '{mask_mode}'")
    root = Path(cfg.masked_root) / mask_mode
    manifest_path = root / "dataset_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path, dtype={"gutenberg_id": str}, encoding="utf-8-sig")
    absent = [c for c in REQUIRED_COLUMNS if c not in manifest.columns]
    if absent:
        raise ValueError(f"{manifest_path} lacks the columns {absent}; found {list(manifest.columns)}")
    if "status" in manifest.columns:
        manifest = manifest[manifest["status"] != "failed"]
    if manifest[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{manifest_path} has empty values in {REQUIRED_COLUMNS}")

    rows, missing = [], []
    for r in manifest.itertuples(index=False):
        path = root / r.split / safe_author_directory(r.author) / f"{r.gutenberg_id}.txt"
        if not path.exists():
            missing.append(str(path))
            continue
        rows.append({"doc_id": f"PG{r.gutenberg_id}", "split": r.split, "author": r.author,
                     "genre": r.genre, "path": path})
    if missing and verbose:
        print(f"WARNING: {len(missing)} file(s) listed in {mask_mode}/{manifest_path.name} are missing, "
              f"e.g. {missing[0]}")
    if not rows:
        raise FileNotFoundError(f"No documents found in {root}")

    df = pd.DataFrame(rows).sort_values(["split", "author", "doc_id"]).reset_index(drop=True)
    if df.doc_id.duplicated().any():
        raise ValueError(f"{root}: duplicated gutenberg_id, e.g. {df.doc_id[df.doc_id.duplicated()].iloc[0]}")
    return df


def read_documents(cfg, mask_mode: str = "none") -> pd.DataFrame:
    """Read all documents of <masked_root>/<mask_mode>/ (TR + VL + TS together).

    Columns: doc_id, split, author, genre, text
    """
    df = list_documents(cfg, mask_mode)
    paths = df.pop("path")
    df["text"] = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    return df


def check_consistency(cfg, modes=None) -> None:
    """The mask modes must contain EXACTLY the same documents, splits, authors and genres.

    Otherwise the comparison between conditions (confusion matrices, McNemar, which match
    documents by doc_id) would not compare like with like. Only manifests and file existence
    are checked: no text is read.
    """
    modes = list(modes if modes is not None else cfg.grid["mask_mode"])
    columns = ["doc_id", "split", "author", "genre"]

    def as_set(mode):
        df = list_documents(cfg, mode, verbose=False)
        return set(map(tuple, df[columns].astype(str).to_numpy()))

    ref = as_set(modes[0])
    for mode in modes[1:]:
        cur = as_set(mode)
        if cur != ref:
            only_ref, only_cur = sorted(ref - cur), sorted(cur - ref)
            raise ValueError(
                f"'{modes[0]}' and '{mode}' do not contain the same documents/splits/authors/genres: "
                f"{len(only_ref)} only in '{modes[0]}' (e.g. {only_ref[:1]}), "
                f"{len(only_cur)} only in '{mode}' (e.g. {only_cur[:1]}).")
    print(f"Consistency check OK: {len(ref)} documents, identical in {modes}.")
