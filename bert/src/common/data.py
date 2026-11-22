"""Read the PRE-MASKED datasets: <masked_root>/<folder of the mask mode>/...

The texts are already cleaned and masked: here they are only read. No dependency on Config or on the model.

    <masked_root>/<mask_mode>/dataset_manifest.csv          columns: split, author, genre, gutenberg_id, [status]
    <masked_root>/<mask_mode>/<split>/<author>/<id>.txt

Result: a DataFrame with one row per document and columns  doc_id, split, author, genre, text
"""
import re
from pathlib import Path

import pandas as pd

MASK_MODES = ("none", "ner", "content")
SPLITS = ("train", "validation", "test")

# The ONLY place where a mask_mode is tied to its folder on disk.
MASK_MODE_DIRS = {"none": "none", "ner": "ner", "content": "content"}

REQUIRED_COLUMNS = ("split", "author", "genre", "gutenberg_id")


def mask_mode_root(masked_root, mask_mode: str) -> Path:
    """Folder of the dataset masked with `mask_mode`."""
    if mask_mode not in MASK_MODE_DIRS:
        raise ValueError(f"mask_mode must be one of {MASK_MODES}, got '{mask_mode}'")
    return Path(masked_root) / MASK_MODE_DIRS[mask_mode]


def safe_author_directory(author) -> str:
    """Same rule as the script that built the dataset: author name -> folder name."""
    name = re.sub(r'[<>:"/\\|?*]', "_", str(author)).strip().rstrip(".")
    return name or "unknown_author"


def list_documents(masked_root, mask_mode: str, verbose: bool = True) -> pd.DataFrame:
    """Documents described by the manifest, WITHOUT reading the texts.

    Rows with status "failed" and rows whose file does not exist are skipped (with a warning).
    Columns: doc_id, split, author, genre, path
    """
    root = mask_mode_root(masked_root, mask_mode)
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
    bad_splits = set(manifest["split"]) - set(SPLITS)
    if bad_splits:
        raise ValueError(f"{manifest_path}: unknown split(s) {bad_splits}; allowed: {SPLITS}")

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


def read_documents(masked_root, mask_mode: str) -> pd.DataFrame:
    """All documents (TR + VL + TS) of a mask_mode. Columns: doc_id, split, author, genre, text."""
    df = list_documents(masked_root, mask_mode)
    paths = df.pop("path")
    df["text"] = [p.read_text(encoding="utf-8", errors="replace") for p in paths]
    return df


def check_consistency(masked_root, modes=MASK_MODES) -> None:
    """The mask modes must contain EXACTLY the same documents, splits, authors and genres.

    Otherwise comparisons between conditions (confusion matrices, McNemar by doc_id) would not
    compare like with like. Only manifests and file existence are checked, no text is read.
    """
    modes = list(modes)
    columns = ["doc_id", "split", "author", "genre"]

    def as_set(mode):
        df = list_documents(masked_root, mode, verbose=False)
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


def check_split_design(docs: pd.DataFrame) -> None:
    """Print the split x genre table and warn if the genre-shift design is violated."""
    print(f"\n{len(docs)} documents, {docs.author.nunique()} authors")
    print(pd.crosstab(docs.split, docs.genre))
    train_authors = set(docs.author[docs.split == "train"])
    for split in ("validation", "test"):
        unseen = set(docs.author[docs.split == split]) - train_authors
        if unseen:
            print(f"WARNING: {len(unseen)} author(s) of '{split}' have no training documents.")
    n_splits = docs.groupby("genre")["split"].nunique()
    shared = list(n_splits[n_splits > 1].index)
    if shared:
        print(f"WARNING: genre(s) {shared} appear in more than one split: the genre-shift design is "
              f"violated and per-genre centering would mix documents of different splits.")
