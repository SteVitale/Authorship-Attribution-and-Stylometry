"""Functions shared by train_bertaa.py, test_bertaa.py, and smoke_test_bertaa.py."""
from __future__ import annotations
import copy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Union
from sklearn.model_selection import train_test_split # [GEMINI] Added for self-contained book-level/chunk-level in-genre dataset splitting

BUNDLE_ROOT = Path(__file__).resolve().parent
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from search_space import LAYER_GROUPS, HEAD_SPACE, C_GRID # [NEW] research space shared with the frozen-BERT + SVM model

DATASET_PATH = Path("data/processed/dataset_chunks.csv") # legacy single dataset (kept as fallback, see load_dataset)
GENRES = ["fiction", "nonfiction", "drama"]

BERTAA_CFG = {
    "label_col": "target",
    "seed": 42,
    "max_length": 258, # [CHANGED] overwritten by get_cfg as chunk_size + 2 ([CLS] and [SEP])
    # [NEW] data-level and encoder-level parameters of the research space: each combination is ONE fine-tuning
    "space": {
        "mask_mode": "none",      # none | ner | content
        "strip_punct": False,     # only False in the research space
        "chunk_size": 256,        # tokens per chunk (256 or 510)
        "layer_group": "last",    # key of LAYER_GROUPS
    },
    "encoder": {
        "model_name": "bert-base-cased",
        "pooling": "mean",
        "layers": list(LAYER_GROUPS["last"]), # [CHANGED] replaces "output_layer": 9. Filled by get_cfg from space["layer_group"]
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
    },
    "train": {
        "batch_size": 8,
        "epochs": 2,
        "patience": 2,
        "lr_lora": 2e-4,
        "lr_head": 1e-3,
        "weight_decay": 0.01,
    },
    # parameters aligned with SVMHead.__init__ signature
    "svm": {
        "kernel": "linear",
        "C_grid": tuple(C_GRID),  # [CHANGED] was (0.01, 0.1, 1, 10, 100): now the research-space grid
        "class_weight": "balanced",
        "standardize": False,     # [NEW] no StandardScaler, like the research space (see SVMHead)
        "max_iter": 10000,
        "seed": 42,
    },
    "head_space": HEAD_SPACE,     # [NEW] center / scale_by_genre / l2_normalize grid, searched inside BertAAPipeline.fit
}


# [CHANGED] signature: 'output_layer' replaced by mask_mode, chunk_size, layer_group (None = keep the default in BERTAA_CFG["space"])
def get_cfg(smoke: bool = False, mask_mode: str = None, chunk_size: int = None, layer_group: str = None, kernel: str = None) -> dict:
    # use deepcopy to prevent in-place mutations on nested dicts ('encoder', 'train', 'svm') from altering the global BERTAA_CFG across multiple runs
    cfg = copy.deepcopy(BERTAA_CFG)
    # [NEW] research-space parameters
    if mask_mode is not None:
        cfg["space"]["mask_mode"] = mask_mode
    if chunk_size is not None:
        cfg["space"]["chunk_size"] = chunk_size
    if layer_group is not None:
        cfg["space"]["layer_group"] = layer_group
    space = cfg["space"]
    cfg["max_length"] = space["chunk_size"] + 2 # [NEW] chunk_size tokens + [CLS] + [SEP]: no truncation of the chunks
    if space["chunk_size"] > 256:
        cfg["train"]["batch_size"] = 8 # [NEW] 510-token chunks need a smaller batch to fit in memory
    cfg["encoder"]["layers"] = list(LAYER_GROUPS[space["layer_group"]]) # [NEW] layer_group -> list of layers to average
    if kernel is not None:
        cfg["svm"]["kernel"] = kernel
    # [CHANGED] smoke overrides now come last, so they win over the research-space values above
    if smoke:  # tiny configuration: only used to verify that everything runs
        cfg["max_length"] = 64
        cfg["encoder"]["layers"] = [1, 2] # [CHANGED] two layers (was output_layer=2): also exercises the layer-averaging code
        cfg["train"].update(batch_size=8, epochs=2, patience=1)
        cfg["svm"].update(C_grid=(0.1, 1, 10), max_iter=2000)
    return cfg


def run_name(base: str, cfg: dict) -> str:
    # [CHANGED] the name now identifies the whole encoder-level combination (was f"{base}_L{output_layer}_{kernel}")
    s = cfg["space"]
    return f"{base}_{s['mask_mode']}_c{s['chunk_size']}_{s['layer_group']}_{cfg['svm']['kernel']}"



def models_dir(smoke: bool, base_dir: str | Path = ".") -> Path:
    return Path(base_dir) / "models" / "bertaa_runs" / ("smoke" if smoke else "full")


def results_dir(smoke: bool, base_dir: str | Path = ".") -> Path:
    root = Path(base_dir) / "results"
    return root / "smoke" if smoke else root


# ---------- DATA ----------
def dataset_path(mask_mode: str, chunk_size: int, data_dir: str | Path = "data/processed") -> Path:
    """
    [NEW] One chunked dataset per (mask_mode, chunk_size). strip_punct is always False, so it is not part of the name.
    TODO: align the file naming with the colleague's dataset script.
    """
    return Path(data_dir) / f"dataset_chunks_{mask_mode}_{chunk_size}.csv"


# [FIX] books default 1 -> 2: with 1 book per author and genre, add_subsplit cannot split by book and falls back to chunks (leakage), which made the "LoRA and SVM books are disjoint" smoke check fail. Two fiction books give 1 book for LoRA and 1 for the SVM.
def subsample_smoke(df, n_authors=3, books=2, chunks=4, seed=42) -> pd.DataFrame:
    """Small subset: n_authors authors with >= `books` books in each genre."""
    rng = np.random.RandomState(seed)

    # build a matrix of [author x genre] counting distinct books ('doc_id'). unstack() pivots 'genre' into columns so we can check all genres simultaneously.
    n_books = df.groupby(["target", "genre"])["doc_id"].nunique().unstack()

    # keep only authors who have at least `books` documents in EVERY required genre
    ok = n_books[(n_books[GENRES] >= books).all(axis=1)].index.tolist()
    if len(ok) < n_authors:
        raise ValueError(f"Need {n_authors} authors with >= {books} books per genre, found {len(ok)}")

    sub = df[df["target"].isin(ok[:n_authors])]
    parts = []
    # stratified sampling: for each (author, genre) pair, randomly pick `books` documents and sample up to `chunks` text segments from each selected book
    for (_, _), gdf in sub.groupby(["target", "genre"]):
        for d in rng.permutation(gdf["doc_id"].unique())[:books]:
            ddf = gdf[gdf["doc_id"] == d]
            parts.append(ddf.sample(n=min(chunks, len(ddf)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


# [CHANGED] now loads the dataset variant of the requested (mask_mode, chunk_size)
def load_dataset(smoke: bool = False, mask_mode: str = "none", chunk_size: int = 256, data_dir: str | Path = "data/processed") -> pd.DataFrame:
    path = dataset_path(mask_mode, chunk_size, data_dir=data_dir)
    fallback_path = Path(data_dir) / "dataset_chunks.csv"
    if not path.exists():
        if mask_mode == "none" and fallback_path.exists(): # [NEW] fallback so the old single dataset still works for the unmasked variant
            print(f"[WARN] {path} not found: using the legacy {fallback_path} (assumed unmasked, chunk_size={chunk_size}). Check that it matches!")
            path = fallback_path
        elif mask_mode == "none" and DATASET_PATH.exists():
            print(f"[WARN] {path} not found: using the legacy {DATASET_PATH} (assumed unmasked, chunk_size={chunk_size}). Check that it matches!")
            path = DATASET_PATH
        else:
            raise FileNotFoundError(f"Dataset not found in {path}. Build the (mask_mode={mask_mode}, chunk_size={chunk_size}) variant first.")
    df = pd.read_csv(path).dropna(subset=["text"])
    return subsample_smoke(df) if smoke else df


def split_in_genre_dataset(
    genre_df: pd.DataFrame,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Performs a book-level (doc_id) train/val/test split per author within a single genre, falling back to chunk-level splitting when fewer than 3 books exist.
    """
    rng = np.random.RandomState(random_state)
    train_parts, val_parts, test_parts = [], [], []
    warnings = []

    for author_id, author_df in genre_df.groupby("target"):
        books = author_df["doc_id"].unique()
        n_books = len(books)

        if n_books >= 3:
            # book-level split to prevent intra-book leakage across train, validation, and test sets
            shuffled_books = rng.permutation(books)
            n_test = max(1, round(n_books * test_ratio))
            n_val = max(1, round(n_books * val_ratio))

            if n_test + n_val >= n_books:
                n_test, n_val = 1, 1

            test_books = set(shuffled_books[:n_test])
            val_books = set(shuffled_books[n_test : n_test + n_val])
            train_books = set(shuffled_books[n_test + n_val :])

            train_parts.append(author_df[author_df["doc_id"].isin(train_books)])
            val_parts.append(author_df[author_df["doc_id"].isin(val_books)])
            test_parts.append(author_df[author_df["doc_id"].isin(test_books)])
        else:
            warnings.append(
                f"Author {author_id}: only {n_books} books available -> fallback split on chunks."
            )
            tr, tmp = train_test_split(
                author_df,
                test_size=(val_ratio + test_ratio),
                random_state=random_state,
            )
            va, te = train_test_split(
                tmp,
                test_size=test_ratio / (val_ratio + test_ratio),
                random_state=random_state,
            )
            train_parts.append(tr)
            val_parts.append(va)
            test_parts.append(te)

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        warnings,
    )


def add_subsplit(train_df: pd.DataFrame, svm_ratio: float, seed: int = 42):
    """Splits each author's training books into 'encoder' (LoRA) and 'svm'.

    With svm_ratio <= 0, the column is not added: LoRA and SVMHead will use the same data (leakage).
    """
    notes = []
    if svm_ratio <= 0:
        return train_df.reset_index(drop=True), ["svm_ratio=0: LoRA and SVMHead use the same books (leakage)"]

    rng = np.random.RandomState(seed)
    df = train_df.reset_index(drop=True).copy()
    # default all rows to 'encoder', only a subset per author will be reassigned to 'svm'
    df["subsplit"] = "encoder"

    for author, adf in df.groupby("target"):
        books = adf["doc_id"].unique()
        if len(books) >= 2:
            # book-level split (prevents topic/style leakage between LoRA and SVM): clamp n_svm to [1, len(books) - 1] so neither split is left empty
            books = rng.permutation(books)
            n_svm = min(max(1, round(len(books) * svm_ratio)), len(books) - 1)
            df.loc[adf.index[adf["doc_id"].isin(set(books[:n_svm]))], "subsplit"] = "svm"
        else:
            # fallback when an author has only 1 book in training: split at the chunk level instead, accepting potential intra-book leakage
            idx = rng.permutation(adf.index.to_numpy())
            n_svm = min(max(1, int(len(idx) * svm_ratio)), len(idx) - 1)
            df.loc[idx[:n_svm], "subsplit"] = "svm"
            notes.append(f"Author {author}: only 1 training book -> subsplit on chunks (leakage)")
    return df, notes


def keep_known(df: pd.DataFrame, known: set, name: str) -> pd.DataFrame:
    # closed-set assumption: filter out validation/test chunks whose author was never seen in train
    mask = df["target"].isin(known)
    if not mask.all():
        print(f"[warning] {name}: discarded {int((~mask).sum())} chunks from authors absent in train")
    return df[mask]


def check_no_leakage(**splits) -> list[str]:
    """Returns shared books (doc_id) between pairs of splits. Empty list = no leakage."""
    names, problems = list(splits), []
    # pairwise upper-triangular comparison (i < j) across all named DataFrames to ensure no document ID ('doc_id') appears in more than one split
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = set(splits[names[i]]["doc_id"]) & set(splits[names[j]]["doc_id"])
            if common:
                problems.append(f"{len(common)} common books between {names[i]} and {names[j]}")
    return problems


def format_eval_block(label: str, m: dict) -> str:
    s = f"--- {label} (chunk: {m['n_samples']}) ---MACRO ACCURACY (chunk): {m['macro_accuracy']:.4f}"
    if "book_macro_accuracy" in m:
        s += f"MACRO ACCURACY (book, {m['n_books']} books): {m['book_macro_accuracy']:.4f}"
    return s + "" + m["classification_report"] + ""
