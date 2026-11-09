"""Read documents, apply per-(author, genre) cap, run cached spaCy masking, bundle document info."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import pandas as pd
import torch

from preprocessing.cleaning import mask_corpus_spacy, remove_author_name, strip_gutenberg


def _load_download_priority(data_dir: Path) -> dict:
    """If clean_docs_<era>_victorian.csv exists next to data_dir, map doc_id -> downloads."""
    era_key = "early" if "early" in data_dir.name.lower() else "late"
    csv_path = data_dir.parent / f"clean_docs_{era_key}_victorian.csv"
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path)
        priority = {}
        for _, r in df.iterrows():
            doc_id = str(r["id"])
            if not doc_id.startswith("PG"):
                doc_id = f"PG{doc_id}"
            key = f"{r['genre']}_{doc_id}"
            priority[key] = float(r.get("downloads", 0.0))
        return priority
    except Exception:
        return {}


def read_documents(cfg) -> pd.DataFrame:
    """Read the corpus: <data_dir>/<author>/<genre>_<id>.txt

    Applies:
      1. Optional cap `cfg.max_docs_per_genre` per (author, genre) pair (prioritizing top downloads).
      2. Gutenberg header/footer removal (`cfg.clean_text`).
      3. Author's own name removal (`cfg.remove_author_name`).
      4. Optional spaCy Content Masking (`cfg.mask_content`), cached on disk so spaCy runs only once.
    """
    data_path = Path(cfg.data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    dl_priority = _load_download_priority(data_path)
    candidate_files = []

    for author_dir in sorted(data_path.iterdir()):
        if not author_dir.is_dir():
            continue
        for path in sorted(author_dir.glob("*.txt")):
            stem = path.stem                              # e.g. fiction_PG1029
            genre = stem.split("_")[0]                    # e.g. fiction
            dl = dl_priority.get(stem, 0.0)
            candidate_files.append({
                "path": path,
                "doc_id": stem,
                "author": author_dir.name,
                "genre": genre,
                "downloads": dl,
            })

    if not candidate_files:
        raise FileNotFoundError(f"No .txt files found in {cfg.data_dir}/<author>/")

    files_df = pd.DataFrame(candidate_files)
    total_before_cap = len(files_df)

    # Apply deterministic cap per (author, genre)
    if cfg.max_docs_per_genre is not None and cfg.max_docs_per_genre > 0:
        files_df = files_df.sort_values(
            ["author", "genre", "downloads", "doc_id"],
            ascending=[True, True, False, True],
        )
        files_df = (
            files_df.groupby(["author", "genre"], as_index=False, sort=False)
            .head(cfg.max_docs_per_genre)
            .sort_values(["author", "genre", "doc_id"])
            .reset_index(drop=True)
        )
        print(f"Applied cap max_docs_per_genre={cfg.max_docs_per_genre}: "
              f"{total_before_cap} -> {len(files_df)} documents kept.")

    rows, missing, removed = [], [], {}
    for _, item in files_df.iterrows():
        path = item["path"]
        author_name = item["author"]
        text = path.read_text(encoding="utf-8", errors="replace")

        if cfg.clean_text:
            text, has_start, has_end = strip_gutenberg(text)
            if not (has_start and has_end):
                missing.append(item["doc_id"])

        if cfg.remove_author_name:
            text, n = remove_author_name(text, author_name)
            removed[author_name] = removed.get(author_name, 0) + n

        rows.append({
            cfg.doc_col: item["doc_id"],
            cfg.label_col: author_name,
            cfg.genre_col: item["genre"],
            cfg.text_col: text,
        })

    if removed:
        print("Author-name occurrences removed:",
              ", ".join(f"{a}: {n}" for a, n in removed.items()))
    if missing:
        print(f"WARNING: START/END marker not found in {len(missing)} file(s): {missing}")

    df = pd.DataFrame(rows)

    # Optional spaCy Content Masking (cached in cfg.cache_dir to avoid re-running spaCy)
    if cfg.mask_content:
        cache_dir = Path(cfg.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.md5()
        for d_id, txt in zip(df[cfg.doc_col], df[cfg.text_col]):
            h.update(f"{d_id}:{len(txt)}|".encode())
        spacy_cache_file = cache_dir / f"spacy_masked_{data_path.name}_cap{cfg.max_docs_per_genre}_{h.hexdigest()[:8]}.pkl"

        if spacy_cache_file.exists():
            print(f"[spaCy] Loaded cached masked texts from: {spacy_cache_file}")
            df = pd.read_pickle(spacy_cache_file)
        else:
            masked_texts, total_masked = mask_corpus_spacy(df[cfg.text_col].tolist(), cfg.mask_token)
            df[cfg.text_col] = masked_texts
            df.to_pickle(spacy_cache_file)
            print(f"[spaCy] Total masked spans: {total_masked:,} -> saved to {spacy_cache_file}")

    return df


@dataclass
class DocInfo:
    """Per-document labels, as tensors indexed by the document row."""
    labels: torch.Tensor    # author id
    genres: torch.Tensor    # genre id
    num_classes: int
    n_genres: int


def select_chunks(x: torch.Tensor, chunk_doc: torch.Tensor, info: DocInfo, doc_ids):
    """Keep only the chunks that belong to the given documents.

    Returns (embeddings, author ids, genre ids, document index) of those chunks.
    """
    mask = torch.isin(chunk_doc, torch.as_tensor(doc_ids))
    docs = chunk_doc[mask]
    return x[mask], info.labels[docs], info.genres[docs], docs


def center_by_genre(x: torch.Tensor, chunk_doc: torch.Tensor, doc_genres: torch.Tensor,
                    scale: bool = False):
    """Subtract from every chunk the mean embedding of its genre (and, if scale, divide by the
    standard deviation of its genre).

    Uses no author labels, so it is also valid on the target evaluation genre.
    """
    x = x.clone()
    g = doc_genres[chunk_doc]
    for k in g.unique():
        m = g == k
        xm = x[m] - x[m].mean(dim=0)
        if scale:
            xm = xm / xm.std(dim=0).clamp(min=1e-6)
        x[m] = xm
    return x