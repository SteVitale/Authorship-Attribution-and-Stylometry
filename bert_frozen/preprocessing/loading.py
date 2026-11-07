"""Read documents, select chunks of given documents, bundle document info."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from preprocessing.cleaning import remove_author_name, strip_gutenberg


def read_documents(cfg) -> pd.DataFrame:
    """Read the corpus: <data_dir>/<author>/<genre>_<id>.txt

    Returns one row per document, with the columns named in the config
    (text, author, doc_id, genre). With cfg.clean_text the Gutenberg header/footer
    is removed; with cfg.remove_author_name the author's own name too.
    """
    rows, missing, removed = [], [], {}
    for author_dir in sorted(Path(cfg.data_dir).iterdir()):
        if not author_dir.is_dir():
            continue
        for path in sorted(author_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if cfg.clean_text:
                text, has_start, has_end = strip_gutenberg(text)
                if not (has_start and has_end):
                    missing.append(path.stem)
            if cfg.remove_author_name:
                text, n = remove_author_name(text, author_dir.name)
                removed[author_dir.name] = removed.get(author_dir.name, 0) + n
            rows.append({
                cfg.doc_col: path.stem,                    # e.g. drama_PG1231
                cfg.label_col: author_dir.name,            # e.g. Shaw, Bernard
                cfg.genre_col: path.stem.split("_")[0],    # e.g. drama
                cfg.text_col: text,
            })
    if not rows:
        raise FileNotFoundError(f"No .txt files found in {cfg.data_dir}/<author>/")
    if removed:
        print("Author-name occurrences removed:",
              ", ".join(f"{a}: {n}" for a, n in removed.items()))
    if missing:
        print(f"WARNING: START/END marker not found in {len(missing)} file(s): {missing}")
    return pd.DataFrame(rows)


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


def center_by_genre(x: torch.Tensor, chunk_doc: torch.Tensor, doc_genres: torch.Tensor):
    """Subtract from every chunk the mean embedding of its genre.

    Uses no author labels, so it is also valid on the test genre.
    """
    x = x.clone()
    g = doc_genres[chunk_doc]
    for k in g.unique():
        m = g == k
        x[m] -= x[m].mean(dim=0)
    return x
