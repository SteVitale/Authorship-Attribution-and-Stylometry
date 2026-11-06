"""Read documents, select chunks of given documents, build DataLoaders."""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def read_documents(cfg) -> pd.DataFrame:
    """Read the corpus: <data_dir>/<author>/<genre>_<id>.txt

    Returns one row per document, with the columns named in the config
    (text, author, doc_id, genre).
    """
    rows = []
    for author_dir in sorted(Path(cfg.data_dir).iterdir()):
        if not author_dir.is_dir():
            continue
        for path in sorted(author_dir.glob("*.txt")):
            rows.append({
                cfg.doc_col: path.stem,                    # e.g. drama_PG1231
                cfg.label_col: author_dir.name,            # e.g. Shaw, Bernard
                cfg.genre_col: path.stem.split("_")[0],    # e.g. drama
                cfg.text_col: path.read_text(encoding="utf-8", errors="replace"),
            })
    if not rows:
        raise FileNotFoundError(f"No .txt files found in {cfg.data_dir}/<author>/")
    return pd.DataFrame(rows)


def select_chunks(x: torch.Tensor, chunk_doc: torch.Tensor,
                  doc_labels: torch.Tensor, doc_ids):
    """Keep only the chunks that belong to the given documents.

    Returns (embeddings, author labels, document index) of those chunks.
    """
    mask = torch.isin(chunk_doc, torch.as_tensor(doc_ids))
    docs = chunk_doc[mask]
    return x[mask], doc_labels[docs], docs


def make_loader(x: torch.Tensor, y: torch.Tensor,
                batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(x, y), batch_size=batch_size,
                      shuffle=shuffle)