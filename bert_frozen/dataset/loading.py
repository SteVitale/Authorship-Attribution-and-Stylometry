"""Read documents, select chunks of given documents, build DataLoaders."""
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def read_documents(path: str) -> pd.DataFrame:
    """One row per document: text, author, doc_id."""
    return pd.read_csv(path)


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
