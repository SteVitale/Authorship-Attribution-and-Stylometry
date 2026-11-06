"""Chunk all documents, embed them with frozen BERT, cache the result.

One cache file per chunk size. It holds ALL documents (train and test):
the document-level splits decide later which chunks are used.
"""
import os

import torch

from common.config import Config
from preprocessing.chunking import chunk_ids
from models.encoder import FrozenBertEncoder


def cache_path(cfg: Config, chunk_size: int) -> str:
    model = cfg.model_name.replace("/", "_")
    name = f"{model}_{cfg.pooling}_chunk{chunk_size}_ov{cfg.chunk_overlap}.pt"
    return os.path.join(cfg.cache_dir, name)


def build_embeddings(cfg: Config, docs, device) -> None:
    """Embed all documents for every chunk size of the search space."""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    encoder = None  # load BERT only if needed

    for chunk_size in cfg.search_space["chunk_size"]:
        assert chunk_size <= cfg.max_length - 2, "chunk_size too large for BERT"
        path = cache_path(cfg, chunk_size)
        if os.path.exists(path):
            print(f"[chunk {chunk_size}] cache found: {path}")
            continue

        if encoder is None:
            encoder = FrozenBertEncoder(cfg.model_name, cfg.pooling, device)

        chunks, chunk_doc = [], []
        for i, text in enumerate(docs[cfg.text_col]):
            pieces = chunk_ids(encoder.tokenize(text), chunk_size,
                               cfg.chunk_overlap)
            chunks += pieces
            chunk_doc += [i] * len(pieces)  # row index of the source document

        x = encoder.encode_ids(chunks, cfg.embed_batch_size)
        torch.save({"x": x, "doc": torch.tensor(chunk_doc)}, path)
        print(f"[chunk {chunk_size}] saved {tuple(x.shape)} -> {path}")


def load_embeddings(cfg: Config, chunk_size: int):
    """Return (embeddings [N, d], source document index of each chunk [N])."""
    data = torch.load(cache_path(cfg, chunk_size))
    return data["x"], data["doc"]
