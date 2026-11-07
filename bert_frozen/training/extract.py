"""Chunk all documents, embed them with frozen BERT, cache the result.

One cache file per chunk size. It holds ALL documents (train and test):
the document-level splits decide later which chunks are used.
The file name contains a fingerprint of the corpus (texts + order), so a
cache made for a different corpus or a different cleaning is never reused.
"""
import hashlib
import os

import torch

from common.config import Config
from preprocessing.chunking import chunk_ids
from models.encoder import FrozenBertEncoder


def corpus_fingerprint(cfg: Config, docs) -> str:
    h = hashlib.md5()
    for doc_id, text in zip(docs[cfg.doc_col], docs[cfg.text_col]):
        h.update(str(doc_id).encode())
        h.update(text.encode("utf-8", errors="replace"))
    return h.hexdigest()[:8]


def cache_path(cfg: Config, chunk_size: int, fp: str) -> str:
    model = cfg.model_name.replace("/", "_")
    layers = "-".join(str(l) for l in cfg.layers)
    name = (f"{model}_{cfg.pooling}_L{layers}_chunk{chunk_size}"
            f"_ov{cfg.chunk_overlap}_{fp}.pt")
    return os.path.join(cfg.cache_dir, name)


def build_embeddings(cfg: Config, docs, device, fp: str) -> None:
    """Embed all documents for every chunk size of the search space."""
    os.makedirs(cfg.cache_dir, exist_ok=True)
    encoder = None  # load BERT only if needed

    for chunk_size in cfg.search_space["chunk_size"]:
        assert chunk_size <= cfg.max_length - 2, "chunk_size too large for BERT"
        path = cache_path(cfg, chunk_size, fp)
        if os.path.exists(path):
            print(f"[chunk {chunk_size}] cache found: {path}")
            continue

        if encoder is None:
            encoder = FrozenBertEncoder(cfg.model_name, cfg.pooling, cfg.layers, device)

        chunks, chunk_doc = [], []
        for i, text in enumerate(docs[cfg.text_col]):
            pieces = chunk_ids(encoder.tokenize(text), chunk_size, cfg.chunk_overlap)
            if not pieces:
                print(f"WARNING: document {docs[cfg.doc_col].iloc[i]} has no chunks")
            chunks += pieces
            chunk_doc += [i] * len(pieces)  # row index of the source document

        x = encoder.encode_ids(chunks, cfg.embed_batch_size)
        torch.save({"x": x, "doc": torch.tensor(chunk_doc)}, path)
        print(f"[chunk {chunk_size}] saved {tuple(x.shape)} -> {path}")


def load_embeddings(cfg: Config, chunk_size: int, fp: str):
    """Return (embeddings [N, d], source document index of each chunk [N])."""
    data = torch.load(cache_path(cfg, chunk_size, fp))
    return data["x"], data["doc"]
