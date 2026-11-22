"""Documents -> chunks. ONE shared function: frozen and tuned receive identical chunks.

A chunk is a window of `chunk_size` tokens (without [CLS]/[SEP], which the model adds).
Output: DataFrame with one row per chunk and columns
    doc_id, split, author, genre, chunk_idx, input_ids (list of int)
"""
from collections import Counter

import pandas as pd

from .tokenization import MODE_TAGS, PlaceholderTokenizer

MAX_CHUNK = 510          # BERT limit (512) minus [CLS] and [SEP]


def chunk_ids(ids: list, chunk_size: int) -> list:
    """Cut a list of token ids into non-overlapping chunks.

    A short tail (less than half a chunk) is dropped, unless it is the only chunk.
    """
    chunks = []
    for start in range(0, len(ids), chunk_size):
        piece = ids[start:start + chunk_size]
        if len(piece) < chunk_size // 2 and chunks:
            break
        chunks.append(piece)
    return chunks


def chunk_documents(docs: pd.DataFrame, tokenizer: PlaceholderTokenizer, chunk_size: int,
                    mask_mode: str = None, verbose: bool = True) -> pd.DataFrame:
    """Tokenize (placeholder = 1 token) and split into chunks all the documents of `docs`.

    `docs`: output of data.read_documents. If `mask_mode` is given, checks that the placeholders found
    are the expected ones (e.g. [NOUN] in a `none` folder = wrong folder -> error).
    Documents that produce no chunks (empty) are ignored with a warning.
    """
    if not 1 <= int(chunk_size) <= MAX_CHUNK:
        raise ValueError(f"chunk_size must be between 1 and {MAX_CHUNK}")

    rows, empty = [], []
    n_tokens, found = 0, Counter()
    for d in docs.itertuples(index=False):
        ids, tags = tokenizer.encode(d.text)
        n_tokens += len(ids)
        found.update(tags)
        pieces = chunk_ids(ids, chunk_size)
        if not pieces:
            empty.append(d.doc_id)
        for k, piece in enumerate(pieces):
            rows.append((d.doc_id, d.split, d.author, d.genre, k, piece))
    if not rows:
        raise ValueError("no chunks produced: all documents are empty")

    if mask_mode is not None:
        unexpected = set(found) - set(MODE_TAGS[mask_mode])
        if unexpected:
            raise ValueError(f"mask_mode='{mask_mode}' but the texts contain {sorted(unexpected)}: "
                             f"wrong dataset folder?")
        if MODE_TAGS[mask_mode] and not found:
            print(f"WARNING: mask_mode='{mask_mode}' but no placeholder was found: is this dataset really masked?")
    if verbose:
        n_ph = sum(found.values())
        print(f"[{mask_mode or '?'} chunk {chunk_size}] {len(rows)} chunks from {len(docs)} documents, "
              f"{n_tokens} tokens, {n_ph} placeholders = {100 * n_ph / max(n_tokens, 1):.1f}% of the tokens")
    if empty:
        print(f"WARNING: {len(empty)} empty document(s) produced no chunks and are ignored, e.g. {empty[0]}")

    return pd.DataFrame(rows, columns=["doc_id", "split", "author", "genre", "chunk_idx", "input_ids"])
