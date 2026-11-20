"""Common utilities shared by `embed.py` (Stefano, frozen) and `lora_embed.py` (Matthew, LoRA).

Guarantees that both tracks use the exact same:
  1. Single-token placeholder mapping (`placeholder_words` -> 1 token ID each)
  2. Non-overlapping token chunking (`chunk_ids`)
  3. Special-token wrapping ([CLS]/[SEP] or <s>/</s>) and real-token pooling masks
  4. Layer-group averaging and atomic `.npz` cache I/O
"""
import hashlib
import os
import re
import zipfile
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from config import PLACEHOLDER_TAGS

# Placeholders written by make_masked_dataset.py: [MASK] (ner) and [NOUN] [PROPN] [VERB] [ADJ] [ADV] [NUM] (content)
PLACEHOLDER_RE = re.compile(r"\[(" + "|".join(PLACEHOLDER_TAGS) + r")\]")


def chunk_ids(ids: list, chunk_size: int) -> list:
    """Cut a list of token ids into non-overlapping chunks (Stefano's exact rule).

    A short tail (less than half a chunk) is dropped, unless it is the only chunk.
    """
    chunks = []
    for start in range(0, len(ids), chunk_size):
        piece = ids[start:start + chunk_size]
        if len(piece) < chunk_size // 2 and chunks:
            break
        chunks.append(piece)
    return chunks


def build_placeholder_ids(tokenizer, placeholder_words: dict) -> dict:
    """Map each placeholder tag to a single vocabulary token ID (Stefano's exact check).

    Every placeholder = exactly ONE token. Without this, "[MASK]" would be one token on BERT
    but "[NOUN]" would be split in pieces ("[", "NO", "##UN", "]"), and `ner` / `content`
    would not be comparable.
    """
    placeholder_ids = {}
    for tag, word in placeholder_words.items():
        if word is None:  # only allowed for MASK (see Config)
            placeholder_ids[tag] = tokenizer.mask_token_id
            continue
        ids = tokenizer(word, add_special_tokens=False, verbose=False)["input_ids"]
        if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
            raise ValueError(
                f"placeholder word '{word}' (for [{tag}]) is split by the tokenizer into "
                f"{tokenizer.convert_ids_to_tokens(ids)}: choose another word in "
                f"Config.placeholder_words"
            )
        placeholder_ids[tag] = ids[0]
    if len(set(placeholder_ids.values())) != len(placeholder_ids):
        raise ValueError(f"two placeholders share the same token id: {placeholder_ids}")
    return placeholder_ids


def text_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Float mask [B, T, 1] selecting real text tokens only (no padding, no [CLS]/<s>, no [SEP]/</s>).

    [STEFANO] Mean pooling averages ONLY over real text tokens (excluding [CLS] and [SEP]).
    [MATTHEW] Original Encoder._pool averaged over all non-padding tokens (including [CLS] and [SEP]).
    """
    mask = attention_mask.clone()
    sep_pos = mask.sum(dim=1) - 1
    mask[torch.arange(len(mask), device=mask.device), sep_pos] = 0
    mask[:, 0] = 0
    return mask.unsqueeze(-1).float()


def pool_hidden_states(
    hidden_states: Sequence[torch.Tensor],
    layers: Sequence[int],
    attention_mask: torch.Tensor,
    pooling: str,
    exclude_special_tokens: bool = True,
) -> torch.Tensor:
    """Average `layers` (1-indexed) and pool token vectors into [B, hidden_dim].

    Used identically by `embed.py` (frozen) and `lora_embed.py` (LoRA training & extraction).
    """
    # hidden_states[0] = embeddings, hidden_states[k] = transformer layer k (1-indexed)
    h = torch.stack([hidden_states[l].float() for l in layers]).mean(0)
    if pooling == "cls":
        return h[:, 0]
    if pooling != "mean":
        raise ValueError(f"unknown pooling '{pooling}'")

    if exclude_special_tokens:
        mask = text_token_mask(attention_mask)
    else:
        mask = attention_mask.unsqueeze(-1).float()
    denom = mask.sum(1).clamp(min=1.0)
    return (h * mask).sum(1) / denom


class DocumentChunker:
    """Deterministic tokenizer + token-level chunker shared by `embed.py` and `lora_embed.py`."""

    def __init__(self, model_name: str, placeholder_words: dict, use_placeholder_words: bool = True):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.use_placeholder_words = use_placeholder_words
        self.placeholder_ids = (
            build_placeholder_ids(self.tokenizer, placeholder_words) if use_placeholder_words else {}
        )

    def tokenize(self, text: str) -> Tuple[list, int]:
        """Token ids of a whole document, without [CLS]/[SEP], and the number of placeholders found."""
        if not self.use_placeholder_words:
            # [MATTHEW] Raw tokenization without single-token placeholder mapping
            ids = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
            return ids, len(PLACEHOLDER_RE.findall(text))

        # [STEFANO] Cut at placeholders so every placeholder tag maps to exactly 1 token ID
        parts = PLACEHOLDER_RE.split(text)  # [text, tag, text, tag, ..., text]
        texts, tags = parts[0::2], parts[1::2]
        pieces = self.tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
        ids = []
        for i, piece in enumerate(pieces):
            ids += piece
            if i < len(tags):
                ids.append(self.placeholder_ids[tags[i]])
        return ids, len(tags)

    def tokenize_documents(self, docs, chunk_size: int, verbose: bool = True) -> Tuple[list, np.ndarray, dict]:
        """Tokenize and chunk all documents in `docs` (`doc_id`, `text`).

        Returns:
            chunks:    list of token-id lists (without [CLS]/[SEP], max length `chunk_size`)
            chunk_doc: np.ndarray of row indices into `docs` for each chunk
            stats:     dict with n_tokens, n_placeholders, empty_doc_ids
        """
        if chunk_size > 510:
            raise ValueError("chunk_size must be <= 510 (BERT/RoBERTa limit of 512 minus [CLS]/[SEP])")

        chunks, chunk_doc, empty = [], [], []
        n_tokens = n_placeholders = 0
        for i, text in enumerate(docs.text):
            ids, n_ph = self.tokenize(text)
            pieces = chunk_ids(ids, chunk_size)
            n_tokens += len(ids)
            n_placeholders += n_ph
            if not pieces:
                empty.append(docs.doc_id.iloc[i])
            chunks += pieces
            chunk_doc += [i] * len(pieces)

        if verbose:
            print(
                f"[chunk {chunk_size}] {n_tokens} tokens, {n_placeholders} placeholders "
                f"= {100 * n_placeholders / max(n_tokens, 1):.1f}% of the tokens"
            )
            if empty:
                print(f"WARNING: {len(empty)} empty document(s) produced no chunks and are ignored, e.g. {empty[0]}")

        if not chunks:
            raise ValueError("no chunks produced: all documents are empty")

        stats = {"n_tokens": n_tokens, "n_placeholders": n_placeholders, "empty_doc_ids": empty}
        return chunks, np.array(chunk_doc), stats

    def encode_batch(self, chunk_batch: list):
        """Wrap token-id chunks with model-specific CLS/SEP tokens and pad into PyTorch tensors."""
        batch = [
            [self.tokenizer.cls_token_id] + c + [self.tokenizer.sep_token_id]
            for c in chunk_batch
        ]
        return self.tokenizer.pad({"input_ids": batch}, return_tensors="pt")


# --------------------------------------------------------------------------
# Shared Cache Helpers (.npz)
# --------------------------------------------------------------------------
def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def texts_md5(docs) -> str:
    h = hashlib.md5()
    for doc_id, text in zip(docs.doc_id, docs.text):
        h.update(doc_id.encode("utf-8") + b"\0" + text.encode("utf-8", errors="replace") + b"\0")
    return h.hexdigest()


def load_cache_npz(path: Path, fingerprint: str, layer_group: str):
    """Return (x, chunk_doc) if the cache file exists and matches `fingerprint`, else None."""
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            if str(data["fingerprint"]) != fingerprint:
                print(f"[cache] {path.name} is stale (texts or settings changed): recomputing")
                return None
            return data[f"x_{layer_group}"], data["doc"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        print(f"[cache] {path.name} is unreadable: recomputing")
        return None


def save_cache_npz(path: Path, chunk_doc: np.ndarray, fingerprint: str, arrays_by_group: dict) -> None:
    """Atomic write (.tmp.npz -> .npz) so an interrupted run never leaves a corrupted cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(
        tmp,
        doc=chunk_doc,
        fingerprint=np.array(fingerprint),
        **{f"x_{g}": x for g, x in arrays_by_group.items()},
    )
    os.replace(tmp, path)