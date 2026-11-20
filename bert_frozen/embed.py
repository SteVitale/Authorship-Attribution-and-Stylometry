"""Chunk documents, embed the chunks with a frozen BERT (all layer groups and both poolings at once), cache the result.

Cache files have a readable name:
    <cache_dir>/<model>_<mask_mode>_chunk<chunk_size>_<pooling>.npz
    e.g.  cache/bert-base-cased_ner_chunk256_mean.npz
          cache/bert-base-cased_ner_chunk256_cls.npz
Inside every file there is a fingerprint (texts, model, layer groups, chunk size): if the dataset or the
settings change, the file is detected as stale and recomputed, so a readable name never means a wrong cache.
"""
import hashlib
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from config import PLACEHOLDER_TAGS, POOLINGS

# Placeholders written by make_masked_dataset.py: [MASK] (ner) and [NOUN] [PROPN] [VERB] [ADJ] [ADV] [NUM] (content)
PLACEHOLDER_RE = re.compile(r"\[(" + "|".join(PLACEHOLDER_TAGS) + r")\]")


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


class FrozenBert:
    """BERT used only as a feature extractor.

    For every layer group (e.g. "middle" = layers 6-9, "last" = layers 10-12) the hidden states
    of its layers are averaged; then the token vectors are pooled into one vector per chunk:
        mean: average over the real text tokens (no padding, no [CLS], no [SEP])
        cls:  the vector of the [CLS] token (first position)
    """

    def __init__(self, model_name: str, layer_groups: dict, placeholder_words: dict):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        n_layers = self.model.config.num_hidden_layers
        for name, (lo, hi) in layer_groups.items():
            if not 1 <= lo <= hi <= n_layers:
                raise ValueError(f"layer group '{name}'={lo, hi} outside 1..{n_layers}")
        self.layer_groups = layer_groups

        # Every placeholder = exactly ONE token. Without this, "[MASK]" would be one token but "[NOUN]" would be
        # split in pieces ("[", "NO", "##UN", "]"), and `ner` / `content` would not be comparable.
        self.placeholder_ids = {}
        for tag, word in placeholder_words.items():
            if word is None:                                  # only allowed for MASK (see Config)
                self.placeholder_ids[tag] = self.tokenizer.mask_token_id
                continue
            ids = self.tokenizer(word, add_special_tokens=False, verbose=False)["input_ids"]
            if len(ids) != 1 or ids[0] == self.tokenizer.unk_token_id:
                raise ValueError(f"placeholder word '{word}' (for [{tag}]) is split by the tokenizer into "
                                 f"{self.tokenizer.convert_ids_to_tokens(ids)}: choose another word in "
                                 f"Config.placeholder_words")
            self.placeholder_ids[tag] = ids[0]
        if len(set(self.placeholder_ids.values())) != len(self.placeholder_ids):
            raise ValueError(f"two placeholders share the same token id: {self.placeholder_ids}")

    def tokenize(self, text: str):
        """Token ids of a whole document, without [CLS]/[SEP], and the number of placeholders found.

        The text is cut at every placeholder; each placeholder becomes its single token id and the text
        between two placeholders is tokenized normally (BERT already splits on spaces and punctuation).
        """
        parts = PLACEHOLDER_RE.split(text)                    # [text, tag, text, tag, ..., text]
        texts, tags = parts[0::2], parts[1::2]
        pieces = self.tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]   # one batch call
        ids = []
        for i, piece in enumerate(pieces):
            ids += piece
            if i < len(tags):
                ids.append(self.placeholder_ids[tags[i]])
        return ids, len(tags)

    @torch.no_grad()
    def encode(self, chunks: list, batch_size: int, poolings, desc: str = "Encoding") -> dict:
        """chunks: list of token-id lists -> {pooling: {group name: array [n_chunks, 768]}}."""
        poolings = list(poolings)
        out = {(p, g): [] for p in poolings for g in self.layer_groups}
        use_amp = self.device.type == "cuda"                  # fp16 on GPU: faster, half the memory
        for i in tqdm(range(0, len(chunks), batch_size), desc=desc):
            batch = [[self.tokenizer.cls_token_id] + c + [self.tokenizer.sep_token_id]
                     for c in chunks[i:i + batch_size]]
            tokens = self.tokenizer.pad({"input_ids": batch}, return_tensors="pt").to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                states = self.model(**tokens, output_hidden_states=True).hidden_states  # 13 x [B, T, 768]

            # Real text tokens only: no padding, no [CLS], no [SEP]
            mask = tokens["attention_mask"].clone()
            sep_pos = mask.sum(dim=1) - 1
            mask[torch.arange(len(mask)), sep_pos] = 0
            mask[:, 0] = 0
            mask = mask.unsqueeze(-1).float()
            for g, (lo, hi) in self.layer_groups.items():     # states[0] = embeddings, states[k] = layer k
                hidden = torch.stack([h.float() for h in states[lo:hi + 1]]).mean(0)
                if "mean" in poolings:
                    out[("mean", g)].append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
                if "cls" in poolings:
                    out[("cls", g)].append(hidden[:, 0].cpu())
        return {p: {g: torch.cat(out[(p, g)]).numpy() for g in self.layer_groups} for p in poolings}


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------
def cache_path(cfg, mask_mode: str, chunk_size: int, pooling: str) -> Path:
    """Readable cache file of one (mask_mode, chunk_size, pooling), e.g. bert-base-cased_ner_chunk256_mean.npz."""
    model = cfg.model_name.replace("/", "_")
    return Path(cfg.cache_dir) / f"{model}_{mask_mode}_chunk{chunk_size}_{pooling}.npz"


def _fingerprint(cfg, docs, chunk_size: int) -> str:
    """Hash of everything the embeddings depend on: texts, model, layer groups, chunk size."""
    h = hashlib.md5()                                         # recomputed every time: never trust a stored hash,
    for doc_id, text in zip(docs.doc_id, docs.text):          # (DataFrame.copy() would carry it over to edited texts)
        h.update(doc_id.encode("utf-8") + b"\0" + text.encode("utf-8", errors="replace") + b"\0")
    text_hash = h.hexdigest()
    layers = ",".join(f"{g}:{lo}-{hi}" for g, (lo, hi) in sorted(cfg.layer_groups.items()))
    words = ",".join(f"{t}={w}" for t, w in sorted(cfg.placeholder_words.items()))
    return hashlib.md5(f"{text_hash}|{cfg.model_name}|{layers}|{chunk_size}|{words}|v2".encode()).hexdigest()


def _load(path: Path, fingerprint: str, layer_group: str):
    """Return (x, chunk_doc) if the file exists and is up to date, otherwise None."""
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


def get_embeddings(cfg, docs, chunk_size: int, mask_mode: str, pooling: str, layer_group: str):
    """Embed every document (cached on disk).

    `docs` must be the documents read with the same `mask_mode` (see data.read_documents).
    One cache file holds ALL layer groups of one pooling. When a file is missing or stale, a single
    BERT run writes the files of BOTH poolings (`_mean` and `_cls`).

    Returns:
        x         [n_chunks, 768]  chunk embeddings of `layer_group`, pooled with `pooling`
        chunk_doc [n_chunks]       row index (in `docs`) of the document each chunk comes from
    """
    if chunk_size > 510:
        raise ValueError("chunk_size must be <= 510 (BERT limit of 512 minus [CLS]/[SEP])")
    if pooling not in POOLINGS:
        raise ValueError(f"unknown pooling '{pooling}'")
    if layer_group not in cfg.layer_groups:
        raise ValueError(f"unknown layer_group '{layer_group}'")

    fingerprint = _fingerprint(cfg, docs, chunk_size)
    hit = _load(cache_path(cfg, mask_mode, chunk_size, pooling), fingerprint, layer_group)
    if hit is not None:
        return hit

    # --- cache miss: one BERT run produces every pooling and every layer group ---
    encoder = FrozenBert(cfg.model_name, cfg.layer_groups, cfg.placeholder_words)
    chunks, chunk_doc, empty = [], [], []
    n_tokens = n_placeholders = 0
    for i, text in enumerate(docs.text):
        ids, n_ph = encoder.tokenize(text)
        pieces = chunk_ids(ids, chunk_size)
        n_tokens, n_placeholders = n_tokens + len(ids), n_placeholders + n_ph
        if not pieces:
            empty.append(docs.doc_id.iloc[i])
        chunks += pieces
        chunk_doc += [i] * len(pieces)
    print(f"[{mask_mode} chunk {chunk_size}] {n_tokens} tokens, {n_placeholders} placeholders "
          f"= {100 * n_placeholders / max(n_tokens, 1):.1f}% of the tokens")
    if empty:
        print(f"WARNING: {len(empty)} empty document(s) produced no chunks and are ignored, e.g. {empty[0]}")
    if not chunks:
        raise ValueError("no chunks produced: all documents are empty")
    xs = encoder.encode(chunks, cfg.embed_batch_size, POOLINGS, desc=f"Encoding {mask_mode} chunk{chunk_size}")
    chunk_doc = np.array(chunk_doc)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for p in POOLINGS:
        path = cache_path(cfg, mask_mode, chunk_size, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")          # write then rename: no half-written cache
        np.savez(tmp, doc=chunk_doc, fingerprint=np.array(fingerprint),
                 **{f"x_{g}": x for g, x in xs[p].items()})
        os.replace(tmp, path)
        print(f"[{mask_mode} chunk {chunk_size} {p}] saved {len(chunk_doc)} chunks -> {path}")
    return xs[pooling][layer_group], chunk_doc
