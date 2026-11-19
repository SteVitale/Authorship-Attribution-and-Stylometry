"""Chunk documents, embed the chunks with a frozen BERT (several layer groups and poolings at once), cache the result."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from config import POOLINGS
from data import strip_punctuation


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

    def __init__(self, model_name: str, layer_groups: dict):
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

    def tokenize(self, text: str) -> list:
        """Token ids of a whole document, without [CLS]/[SEP]."""
        return self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    @torch.no_grad()
    def encode(self, chunks: list, batch_size: int, poolings: list) -> dict:
        """chunks: list of token-id lists -> {pooling: {group name: array [n_chunks, 768]}}."""
        out = {(p, g): [] for p in poolings for g in self.layer_groups}
        use_amp = self.device.type == "cuda"                  # fp16 on GPU: faster, half the memory
        for i in tqdm(range(0, len(chunks), batch_size), desc="Encoding"):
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


def cache_path(cfg, docs, chunk_size: int, mask_mode: str, strip_punct: bool, pooling: str) -> Path:
    """Cache file of one (corpus, mask_mode, strip_punct, chunk_size, pooling).

    The name identifies encoder, corpus, text transformations, chunk size, layers and documents.
    The "mean" files keep the original name; the "cls" files add the suffix `_cls`.
    """
    layers = ",".join(f"{g}:{lo}-{hi}" for g, (lo, hi) in sorted(cfg.layer_groups.items()))
    key = hashlib.md5(("|".join(docs.doc_id) + "#" + layers).encode()).hexdigest()[:8]
    name = (f"{cfg.model_name.replace('/', '_')}_{Path(cfg.split_dir).name}_{mask_mode}_"
            f"{'nopunct' if strip_punct else 'punct'}_chunk{chunk_size}_{key}"
            f"{'_cls' if pooling == 'cls' else ''}.npz")
    return Path(cfg.cache_dir) / name


def get_embeddings(cfg, docs, chunk_size: int, mask_mode: str, strip_punct: bool,
                   pooling: str, layer_group: str):
    """Embed every document (cached on disk).

    `docs` must already be masked according to `mask_mode` (see data.read_documents).
    One cache file holds ALL layer groups of one pooling. When a file is missing, a single
    BERT run also writes the missing files of the other poolings of the grid.

    Returns:
        x         [n_chunks, 768]  chunk embeddings of `layer_group`, pooled with `pooling`
        chunk_doc [n_chunks]       row index (in `docs`) of the document each chunk comes from
    """
    assert chunk_size <= 510, "chunk_size must be <= 510 (BERT limit of 512 minus [CLS]/[SEP])"
    if pooling not in POOLINGS:
        raise ValueError(f"unknown pooling '{pooling}'")
    if layer_group not in cfg.layer_groups:
        raise ValueError(f"unknown layer_group '{layer_group}'")

    def path_of(p):
        return cache_path(cfg, docs, chunk_size, mask_mode, strip_punct, p)

    if not path_of(pooling).exists():
        missing = {p for p in cfg.grid["pooling"] if not path_of(p).exists()} | {pooling}
        encoder = FrozenBert(cfg.model_name, cfg.layer_groups)
        chunks, chunk_doc = [], []
        for i, text in enumerate(docs.text):
            if strip_punct:                                   # after masking: keeps [MASK]/[NOUN]
                text = strip_punctuation(text)
            pieces = chunk_ids(encoder.tokenize(text), chunk_size)
            chunks += pieces
            chunk_doc += [i] * len(pieces)
        xs = encoder.encode(chunks, cfg.embed_batch_size, sorted(missing))
        chunk_doc = np.array(chunk_doc)

        for p in sorted(missing):
            path = path_of(p)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, doc=chunk_doc, **{f"x_{g}": x for g, x in xs[p].items()})
            print(f"[{mask_mode} punct={not strip_punct} chunk {chunk_size} {p}] "
                  f"saved {len(chunk_doc)} chunks -> {path}")

    with np.load(path_of(pooling)) as data:
        return data[f"x_{layer_group}"], data["doc"]
