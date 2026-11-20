"""[STEFANO] Frozen transformer embedding extractor + disk cache.

Cache files:
    <cache_dir>/frozen/<model>_<mask_mode>_chunk<chunk_size>_<pooling>.npz
One encoder run produces BOTH poolings (`mean`, `cls`) and ALL `layer_groups` at once.
"""
import hashlib
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel

from bert.src.config.config import POOLINGS
from bert.src.models.embed_common import (
    DocumentChunker,
    load_cache_npz,
    pool_hidden_states,
    save_cache_npz,
    texts_md5,
)


class FrozenBert:
    """Pre-trained transformer used strictly as a frozen feature extractor (Stefano's pipeline)."""

    def __init__(self, model_name: str, layer_groups: dict, exclude_special_tokens: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        n_layers = self.model.config.num_hidden_layers
        for name, (lo, hi) in layer_groups.items():
            if not 1 <= lo <= hi <= n_layers:
                raise ValueError(f"layer group '{name}'={lo, hi} outside 1..{n_layers}")
        self.layer_groups = layer_groups
        self.exclude_special_tokens = exclude_special_tokens

    @torch.no_grad()
    def encode(self, chunks: list, chunker: DocumentChunker, batch_size: int, poolings, desc: str = "Encoding") -> dict:
        """chunks: list of token-id lists -> {pooling: {group_name: np.ndarray [n_chunks, hidden_dim]}}."""
        poolings = list(poolings)
        out = {(p, g): [] for p in poolings for g in self.layer_groups}
        use_amp = self.device.type == "cuda"

        for i in tqdm(range(0, len(chunks), batch_size), desc=desc):
            tokens = chunker.encode_batch(chunks[i:i + batch_size]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                states = self.model(**tokens, output_hidden_states=True).hidden_states

            for g, (lo, hi) in self.layer_groups.items():
                layers = list(range(lo, hi + 1))
                for p in poolings:
                    vec = pool_hidden_states(
                        states,
                        layers=layers,
                        attention_mask=tokens["attention_mask"],
                        pooling=p,
                        exclude_special_tokens=self.exclude_special_tokens,
                    )
                    out[(p, g)].append(vec.cpu())

        return {p: {g: torch.cat(out[(p, g)]).numpy() for g in self.layer_groups} for p in poolings}


def frozen_cache_path(cfg, mask_mode: str, chunk_size: int, pooling: str) -> Path:
    model = cfg.model_name.replace("/", "_")
    return Path(cfg.cache_dir) / "frozen" / f"{model}_{mask_mode}_chunk{chunk_size}_{pooling}.npz"


def _frozen_fingerprint(cfg, docs, chunk_size: int) -> str:
    text_hash = texts_md5(docs)
    layers = ",".join(f"{g}:{lo}-{hi}" for g, (lo, hi) in sorted(cfg.layer_groups.items()))
    words = (
        ",".join(f"{t}={w}" for t, w in sorted(cfg.placeholder_words.items()))
        if cfg.use_placeholder_words
        else "raw_tokens"
    )
    sig = (
        f"frozen|{text_hash}|{cfg.model_name}|{layers}|{chunk_size}|"
        f"{words}|excl_spec={cfg.exclude_special_tokens_in_mean}|v2"
    )
    return hashlib.md5(sig.encode()).hexdigest()


def get_frozen_embeddings(cfg, docs, chunk_size: int, mask_mode: str, pooling: str, layer_group: str):
    """Embed every document with a frozen transformer (cached on disk).

    Returns:
        x         [n_chunks, 768]  chunk embeddings of `layer_group`, pooled with `pooling`
        chunk_doc [n_chunks]       row index (in `docs`) of the document each chunk comes from
    """
    if pooling not in POOLINGS:
        raise ValueError(f"unknown pooling '{pooling}'")
    if layer_group not in cfg.layer_groups:
        raise ValueError(f"unknown layer_group '{layer_group}'")

    fingerprint = _frozen_fingerprint(cfg, docs, chunk_size)
    hit = load_cache_npz(frozen_cache_path(cfg, mask_mode, chunk_size, pooling), fingerprint, layer_group)
    if hit is not None:
        return hit

    chunker = DocumentChunker(cfg.model_name, cfg.placeholder_words, cfg.use_placeholder_words)
    chunks, chunk_doc, _ = chunker.tokenize_documents(docs, chunk_size, verbose=True)

    encoder = FrozenBert(
        cfg.model_name,
        cfg.layer_groups,
        exclude_special_tokens=cfg.exclude_special_tokens_in_mean,
    )
    xs = encoder.encode(chunks, chunker, cfg.embed_batch_size, POOLINGS, desc=f"Encoding [frozen] {mask_mode} chunk{chunk_size}")
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for p in POOLINGS:
        path = frozen_cache_path(cfg, mask_mode, chunk_size, p)
        save_cache_npz(path, chunk_doc, fingerprint, xs[p])
        print(f"[frozen | {mask_mode} chunk {chunk_size} {p}] saved {len(chunk_doc)} chunks -> {path}")

    return xs[pooling][layer_group], chunk_doc