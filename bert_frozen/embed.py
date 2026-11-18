"""Chunk documents, embed the chunks with a frozen BERT, cache the result, optional genre centering."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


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
    """BERT used only as a feature extractor: last layer, mean-pooled over the real text tokens."""

    def __init__(self, model_name: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def tokenize(self, text: str) -> list:
        """Token ids of a whole document, without [CLS]/[SEP]."""
        return self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    @torch.no_grad()
    def encode(self, chunks: list, batch_size: int) -> np.ndarray:
        """chunks: list of token-id lists -> array [n_chunks, 768]."""
        out = []
        use_amp = self.device.type == "cuda"                  # fp16 on GPU: faster, half the memory
        for i in tqdm(range(0, len(chunks), batch_size), desc="Encoding"):
            batch = [[self.tokenizer.cls_token_id] + c + [self.tokenizer.sep_token_id]
                     for c in chunks[i:i + batch_size]]
            tokens = self.tokenizer.pad({"input_ids": batch}, return_tensors="pt").to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                hidden = self.model(**tokens).last_hidden_state.float()   # [B, T, 768]

            # Mean over the real text tokens only: no padding, no [CLS], no [SEP]
            mask = tokens["attention_mask"].clone()
            sep_pos = mask.sum(dim=1) - 1
            mask[torch.arange(len(mask)), sep_pos] = 0
            mask[:, 0] = 0
            mask = mask.unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
        return torch.cat(out).numpy()


def get_embeddings(cfg, docs, chunk_size: int, mask: bool):
    """Embed every document (cached on disk).

    Returns:
        x         [n_chunks, 768]  chunk embeddings
        chunk_doc [n_chunks]       row index (in `docs`) of the document each chunk comes from
    """
    assert chunk_size <= 510, "chunk_size must be <= 510 (BERT limit of 512 minus [CLS]/[SEP])"

    # The cache name identifies encoder, corpus, masking, chunk size and the exact list of documents
    key = hashlib.md5("|".join(docs.doc_id).encode()).hexdigest()[:8]
    name = (f"{cfg.model_name.replace('/', '_')}_{Path(cfg.split_dir).name}_"
            f"{'masked' if mask else 'base'}_chunk{chunk_size}_{key}.npz")
    path = Path(cfg.cache_dir) / name
    if path.exists():
        data = np.load(path)
        return data["x"], data["doc"]

    encoder = FrozenBert(cfg.model_name)
    chunks, chunk_doc = [], []
    for i, text in enumerate(docs.text):
        pieces = chunk_ids(encoder.tokenize(text), chunk_size)
        chunks += pieces
        chunk_doc += [i] * len(pieces)
    x = encoder.encode(chunks, cfg.embed_batch_size)
    chunk_doc = np.array(chunk_doc)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, doc=chunk_doc)
    print(f"[chunk {chunk_size}] saved {x.shape} -> {path}")
    return x, chunk_doc


def center_by_genre(x: np.ndarray, chunk_doc: np.ndarray, doc_genres: np.ndarray) -> np.ndarray:
    """Subtract from every chunk the mean embedding of its genre.

    No author labels are used, so it is also legitimate on the evaluation genre.
    """
    x = x.copy()
    genre = doc_genres[chunk_doc]
    for g in np.unique(genre):
        m = genre == g
        x[m] -= x[m].mean(axis=0)
    return x
