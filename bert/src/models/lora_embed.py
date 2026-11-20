"""[MATTHEW] LoRA fine-tuning (Stage 1) + post-LoRA embedding extraction & caching (Stage 2).

Adapted from Matthew's `encoder.py`, `pipeline.py`, and `train_bertaa.py`, aligned with Stefano's
manifest dataset (`data.py`) and shared chunking/pooling (`embed_common.py`).

Artifacts:
  - Checkpoints: <checkpoints_dir>/<model>_<mask_mode>_chunk<chunk_size>_<layer_group>/encoder.pt
  - Caches:      <cache_dir>/lora/<model>_<mask_mode>_chunk<chunk_size>_<layer_group>_<pooling>.npz
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, get_linear_schedule_with_warmup

from bert.src.config.config import POOLINGS
from bert.src.models.embed_common import (
    DocumentChunker,
    file_md5,
    load_cache_npz,
    pool_hidden_states,
    save_cache_npz,
    texts_md5,
)


# --------------------------------------------------------------------------
# Model (adapted from Matthew's encoder.py)
# --------------------------------------------------------------------------
class LoraEncoder(nn.Module):
    """Transformer with LoRA adapters on (query, value) + temporary classification head."""

    def __init__(
        self,
        num_authors: int,
        model_name: str,
        layers: tuple[int, int],
        pooling: str = "mean",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: tuple = ("query", "value"),
        head_dropout: float = 0.1,
        exclude_special_tokens: bool = True,
    ):
        super().__init__()
        assert pooling in POOLINGS
        self.pooling = pooling
        self.exclude_special_tokens = exclude_special_tokens

        base = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        n_total = base.config.num_hidden_layers
        lo, hi = int(layers[0]), int(layers[1])
        if not 1 <= lo <= hi <= n_total:
            raise ValueError(f"layers {layers} outside [1, {n_total}]")
        self.layers = list(range(lo, hi + 1))

        # [MATTHEW] Truncate unused top layers above `hi` so they are never computed
        if hi < n_total:
            base.encoder.layer = base.encoder.layer[:hi]
            base.config.num_hidden_layers = hi

        self.embedding_dim = base.config.hidden_size
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
        )
        self.encoder = get_peft_model(base, lora_config)
        self.classifier = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(self.embedding_dim, num_authors),
        )

    def embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, pooling: str | None = None) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return pool_hidden_states(
            out.hidden_states,
            layers=self.layers,
            attention_mask=attention_mask,
            pooling=pooling or self.pooling,
            exclude_special_tokens=self.exclude_special_tokens,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(input_ids, attention_mask))

    def trainable_state(self) -> dict:
        """Save only LoRA adapter weights and temporary classifier head."""
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if "lora_" in k or k.startswith("classifier.")
        }

    def load_lora_only(self, state: dict) -> None:
        """Load ONLY LoRA adapter weights, discarding the temporary classification head."""
        lora_only = {k: v for k, v in state.items() if "lora_" in k}
        if not lora_only:
            raise ValueError("No 'lora_' weights found in checkpoint state.")
        _, unexpected = self.load_state_dict(lora_only, strict=False)
        assert not unexpected, f"Unexpected keys when loading LoRA weights: {unexpected}"


# --------------------------------------------------------------------------
# Book-level subsplit for leakage prevention (adapted from Matthew's train_bertaa.py)
# --------------------------------------------------------------------------
def assign_lora_subsplit(docs, svm_ratio: float, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (enc_doc_mask, svm_doc_mask) over `docs` rows for `split == "train"`.

    - If svm_ratio == 0.0: ALL train books are used for both LoRA fine-tuning and SVM training
      (matches Stefano's full-train usage).
    - If svm_ratio > 0.0: splits train books at the book (`doc_id`) level, stratified by author,
      into `(1 - svm_ratio)` for LoRA fine-tuning and `svm_ratio` for downstream SVM training
      (Matthew's anti-memorization leakage control).
    """
    is_train = (docs.split == "train").to_numpy()
    if svm_ratio <= 0.0:
        return is_train.copy(), is_train.copy()

    rng = random.Random(seed)
    enc_mask = np.zeros(len(docs), dtype=bool)
    svm_mask = np.zeros(len(docs), dtype=bool)

    train_df = docs[docs.split == "train"]
    for author, group in train_df.groupby("author"):
        idxs = group.index.tolist()
        if len(idxs) < 2:
            print(f"WARNING: author '{author}' has only 1 book in train; using it for both LoRA and SVM.")
            enc_mask[idxs] = True
            svm_mask[idxs] = True
            continue
        rng.shuffle(idxs)
        n_svm = max(1, int(round(svm_ratio * len(idxs))))
        if n_svm >= len(idxs):
            n_svm = len(idxs) - 1
        svm_idxs = idxs[:n_svm]
        enc_idxs = idxs[n_svm:]
        enc_mask[enc_idxs] = True
        svm_mask[svm_idxs] = True

    return enc_mask, svm_mask


# --------------------------------------------------------------------------
# Paths & Fingerprints
# --------------------------------------------------------------------------
def lora_checkpoint_dir(cfg, mask_mode: str, chunk_size: int, layer_group: str) -> Path:
    model = cfg.model_name.replace("/", "_")
    return Path(cfg.checkpoints_dir) / f"{model}_{mask_mode}_chunk{chunk_size}_{layer_group}"


def lora_cache_path(cfg, mask_mode: str, chunk_size: int, pooling: str, layer_group: str) -> Path:
    model = cfg.model_name.replace("/", "_")
    return Path(cfg.cache_dir) / "lora" / f"{model}_{mask_mode}_chunk{chunk_size}_{layer_group}_{pooling}.npz"


def _lora_train_fingerprint(cfg, docs, chunk_size: int, layer_group: str) -> str:
    tr_val = docs[docs.split.isin(["train", "validation"])]
    text_hash = texts_md5(tr_val)
    lo, hi = cfg.layer_groups[layer_group]
    words = (
        ",".join(f"{t}={w}" for t, w in sorted(cfg.placeholder_words.items()))
        if cfg.use_placeholder_words
        else "raw_tokens"
    )
    sig = (
        f"lora_train|{text_hash}|{cfg.model_name}|{layer_group}:{lo}-{hi}|chunk={chunk_size}|"
        f"{words}|excl_spec={cfg.exclude_special_tokens_in_mean}|"
        f"r={cfg.lora_r}|alpha={cfg.lora_alpha}|drop={cfg.lora_dropout}|mods={cfg.lora_target_modules}|"
        f"bs={cfg.lora_batch_size}|ep={cfg.lora_epochs}|pat={cfg.lora_patience}|"
        f"lr_l={cfg.lr_lora}|lr_h={cfg.lr_head}|wd={cfg.lora_weight_decay}|"
        f"pool={cfg.lora_train_pooling}|ratio={cfg.lora_svm_ratio}|seed={cfg.seed}|v1"
    )
    return hashlib.md5(sig.encode()).hexdigest()


# --------------------------------------------------------------------------
# Stage 1: LoRA Fine-Tuning (adapted from Matthew's pipeline.py)
# --------------------------------------------------------------------------
def train_lora_encoder(cfg, docs, mask_mode: str, chunk_size: int, layer_group: str, force: bool = False) -> Path:
    """Fine-tune LoRA adapters on `train` chunks with early stopping on `validation` macro-F1.

    Saves `encoder.pt` (trainable state) and `meta.json` in `lora_checkpoint_dir(...)`.
    Skips training if an up-to-date checkpoint with matching fingerprint already exists (unless `force=True`).
    """
    ckpt_dir = lora_checkpoint_dir(cfg, mask_mode, chunk_size, layer_group)
    ckpt_path = ckpt_dir / "encoder.pt"
    meta_path = ckpt_dir / "meta.json"
    train_fp = _lora_train_fingerprint(cfg, docs, chunk_size, layer_group)

    if not force and ckpt_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == train_fp:
                print(f"[lora-train] Up-to-date checkpoint found -> {ckpt_path}")
                return ckpt_path
        except (OSError, json.JSONDecodeError):
            pass

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    chunker = DocumentChunker(cfg.model_name, cfg.placeholder_words, cfg.use_placeholder_words)
    chunks, chunk_doc, _ = chunker.tokenize_documents(docs, chunk_size, verbose=True)

    authors = sorted(docs[docs.split == "train"].author.unique())
    author2id = {a: i for i, a in enumerate(authors)}

    enc_doc_mask, _ = assign_lora_subsplit(docs, cfg.lora_svm_ratio, seed=cfg.seed)
    val_doc_mask = (docs.split == "validation").to_numpy()

    tr_chunk_idxs = [i for i, d in enumerate(chunk_doc) if enc_doc_mask[d]]
    va_chunk_idxs = [i for i, d in enumerate(chunk_doc) if val_doc_mask[d] and docs.author.iloc[d] in author2id]

    if not tr_chunk_idxs or not va_chunk_idxs:
        raise ValueError(f"Empty LoRA chunks (train={len(tr_chunk_idxs)}, val={len(va_chunk_idxs)})")

    def make_loader(indices, shuffle: bool, batch_size: int):
        items = [(chunks[i], author2id[docs.author.iloc[chunk_doc[i]]]) for i in indices]

        def collate(batch):
            enc = chunker.encode_batch([c for c, _ in batch])
            enc["labels"] = torch.tensor([y for _, y in batch], dtype=torch.long)
            return enc

        return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    train_loader = make_loader(tr_chunk_idxs, shuffle=True, batch_size=cfg.lora_batch_size)
    val_loader = make_loader(va_chunk_idxs, shuffle=False, batch_size=cfg.lora_batch_size * 2)

    model = LoraEncoder(
        num_authors=len(authors),
        model_name=cfg.model_name,
        layers=cfg.layer_groups[layer_group],
        pooling=cfg.lora_train_pooling,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        head_dropout=cfg.lora_head_dropout,
        exclude_special_tokens=cfg.exclude_special_tokens_in_mean,
    ).to(device)

    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": cfg.lr_lora},
            {"params": head_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.lora_weight_decay,
    )
    total_steps = len(train_loader) * cfg.lora_epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.lora_warmup_ratio * total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def eval_val_f1() -> float:
        model.eval()
        preds, gold = [], []
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"], batch["attention_mask"])
            preds.append(logits.argmax(-1).cpu())
            gold.append(batch["labels"].cpu())
        return float(f1_score(torch.cat(gold), torch.cat(preds), average="macro"))

    best_f1, best_state, bad_epochs = -1.0, None, 0
    print(
        f"[lora-train] {cfg.model_name} | mask={mask_mode} | chunk={chunk_size} | "
        f"group={layer_group} | train_chunks={len(tr_chunk_idxs)} | val_chunks={len(va_chunk_idxs)}"
    )
    for epoch in range(cfg.lora_epochs):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"LoRA Epoch {epoch + 1}/{cfg.lora_epochs}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits.float(), batch["labels"])

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.lora_grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(len(train_loader), 1)
        val_f1 = eval_val_f1()
        print(f"  epoch {epoch + 1}/{cfg.lora_epochs} | train_loss={avg_loss:.4f} | val_chunk_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = model.trainable_state()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.lora_patience:
                print(f"  early stopping triggered at epoch {epoch + 1} (best val macro-F1={best_f1:.4f})")
                break

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    meta = {
        "fingerprint": train_fp,
        "model_name": cfg.model_name,
        "mask_mode": mask_mode,
        "chunk_size": chunk_size,
        "layer_group": layer_group,
        "best_val_chunk_macro_f1": best_f1,
        "author2id": author2id,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[lora-train] Saved best checkpoint -> {ckpt_path}")

    del model, opt, sched, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path


# --------------------------------------------------------------------------
# Stage 2: Post-LoRA Embedding Extraction & Caching (head discarded)
# --------------------------------------------------------------------------
def _lora_cache_fingerprint(cfg, docs, chunk_size: int, layer_group: str, ckpt_path: Path) -> str:
    text_hash = texts_md5(docs)
    lo, hi = cfg.layer_groups[layer_group]
    words = (
        ",".join(f"{t}={w}" for t, w in sorted(cfg.placeholder_words.items()))
        if cfg.use_placeholder_words
        else "raw_tokens"
    )
    ckpt_hash = file_md5(ckpt_path)
    sig = (
        f"lora_embed|{text_hash}|{cfg.model_name}|{layer_group}:{lo}-{hi}|chunk={chunk_size}|"
        f"{words}|excl_spec={cfg.exclude_special_tokens_in_mean}|ckpt={ckpt_hash}|v1"
    )
    return hashlib.md5(sig.encode()).hexdigest()


@torch.no_grad()
def get_lora_embeddings(cfg, docs, chunk_size: int, mask_mode: str, pooling: str, layer_group: str):
    """Extract chunk embeddings using the Stage 1 LoRA checkpoint (temporary head discarded).

    Writes BOTH `mean` and `cls` `.npz` caches for `(mask_mode, chunk_size, layer_group)`.
    Returns:
        x         [n_chunks, 768]  chunk embeddings of `layer_group`, pooled with `pooling`
        chunk_doc [n_chunks]       row index (in `docs`) of the document each chunk comes from
    """
    if pooling not in POOLINGS:
        raise ValueError(f"unknown pooling '{pooling}'")
    if layer_group not in cfg.layer_groups:
        raise ValueError(f"unknown layer_group '{layer_group}'")

    ckpt_path = lora_checkpoint_dir(cfg, mask_mode, chunk_size, layer_group) / "encoder.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"LoRA checkpoint not found: {ckpt_path}. Run `python run.py train-lora` first."
        )

    fingerprint = _lora_cache_fingerprint(cfg, docs, chunk_size, layer_group, ckpt_path)
    hit = load_cache_npz(lora_cache_path(cfg, mask_mode, chunk_size, pooling, layer_group), fingerprint, layer_group)
    if hit is not None:
        return hit

    chunker = DocumentChunker(cfg.model_name, cfg.placeholder_words, cfg.use_placeholder_words)
    chunks, chunk_doc, _ = chunker.tokenize_documents(docs, chunk_size, verbose=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = LoraEncoder(
        num_authors=1,  # dummy: classifier head is never used here
        model_name=cfg.model_name,
        layers=cfg.layer_groups[layer_group],
        pooling=pooling,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        head_dropout=cfg.lora_head_dropout,
        exclude_special_tokens=cfg.exclude_special_tokens_in_mean,
    )
    model.load_lora_only(torch.load(ckpt_path, map_location="cpu"))
    model = model.to(device).eval()

    out = {p: [] for p in POOLINGS}
    desc = f"Encoding [lora] {mask_mode} chunk{chunk_size} ({layer_group})"
    for i in tqdm(range(0, len(chunks), cfg.embed_batch_size), desc=desc):
        tokens = chunker.encode_batch(chunks[i:i + cfg.embed_batch_size]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            states = model.encoder(
                input_ids=tokens["input_ids"],
                attention_mask=tokens["attention_mask"],
                output_hidden_states=True,
            ).hidden_states
        for p in POOLINGS:
            vec = pool_hidden_states(
                states,
                layers=model.layers,
                attention_mask=tokens["attention_mask"],
                pooling=p,
                exclude_special_tokens=cfg.exclude_special_tokens_in_mean,
            )
            out[p].append(vec.cpu())

    xs = {p: torch.cat(out[p]).numpy() for p in POOLINGS}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for p in POOLINGS:
        path = lora_cache_path(cfg, mask_mode, chunk_size, p, layer_group)
        save_cache_npz(path, chunk_doc, fingerprint, {layer_group: xs[p]})
        print(f"[lora | {mask_mode} chunk {chunk_size} {layer_group} {p}] saved {len(chunk_doc)} chunks -> {path}")

    return xs[pooling], chunk_doc