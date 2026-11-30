"""BertAA = BERT fine-tuned with LoRA (temporary linear head) + LinearSVC on the embeddings.

Same protocol, metrics and outputs as the frozen model (`bert_frozen`), so that the two are comparable:
  * grid of the frozen Config; ONE LoRA fine-tuning per (mask_mode, chunk_size, pooling, layer_group), then every
    head setting (center, scale_by_genre, l2_normalize, C) is fitted on the SVM books and scored on VL;
  * the best setting of every CONDITION (condition_axes) is kept -> same conditions as the frozen model;
  * classifier = frozen_svm.build_classifier (StandardScaler -> [Normalizer] -> LinearSVC) and metrics =
    frozen_svm.evaluate_svm (plain accuracy, macro-F1 over the authors present in the true labels);
  * ranking = (doc_macro_f1, doc_acc, chunk_acc) on VL, like the frozen model;
  * reports (results, confusion, predictions, McNemar vs baseline) = common.reporting, same files as frozen.
  
What differs ON PURPOSE: LoRA trains the encoder on (1 - svm_ratio) of the training books and the SVM head
is fitted on the other books (svm_ratio). VL also drives LoRA's early stopping, so VL numbers are optimistic:
compare the models on the TEST set.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import shutil
import zlib
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from ..bert_frozen.frozen_svm import build_classifier, evaluate_svm
from ..common.bert_interface import BertModel
from ..common.chunking import chunk_documents
from ..common.data import SPLITS, read_documents
from ..common.reporting import condition_name, write_reports
from ..common.splits import split_books
from ..common.tokenization import PlaceholderTokenizer
from .config import LoraConfig
from .encoder import Encoder
from .features import genre_normalize

BOOL_KEYS = ("center", "scale_by_genre", "l2_normalize")
RANK_KEYS = ["doc_macro_f1", "doc_acc", "chunk_acc"]
PARAM_KEYS = ("mask_mode", "chunk_size", "pooling", "layer_group", "center", "scale_by_genre", "l2_normalize", "C")


def _normalize_data(data, config: LoraConfig) -> dict:
    """Ensure `data` is a dict {mask_mode: docs_df} with columns doc_id, split, author, genre, text."""
    if isinstance(data, dict):
        return data
    if isinstance(data, pd.DataFrame):
        modes = list(config.grid["mask_mode"])
        if "mask_mode" in data.columns:
            return {m: data[data["mask_mode"] == m].reset_index(drop=True) for m in modes}
        return {m: data.copy() for m in modes}
    raise TypeError(f"Unsupported data type {type(data)!r}; expected dict[str, pd.DataFrame] or DataFrame.")


def _clean_params(rec: dict) -> dict:
    p = {k: rec[k] for k in PARAM_KEYS}
    for k in BOOL_KEYS:
        v = p[k]
        p[k] = v.strip().lower() in ("true", "1") if isinstance(v, str) else bool(v)
    p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
    for k in ("mask_mode", "pooling", "layer_group"):
        p[k] = str(p[k])
    return p


def _doc_index(chunks: pd.DataFrame):
    """(chunk_doc, doc_ids, doc_authors) in the layout expected by frozen_svm.evaluate_svm."""
    first = chunks.drop_duplicates("doc_id")
    chunk_doc = pd.factorize(chunks["doc_id"])[0]
    return chunk_doc, first["doc_id"].to_numpy(), first["author"].astype(str).to_numpy()


class BertAA(BertModel):
    def __init__(self, data, config: LoraConfig, svm_ratio: float | None = None, smoke: bool = False):
        if isinstance(config, dict):
            config = LoraConfig(**config)
        if svm_ratio is not None:
            config = replace(config, svm_ratio=float(svm_ratio))
        super().__init__(data, config)
        self.config = config
        self.smoke = bool(smoke)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda"
        self.tokenizer = PlaceholderTokenizer(model_name=config.model_name, placeholder_words=config.placeholder_words)

        self.data = None if data is None else self._maybe_smoke(_normalize_data(data, config))
        self.authors: list = []
        self.author2id: dict = {}
        self.id2author: dict = {}
        self.search_results_: pd.DataFrame | None = None
        self.best_params_: pd.DataFrame | None = None
        # {condition: {"params": dict, "run_key": str, "clf": sklearn pipeline, "encoder_path": Path}}
        self.models_: dict = {}

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------
    def _maybe_smoke(self, data: dict) -> dict:
        """Smoke test: 3 authors, 2 documents per (split, author), first 600 characters of each text."""
        if not self.smoke:
            return data
        out = {}
        for mode, docs in data.items():
            keep = sorted(docs["author"].unique())[:3]
            sub = docs[docs["author"].isin(keep)]
            sub = sub.groupby(["split", "author"], group_keys=False).head(2).reset_index(drop=True)
            sub["text"] = sub["text"].astype(str).str.slice(0, 600)
            out[mode] = sub
        return out

    def _out_dir(self) -> Path:
        return Path(self.config.output_dir) / ("smoke" if self.smoke else "")

    def _setup_authors(self) -> None:
        cfg = self.config
        authors = set()
        for mode in cfg.grid["mask_mode"]:
            docs = self.data[mode]
            authors.update(docs[docs["split"].isin(cfg.final_train_splits)]["author"].astype(str).unique().tolist())
        self.authors = sorted(authors)
        self.author2id = {a: i for i, a in enumerate(self.authors)}
        self.id2author = {i: a for a, i in self.author2id.items()}

    def _encoder_points(self) -> list:
        pts = list(self.config.encoder_points())
        if not self.smoke:
            return pts
        lg = "last" if "last" in self.config.layer_groups else next(iter(self.config.layer_groups))
        modes = list(dict.fromkeys(p["mask_mode"] for p in pts))
        return [{"mask_mode": m, "chunk_size": 128, "pooling": "mean", "layer_group": lg} for m in modes]

    def _head_points(self) -> list:
        pts = list(self.config.head_points())
        return pts[:4] if self.smoke else pts

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _run_seed(self, run_key: str) -> int:
        """Seed of ONE encoder run: depends on the run itself, NOT on the order of the grid."""
        return int(self.config.seed) + zlib.crc32(run_key.encode()) % 100_000

    def _chunks(self, mode: str, docs: pd.DataFrame, chunk_size: int) -> pd.DataFrame:
        return chunk_documents(docs, self.tokenizer, chunk_size=int(chunk_size), mask_mode=mode, verbose=not self.smoke)

    def _fingerprint(self, p: dict, train_docs, val_docs, svm_books) -> str:
        """Hash of everything that determines the result of an encoder run (used to decide whether to resume it)."""
        cfg = self.config
        payload = {
            "run": p, "layers": cfg.active_layers(p["layer_group"]), "model": cfg.model_name,
            "placeholders": cfg.placeholder_words, "seed": cfg.seed, "svm_ratio": cfg.svm_ratio, "smoke": self.smoke,
            "lora": [cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, list(cfg.lora_target_modules), cfg.classifier_dropout],
            "train": [cfg.train_batch_size, cfg.epochs, cfg.patience, cfg.lr_lora, cfg.lr_head, cfg.weight_decay, cfg.warmup_ratio],
            "svm": [cfg.svm_tol, cfg.svm_max_iter], "heads": self._head_points(), "authors": self.authors,
            "train_docs": sorted(train_docs["doc_id"]), "val_docs": sorted(val_docs["doc_id"]),
            "svm_books": sorted(svm_books),
            "text_sha": hashlib.sha1("".join(pd.concat([train_docs, val_docs])["text"].astype(str)).encode()).hexdigest(),
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    # ------------------------------------------------------------------
    # LoRA encoder: data loaders, training, embedding
    # ------------------------------------------------------------------
    def _make_loader(self, chunks_df: pd.DataFrame, shuffle: bool, batch_size: int, seed: int = 0) -> DataLoader:
        cls_id, sep_id = self.tokenizer.cls_id, self.tokenizer.sep_id
        pad_id = self.tokenizer.tok.pad_token_id or 0
        max_len = int(chunks_df["input_ids"].map(len).max()) + 2
        records = [
            ([cls_id] + list(row.input_ids) + [sep_id], int(self.author2id.get(str(row.author), -1)))
            for row in chunks_df.itertuples(index=False)
        ]

        def collate(batch):
            bs = len(batch)
            seq_len = min(max_len, max(len(x[0]) for x in batch))
            input_ids = np.full((bs, seq_len), pad_id, dtype=np.int64)
            attention_mask = np.zeros((bs, seq_len), dtype=np.int64)
            labels = np.empty(bs, dtype=np.int64)
            for i, (ids, lbl) in enumerate(batch):
                trunc = ids[:seq_len]
                input_ids[i, :len(trunc)] = trunc
                attention_mask[i, :len(trunc)] = 1
                labels[i] = lbl
            return {"input_ids": torch.from_numpy(input_ids), "attention_mask": torch.from_numpy(attention_mask),
                    "labels": torch.from_numpy(labels)}

        gen = torch.Generator().manual_seed(int(seed)) if shuffle else None
        return DataLoader(records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=gen)

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def _eval_encoder_f1(self, encoder: Encoder, loader: DataLoader) -> float:
        encoder.eval()
        preds, gold = [], []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                logits = encoder(batch["input_ids"], batch["attention_mask"])
            preds.append(logits.argmax(dim=-1).cpu())
            gold.append(batch["labels"].cpu())
        if not gold:
            return 0.0
        y, yhat = torch.cat(gold).numpy(), torch.cat(preds).numpy()
        return float(f1_score(y, yhat, labels=sorted(set(y.tolist())), average="macro", zero_division=0))

    def _fit_encoder(self, encoder: Encoder, enc_chunks: pd.DataFrame, val_chunks: pd.DataFrame, seed: int):
        """Train LoRA + temporary linear head; early stopping on chunk-level macro-F1 of VL. -> (encoder, best_f1, epochs_run)."""
        cfg = self.config
        epochs = 1 if self.smoke else cfg.epochs
        train_bs = min(cfg.train_batch_size, max(1, len(enc_chunks)))
        val_bs = min(cfg.embed_batch_size, max(1, len(val_chunks)))

        model = encoder.to(self.device)
        train_loader = self._make_loader(enc_chunks, shuffle=True, batch_size=train_bs, seed=seed)
        val_loader = self._make_loader(val_chunks, shuffle=False, batch_size=val_bs) if len(val_chunks) else None

        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": cfg.lr_lora}, {"params": head_params, "lr": cfg.lr_head}],
            weight_decay=cfg.weight_decay,
        )
        total_steps = max(1, len(train_loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(cfg.warmup_ratio * total_steps), num_training_steps=total_steps)
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1, best_state, bad_epochs, epochs_run = -1.0, None, 0, 0
        for epoch in range(epochs):
            model.train()
            last_loss = 0.0
            for batch in train_loader:
                batch = self._to_device(batch)
                optimizer.zero_grad()
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                    logits = model(batch["input_ids"], batch["attention_mask"])
                    loss = loss_fn(logits.float(), batch["labels"])
                last_loss = float(loss.item())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
            epochs_run = epoch + 1

            val_f1 = self._eval_encoder_f1(model, val_loader) if val_loader is not None else 0.0
            print(f"    [LoRA] epoch={epoch + 1}/{epochs} loss={last_loss:.4f} val_chunk_macro_f1={val_f1:.4f}", flush=True)
            if val_f1 > best_f1:
                best_f1, best_state, bad_epochs = val_f1, model.trainable_state(), 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break
        if best_state is not None:
            model.load_trainable_state(best_state)
        return model, best_f1, epochs_run

    @torch.no_grad()
    def _embed_chunks(self, encoder: Encoder, chunks_df: pd.DataFrame) -> np.ndarray:
        if chunks_df.empty:
            return np.zeros((0, encoder.embedding_dim), dtype=np.float32)
        model = encoder.to(self.device).eval()
        loader = self._make_loader(chunks_df, shuffle=False, batch_size=min(self.config.embed_batch_size, len(chunks_df)))
        embs = []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                z = model.embed(batch["input_ids"], batch["attention_mask"])
            embs.append(z.float().cpu())
        return torch.cat(embs, dim=0).numpy().astype(np.float32)

    def _new_encoder(self, pooling: str, layer_group: str) -> Encoder:
        cfg = self.config
        return Encoder(
            num_authors=len(self.author2id), model_name=cfg.model_name, pooling=pooling,
            layers=cfg.active_layers(layer_group), lora_r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout, target_modules=cfg.lora_target_modules,
            classifier_dropout=cfg.classifier_dropout,
        )

    # ------------------------------------------------------------------
    # One encoder run: LoRA fine-tuning + every head setting scored on VL (resumable)
    # ------------------------------------------------------------------
    def _load_run(self, run_dir: Path, fingerprint: str):
        done = run_dir / "done.json"
        if not (self.config.resume and done.exists()):
            return None
        try:
            if json.loads(done.read_text())["fingerprint"] != fingerprint:
                return None
            if not ((run_dir / "encoder_lora.pt").exists() and (run_dir / "heads.joblib").exists()):
                return None
            return json.loads((run_dir / "rows.json").read_text())
        except Exception:
            return None

    def _train_run(self, p: dict, run_key: str, run_dir: Path, tr_chunks, vl_chunks, svm_books, fingerprint: str) -> list:
        cfg = self.config
        is_svm = tr_chunks["doc_id"].isin(svm_books)
        enc_chunks, svm_chunks = tr_chunks[~is_svm].reset_index(drop=True), tr_chunks[is_svm].reset_index(drop=True)
        if enc_chunks.empty or svm_chunks.empty:
            raise ValueError(f"{run_key}: empty encoder or SVM chunk set (enc={len(enc_chunks)}, svm={len(svm_chunks)})")
        counts = {
            "n_enc_books": int(enc_chunks["doc_id"].nunique()), "n_svm_books": int(svm_chunks["doc_id"].nunique()),
            "n_enc_chunks": len(enc_chunks), "n_svm_chunks": len(svm_chunks),
        }
        print(f"  books/chunks: LoRA {counts['n_enc_books']}/{counts['n_enc_chunks']} | "
              f"SVM {counts['n_svm_books']}/{counts['n_svm_chunks']} "
              f"({100 * counts['n_svm_chunks'] / len(tr_chunks):.0f}% of the training chunks)", flush=True)

        seed = self._run_seed(run_key)
        self._seed_everything(seed)
        encoder = self._new_encoder(p["pooling"], p["layer_group"])
        known_val = vl_chunks[vl_chunks["author"].astype(str).isin(self.author2id)].reset_index(drop=True)
        encoder, best_f1, epochs_run = self._fit_encoder(encoder, enc_chunks, known_val, seed)

        X_svm = self._embed_chunks(encoder, svm_chunks)
        X_vl = self._embed_chunks(encoder, vl_chunks)
        y_svm = svm_chunks["author"].astype(str).to_numpy()
        g_svm, g_vl = svm_chunks["genre"].to_numpy(), vl_chunks["genre"].to_numpy()
        vl_chunk_doc, _, vl_doc_authors = _doc_index(vl_chunks)
        if len(set(y_svm.tolist())) < 2:
            raise ValueError(f"{run_key}: the SVM chunks contain a single author")

        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(encoder.trainable_state(), run_dir / "encoder_lora.pt")
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        feats, heads, rows = {}, {}, []
        for hi, hp in enumerate(self._head_points()):
            key = (bool(hp["center"]), bool(hp["scale_by_genre"]))
            if key not in feats:
                feats[key] = (genre_normalize(X_svm, g_svm, *key), genre_normalize(X_vl, g_vl, *key))
            xs, xv = feats[key]
            full = {**p, "center": key[0], "scale_by_genre": key[1],
                    "l2_normalize": bool(hp["l2_normalize"]), "C": float(hp["C"])}
            clf = build_classifier(full, cfg.svm_tol, cfg.svm_max_iter, cfg.seed)
            clf.fit(xs, y_svm)
            metrics, *_ = evaluate_svm(clf, xv, vl_chunk_doc, vl_doc_authors)
            heads[hi] = clf
            rows.append({**{k: full[k] for k in PARAM_KEYS}, **metrics, "run_key": run_key, "head_idx": hi,
                         "lora_val_chunk_f1": best_f1, "lora_epochs": epochs_run, **counts})
        joblib.dump(heads, run_dir / "heads.joblib")
        (run_dir / "rows.json").write_text(json.dumps(rows, default=str))
        (run_dir / "done.json").write_text(json.dumps({"fingerprint": fingerprint, "seed": seed}))
        return rows

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self) -> "BertAA":
        """1) one LoRA run per encoder setting (resumable); 2) best head setting per condition on VL."""
        if self.data is None:
            raise ValueError("Cannot fit without `data`.")
        cfg = self.config
        out_dir = self._out_dir()
        runs_root = out_dir / "runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._setup_authors()

        points = self._encoder_points()
        n_heads = len(self._head_points())
        print(f"BertAA: {len(points)} LoRA runs x {n_heads} head settings = {len(points) * n_heads} combinations "
              f"(svm_ratio={cfg.svm_ratio}, seed={cfg.seed})")

        split_cache, chunk_cache, all_rows = {}, {}, []
        for i, p in enumerate(points, 1):
            mode, cs = p["mask_mode"], int(p["chunk_size"])
            run_key = f"{mode}__cs{cs}__{p['pooling']}__{p['layer_group']}"
            docs = self.data[mode]
            train_docs = docs[docs["split"].isin(cfg.final_train_splits)]
            val_docs = docs[docs["split"] == "validation"]
            if mode not in split_cache:
                svm_books, report = split_books(train_docs, cfg.svm_ratio, cfg.seed)
                split_cache[mode] = svm_books
                report.to_csv(out_dir / f"books_split_{mode}.csv", index=False)
                print(f"[{mode}] SVM head books: {len(svm_books)}/{len(train_docs)} (requested {cfg.svm_ratio:.0%})\n"
                      f"{report.to_string(index=False)}", flush=True)
            svm_books = split_cache[mode]

            fp = self._fingerprint({**p, "chunk_size": cs}, train_docs, val_docs, svm_books)
            run_dir = runs_root / run_key
            print(f"\n[{i}/{len(points)}] {run_key}", flush=True)
            rows = self._load_run(run_dir, fp)
            if rows is not None:
                print("  resumed from disk (same fingerprint)", flush=True)
            else:
                if (mode, cs) not in chunk_cache:
                    chunk_cache.clear()  # one (mode, chunk_size) at a time: chunk tables are large
                    chunk_cache[(mode, cs)] = (self._chunks(mode, train_docs, cs), self._chunks(mode, val_docs, cs))
                tr_chunks, vl_chunks = chunk_cache[(mode, cs)]
                rows = self._train_run({**p, "chunk_size": cs}, run_key, run_dir, tr_chunks, vl_chunks, svm_books, fp)
            all_rows.extend(rows)
            for r in rows:
                print(f"  {{center={r['center']}, scale={r['scale_by_genre']}, l2={r['l2_normalize']}, C={r['C']}}} -> "
                      f"chunk acc {r['chunk_acc']:.3f} | doc acc {r['doc_acc']:.3f} | doc macro-F1 {r['doc_macro_f1']:.3f}")
            pd.DataFrame(all_rows).to_csv(out_dir / "search_partial.csv", index=False)

        table = pd.DataFrame(all_rows).sort_values(RANK_KEYS, ascending=False, kind="stable").reset_index(drop=True)
        table.to_csv(out_dir / "search_results.csv", index=False)
        self.search_results_ = table

        axes = list(cfg.condition_axes)
        best = table.groupby(axes, sort=True).head(1).sort_values(axes).reset_index(drop=True)
        self.best_params_ = best
        print("\nBest setting per condition on VL:")
        print(best.drop(columns=["head_idx", "n_enc_books", "n_svm_books", "n_enc_chunks", "n_svm_chunks"]).to_string(index=False))

        heads_cache, self.models_ = {}, {}
        for rec in best.to_dict("records"):
            p = _clean_params(rec)
            rk = rec["run_key"]
            if rk not in heads_cache:
                heads_cache[rk] = joblib.load(runs_root / rk / "heads.joblib")
            self.models_[condition_name(p, axes)] = {
                "params": p, "run_key": rk, "clf": heads_cache[rk][int(rec["head_idx"])],
                "encoder_path": runs_root / rk / "encoder_lora.pt",
            }
        return self

    def _score_split(self, split: str) -> dict:
        if not self.models_:
            raise RuntimeError("BertAA has not been fitted or loaded yet.")
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}'; allowed: {SPLITS}")
        results, chunk_cache, emb_cache = {}, {}, {}
        for name, m in self.models_.items():
            p = m["params"]
            mode, cs = p["mask_mode"], int(p["chunk_size"])
            docs = self.data[mode]
            split_docs = docs[docs["split"] == split]
            if split_docs.empty:
                raise ValueError(f"No documents in split '{split}'")
            if (mode, cs) not in chunk_cache:
                chunk_cache[(mode, cs)] = self._chunks(mode, split_docs, cs)
            chunks = chunk_cache[(mode, cs)]
            rk = m["run_key"]
            if rk not in emb_cache:  # conditions sharing one encoder run share its embeddings
                encoder = self._new_encoder(p["pooling"], p["layer_group"])
                encoder.load_trainable_state(torch.load(m["encoder_path"], map_location="cpu"))
                emb_cache[rk] = self._embed_chunks(encoder, chunks)
                del encoder
                gc.collect()
            x = genre_normalize(emb_cache[rk], chunks["genre"].to_numpy(), p["center"], p["scale_by_genre"])
            chunk_doc, doc_ids, doc_authors = _doc_index(chunks)
            metrics, ev_docs, doc_true, doc_pred = evaluate_svm(m["clf"], x, chunk_doc, doc_authors)
            results[name] = {"params": p, "metrics": metrics, "doc_ids": doc_ids[ev_docs],
                             "doc_true": doc_true, "doc_pred": doc_pred}
        return results

    def predict(self, split: str = "test") -> dict:
        """{condition: DataFrame(doc_id, true_author, pred_author)} at document level."""
        return {
            name: pd.DataFrame({"doc_id": r["doc_ids"], "true_author": r["doc_true"], "pred_author": r["doc_pred"]})
            for name, r in self._score_split(split).items()
        }

    def evaluate(self, split: str = "test") -> pd.DataFrame:
        """Same reports as FrozenBert.evaluate: results, confusion matrices, predictions, McNemar vs baseline."""
        results = self._score_split(split)
        tag = "test" if split == "test" else split
        print(f"\n=== {tag.upper()}: evaluate on '{split}' ===")
        mode0 = next(iter(self.data))
        authors = sorted(self.data[mode0]["author"].unique())
        base = condition_name(self.config.baseline, self.config.condition_axes)
        return write_reports(self._out_dir(), tag, split, results, authors, base)

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        conds = {}
        for name, m in self.models_.items():
            d = path / "models" / name
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(m["encoder_path"], d / "encoder_lora.pt")
            joblib.dump(m["clf"], d / "svm.joblib")
            conds[name] = {"params": m["params"], "run_key": m["run_key"]}
        meta = {"config": asdict(self.config), "smoke": self.smoke, "author2id": self.author2id, "conditions": conds}
        (path / "bertaa_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        if self.best_params_ is not None:
            self.best_params_.to_csv(path / "best_params.csv", index=False)
        if self.search_results_ is not None:
            self.search_results_.to_csv(path / "search_results.csv", index=False)

    @classmethod
    def load(cls, path, data=None, config=None) -> "BertAA":
        path = Path(path)
        meta = json.loads((path / "bertaa_meta.json").read_text(encoding="utf-8"))
        if config is None:
            valid = set(LoraConfig.__dataclass_fields__)
            config = LoraConfig(**{k: v for k, v in meta["config"].items() if k in valid})
        if isinstance(config, dict):
            config = LoraConfig(**config)
        if data is None:
            data = {m: read_documents(config.masked_root, m) for m in config.grid["mask_mode"]}
        obj = cls(data, config, smoke=meta.get("smoke", False))
        obj.author2id = {str(k): int(v) for k, v in meta["author2id"].items()}
        obj.authors = sorted(obj.author2id, key=obj.author2id.get)
        obj.id2author = {v: k for k, v in obj.author2id.items()}
        for name, info in meta["conditions"].items():
            d = path / "models" / name
            obj.models_[name] = {
                "params": _clean_params(info["params"]), "run_key": info["run_key"],
                "clf": joblib.load(d / "svm.joblib"), "encoder_path": d / "encoder_lora.pt",
            }
        if (path / "best_params.csv").exists():
            obj.best_params_ = pd.read_csv(path / "best_params.csv", keep_default_na=False)
        return obj
