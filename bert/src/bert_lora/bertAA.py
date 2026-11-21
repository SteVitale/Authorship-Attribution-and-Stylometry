"""BertAA (LoRA fine-tuned BERT + SVM) implementing common.BertModel."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
import itertools

from ..common.bert_interface import BertModel
from ..common.chunking import chunk_documents
from ..common.data import read_documents, SPLITS
from ..common.tokenization import PlaceholderTokenizer
from .config import LoraConfig, load_config
from .encoder import Encoder
from .features import build_features
from .svm_head import SVMHead


def _normalize_data(data, config: LoraConfig) -> dict[str, pd.DataFrame]:
    """Ensure `data` is a dict {mask_mode: docs_df} with columns doc_id, split, author, genre, text."""
    if isinstance(data, dict):
        return data
    if isinstance(data, pd.DataFrame):
        modes = list(config.grid["mask_mode"])
        if "mask_mode" in data.columns:
            return {m: data[data["mask_mode"] == m].reset_index(drop=True) for m in modes}
        return {m: data.copy() for m in modes}
    raise TypeError(f"Unsupported data type {type(data)!r}; expected dict[str, pd.DataFrame] or DataFrame.")


class BertAA(BertModel):
    def __init__(self, data, config: LoraConfig, svm_ratio: float = 0.3, smoke: bool = False):
        super().__init__(data, config)
        if isinstance(config, dict):
            config = LoraConfig(**config)
        self.config = config
        self.svm_ratio = float(svm_ratio)
        self.smoke = bool(smoke)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda"

        self.tokenizer = PlaceholderTokenizer(
            model_name=config.model_name,
            placeholder_words=config.placeholder_words,
        )
        self.data = _normalize_data(data, config)

        self.author2id: dict[str, int] = {}
        self.id2author: dict[int, str] = {}
        # Fitted artifacts per mask_mode:
        # {mask_mode: {"encoder": Encoder, "svm": SVMHead, "params": dict, "val_score": float, "history": list}}
        self.fitted_modes: dict[str, dict] = {}
        self.last_predictions: dict[str, pd.DataFrame] = {}

    def _prepare_chunks(self, docs_df: pd.DataFrame, mask_mode: str, chunk_size: int) -> pd.DataFrame:
        sub = docs_df.copy()
        if self.smoke:
            top_authors = sorted(sub["author"].unique())[:3]
            sub = sub[sub["author"].isin(top_authors)].copy()
            # Keep at most 2 docs per (split, author) in smoke mode for fast execution
            sub = (
                sub.groupby(["split", "author"], group_keys=False)
                .head(2)
                .reset_index(drop=True)
            )
            if "text" in sub.columns:
                sub["text"] = sub["text"].astype(str).str.slice(0, 600)

        chunks_df = chunk_documents(
            sub,
            tokenizer=self.tokenizer,
            chunk_size=int(chunk_size),
            mask_mode=mask_mode,
            verbose=not self.smoke,
        )
        if self.smoke and len(chunks_df) > 24:
            chunks_df = chunks_df.groupby("author", group_keys=False).head(8).reset_index(drop=True)
        return chunks_df

    def _split_enc_svm_chunks(self, train_chunks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split training chunks by doc_id so encoder fine-tuning and SVM head do not share books."""
        doc_ids = sorted(train_chunks["doc_id"].unique())
        if len(doc_ids) < 2:
            return train_chunks, train_chunks

        rng = np.random.default_rng(self.config.seed)
        doc_to_author = train_chunks.groupby("doc_id")["author"].first().to_dict()
        svm_docs = set()

        for author in sorted(set(doc_to_author.values())):
            a_docs = [d for d in doc_ids if doc_to_author[d] == author]
            if len(a_docs) >= 2:
                n_svm = max(1, min(len(a_docs) - 1, int(round(len(a_docs) * self.svm_ratio))))
                chosen = rng.choice(a_docs, size=n_svm, replace=False)
                svm_docs.update(chosen.tolist())

        if not svm_docs:
            n_svm = max(1, min(len(doc_ids) - 1, int(round(len(doc_ids) * self.svm_ratio))))
            svm_docs.update(rng.choice(doc_ids, size=n_svm, replace=False).tolist())

        svm_df = train_chunks[train_chunks["doc_id"].isin(svm_docs)].reset_index(drop=True)
        enc_df = train_chunks[~train_chunks["doc_id"].isin(svm_docs)].reset_index(drop=True)
        if enc_df.empty or svm_df.empty:
            return train_chunks, train_chunks
        return enc_df, svm_df

    def _make_loader(self, chunks_df: pd.DataFrame, shuffle: bool, batch_size: int) -> DataLoader:
        cls_id = self.tokenizer.cls_id
        sep_id = self.tokenizer.sep_id
        pad_id = self.tokenizer.tok.pad_token_id or 0
        max_len = int(chunks_df["input_ids"].map(len).max()) + 2

        records = [
            (
                [cls_id] + list(row.input_ids) + [sep_id],
                int(self.author2id[str(row.author)]),
            )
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
                input_ids[i, : len(trunc)] = trunc
                attention_mask[i, : len(trunc)] = 1
                labels[i] = lbl
            return {
                "input_ids": torch.from_numpy(input_ids),
                "attention_mask": torch.from_numpy(attention_mask),
                "labels": torch.from_numpy(labels),
            }

        return DataLoader(records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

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
        return float(
            f1_score(
                torch.cat(gold).numpy(),
                torch.cat(preds).numpy(),
                average="macro",
                zero_division=0,
            )
        )

    def _fit_encoder(self, encoder: Encoder, enc_chunks: pd.DataFrame, val_chunks: pd.DataFrame) -> Encoder:
        cfg = self.config
        epochs = 1 if self.smoke else cfg.epochs
        train_bs = min(cfg.train_batch_size, max(1, len(enc_chunks)))
        val_bs = min(cfg.embed_batch_size, max(1, len(val_chunks)))

        model = encoder.to(self.device)
        train_loader = self._make_loader(enc_chunks, shuffle=True, batch_size=train_bs)
        val_loader = self._make_loader(val_chunks, shuffle=False, batch_size=val_bs)

        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": cfg.lr_lora},
                {"params": head_params, "lr": cfg.lr_head},
            ],
            weight_decay=cfg.weight_decay,
        )
        total_steps = max(1, len(train_loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(cfg.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1 = -1.0
        best_state = None
        bad_epochs = 0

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

            val_f1 = self._eval_encoder_f1(model, val_loader)
            print(f"[BertAA][LoRA] epoch={epoch + 1}/{epochs} loss={last_loss:.4f} val_macro_f1={val_f1:.4f}")
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = model.trainable_state()
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

        if best_state is not None:
            model.load_trainable_state(best_state)
        return model

    @torch.no_grad()
    def _embed_chunks(self, encoder: Encoder, chunks_df: pd.DataFrame) -> np.ndarray:
        if chunks_df.empty:
            return np.zeros((0, encoder.embedding_dim), dtype=np.float32)
        model = encoder.to(self.device).eval()
        loader = self._make_loader(
            chunks_df,
            shuffle=False,
            batch_size=min(self.config.embed_batch_size, len(chunks_df)),
        )
        embs = []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                z = model.embed(batch["input_ids"], batch["attention_mask"])
            embs.append(z.float().cpu())
        return torch.cat(embs, dim=0).numpy()

    def _scores_to_author_labels(self, svm: SVMHead, scores: np.ndarray) -> np.ndarray:
        classes = svm.clf.classes_
        return np.array([self.id2author[int(classes[idx])] for idx in scores.argmax(axis=1)])

    def _aggregate_doc_predictions(self, chunks_df: pd.DataFrame, chunk_scores: np.ndarray, svm: SVMHead) -> pd.DataFrame:
        """Aggregate chunk decision scores by doc_id (mean) to predict document author."""
        score_cols = [f"s_{i}" for i in range(chunk_scores.shape[1])]
        work = pd.DataFrame(chunk_scores, columns=score_cols)
        work["doc_id"] = chunks_df["doc_id"].to_numpy()
        work["true_author"] = chunks_df["author"].astype(str).to_numpy()

        agg = work.groupby("doc_id", sort=False).agg(
            {
                **{col: "mean" for col in score_cols},
                "true_author": lambda s: s.mode().iloc[0],
            }
        ).reset_index()

        doc_scores = agg[score_cols].to_numpy()
        agg["pred_author"] = self._scores_to_author_labels(svm, doc_scores)
        return agg[["doc_id", "true_author", "pred_author"]]

    def fit(self) -> "BertAA":
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        all_authors = set()
        for mode in cfg.grid["mask_mode"]:
            docs = self.data[mode]
            train_docs = docs[docs["split"].isin(cfg.final_train_splits)]
            all_authors.update(train_docs["author"].astype(str).unique().tolist())

        authors = sorted(all_authors)
        if self.smoke:
            authors = authors[:3]
        self.author2id = {a: i for i, a in enumerate(authors)}
        self.id2author = {i: a for a, i in self.author2id.items()}

        grid = cfg.grid
        chunk_sizes = [128] if self.smoke else [int(c) for c in grid["chunk_size"]]
        poolings = ["mean"] if self.smoke else list(grid["pooling"])
        layer_groups = ["last"] if self.smoke else list(grid["layer_group"])

        head_configs = list(cfg.head_grid_configs())
        if self.smoke:
            head_configs = head_configs[:2]

        self.fitted_modes = {}

        for mode in grid["mask_mode"]:
            docs = self.data[mode]
            train_docs = docs[docs["split"].isin(cfg.final_train_splits)].copy()
            val_docs = docs[docs["split"] == "validation"].copy()

            best_overall = None

            for cs, pooling, lg in itertools.product(chunk_sizes, poolings, layer_groups):
                tr_chunks = self._prepare_chunks(train_docs, mode, cs)
                vl_chunks = self._prepare_chunks(val_docs, mode, cs)

                tr_chunks = tr_chunks[tr_chunks["author"].astype(str).isin(self.author2id)].reset_index(drop=True)
                vl_chunks = vl_chunks[vl_chunks["author"].astype(str).isin(self.author2id)].reset_index(drop=True)
                if tr_chunks.empty or vl_chunks.empty:
                    continue

                enc_chunks, svm_chunks = self._split_enc_svm_chunks(tr_chunks)

                encoder = Encoder(
                    num_authors=len(self.author2id),
                    model_name=cfg.model_name,
                    pooling=pooling,
                    layers=cfg.active_layers(lg),
                    lora_r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    target_modules=cfg.lora_target_modules,
                    classifier_dropout=cfg.classifier_dropout,
                )
                self._fit_encoder(encoder, enc_chunks, vl_chunks)

                X_svm = self._embed_chunks(encoder, svm_chunks)
                y_svm = np.array([self.author2id[str(a)] for a in svm_chunks["author"]])
                g_svm = svm_chunks["genre"].to_numpy()

                X_val = self._embed_chunks(encoder, vl_chunks)
                y_val = np.array([self.author2id[str(a)] for a in vl_chunks["author"]])
                g_val = vl_chunks["genre"].to_numpy()

                for hp in head_configs:
                    svm = SVMHead(
                        kernel=cfg.svm_kernel,
                        C_grid=grid["C"],
                        class_weight=cfg.svm_class_weight,
                        standardize=cfg.svm_standardize,
                        max_iter=cfg.svm_max_iter,
                        tol=cfg.svm_tol,
                        seed=cfg.seed,
                    )
                    X_tr_feat = build_features(X_svm, g_svm, **hp)
                    X_vl_feat = build_features(X_val, g_val, **hp)
                    svm.fit(X_tr_feat, y_svm, X_vl_feat, y_val)

                    val_scores = svm.decision_function(X_vl_feat)
                    val_doc_df = self._aggregate_doc_predictions(vl_chunks, val_scores, svm)
                    doc_macro_f1 = float(
                        f1_score(
                            val_doc_df["true_author"],
                            val_doc_df["pred_author"],
                            average="macro",
                            zero_division=0,
                        )
                    )
                    doc_acc = float(
                        balanced_accuracy_score(
                            val_doc_df["true_author"],
                            val_doc_df["pred_author"],
                        )
                    )
                    score_tuple = (doc_macro_f1, doc_acc, float(svm.val_score or 0.0))

                    candidate = {
                        "encoder": encoder,
                        "svm": svm,
                        "params": {
                            "mask_mode": mode,
                            "chunk_size": int(cs),
                            "pooling": pooling,
                            "layer_group": lg,
                            "center": hp["center"],
                            "scale_by_genre": hp["scale_by_genre"],
                            "l2_normalize": hp["l2_normalize"],
                            "C": svm.best_C,
                        },
                        "val_doc_macro_f1": doc_macro_f1,
                        "val_doc_acc": doc_acc,
                        "history": svm.history,
                    }

                    if best_overall is None or score_tuple > best_overall[0]:
                        best_overall = (score_tuple, candidate)

            if best_overall is not None:
                self.fitted_modes[mode] = best_overall[1]
                print(
                    f"[BertAA][SELECTED] mode={mode} params={best_overall[1]['params']} "
                    f"val_doc_macro_f1={best_overall[1]['val_doc_macro_f1']:.4f}"
                )

        return self

    def predict(self, split: str = "test") -> dict[str, pd.DataFrame]:
        if not self.fitted_modes:
            raise RuntimeError("BertAA has not been fitted or loaded yet.")
        if split not in SPLITS:
            raise ValueError(f"Unknown split '{split}'; allowed: {SPLITS}")

        predictions: dict[str, pd.DataFrame] = {}
        for mode, bundle in self.fitted_modes.items():
            params = bundle["params"]
            encoder: Encoder = bundle["encoder"]
            svm: SVMHead = bundle["svm"]

            docs = self.data[mode]
            split_docs = docs[docs["split"] == split].copy()
            chunks_df = self._prepare_chunks(split_docs, mode, params["chunk_size"])
            chunks_df = chunks_df[chunks_df["author"].astype(str).isin(self.author2id)].reset_index(drop=True)

            X = self._embed_chunks(encoder, chunks_df)
            X_feat = build_features(
                X,
                genres=chunks_df["genre"].to_numpy(),
                center=params["center"],
                scale_by_genre=params["scale_by_genre"],
                l2_normalize=params["l2_normalize"],
            )
            chunk_scores = svm.decision_function(X_feat)
            doc_preds = self._aggregate_doc_predictions(chunks_df, chunk_scores, svm)
            predictions[mode] = doc_preds

        self.last_predictions = predictions
        return predictions

    def evaluate(self, split: str = "test") -> pd.DataFrame:
        preds_by_mode = self.predict(split=split)
        out_dir = Path(self.config.output_dir) / ("smoke" if self.smoke else "")
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_rows = []
        for mode, df_pred in preds_by_mode.items():
            doc_acc = float(balanced_accuracy_score(df_pred["true_author"], df_pred["pred_author"]))
            doc_macro_f1 = float(
                f1_score(
                    df_pred["true_author"],
                    df_pred["pred_author"],
                    average="macro",
                    zero_division=0,
                )
            )
            pred_csv = out_dir / f"predictions_{split}_{mode}.csv"
            df_pred.to_csv(pred_csv, index=False)

            row = {
                "mask_mode": mode,
                "split": split,
                "n_docs": len(df_pred),
                "doc_acc": doc_acc,
                "doc_macro_f1": doc_macro_f1,
                **self.fitted_modes[mode]["params"],
            }
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        summary_csv = out_dir / f"summary_{split}.csv"
        summary_df.to_csv(summary_csv, index=False)
        print(f"[BertAA][EVALUATE] split={split} saved to {summary_csv}")
        print(summary_df.to_string(index=False))
        return summary_df

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.mkdir(parents=True, exist_ok=True)

        modes_meta = {}
        for mode, bundle in self.fitted_modes.items():
            mode_dir = out_path / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            torch.save(bundle["encoder"].trainable_state(), mode_dir / "encoder_lora.pt")
            bundle["svm"].save(mode_dir / "svm.joblib")
            modes_meta[mode] = {
                "params": bundle["params"],
                "val_doc_macro_f1": bundle.get("val_doc_macro_f1"),
                "val_doc_acc": bundle.get("val_doc_acc"),
                "history": bundle.get("history", []),
            }

        meta = {
            "config": asdict(self.config),
            "svm_ratio": self.svm_ratio,
            "smoke": self.smoke,
            "author2id": self.author2id,
            "modes": modes_meta,
        }
        (out_path / "bertaa_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, data=None, config=None) -> "BertAA":
        in_path = Path(path)
        meta = json.loads((in_path / "bertaa_meta.json").read_text(encoding="utf-8"))

        cfg = config if config is not None else LoraConfig(**meta["config"])
        if isinstance(cfg, dict):
            cfg = LoraConfig(**cfg)

        if data is None:
            data = {m: read_documents(cfg.masked_root, m) for m in cfg.grid["mask_mode"]}

        obj = cls(
            data=data,
            config=cfg,
            svm_ratio=meta.get("svm_ratio", 0.3),
            smoke=meta.get("smoke", False),
        )
        obj.author2id = {str(k): int(v) for k, v in meta["author2id"].items()}
        obj.id2author = {int(v): str(k) for k, v in meta["author2id"].items()}

        obj.fitted_modes = {}
        for mode, m_info in meta.get("modes", {}).items():
            mode_dir = in_path / mode
            params = m_info["params"]
            encoder = Encoder(
                num_authors=len(obj.author2id),
                model_name=cfg.model_name,
                pooling=params["pooling"],
                layers=cfg.active_layers(params["layer_group"]),
                lora_r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_target_modules,
                classifier_dropout=cfg.classifier_dropout,
            )
            encoder.load_trainable_state(torch.load(mode_dir / "encoder_lora.pt", map_location="cpu"))
            svm = SVMHead.load(mode_dir / "svm.joblib")
            obj.fitted_modes[mode] = {
                "encoder": encoder,
                "svm": svm,
                "params": params,
                "val_doc_macro_f1": m_info.get("val_doc_macro_f1"),
                "val_doc_acc": m_info.get("val_doc_acc"),
                "history": m_info.get("history", []),
            }

        return obj
