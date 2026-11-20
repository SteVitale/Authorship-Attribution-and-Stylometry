import json
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from transformers import get_linear_schedule_with_warmup
import numpy as np
import pandas as pd

from .bert_interface import BertModel # [GEMINI] Inherit from BertModel interface
from .berta_config import BertAAConfig # [GEMINI] Use BertAAConfig dataclass aligned with Config
from .encoder import Encoder
from .svm_head import SVMHead


def _genre_normalize(X, genres, center=False, scale_by_genre=False, eps=1e-8):
    """Subtracts the mean embedding of each genre (and optionally divides by its std)."""
    if scale_by_genre and not center:
        raise ValueError("scale_by_genre requires center=True")
    if not center or genres is None:
        return X
    X_out = np.array(X, dtype=np.float64, copy=True) # copy: never modify the caller's embeddings
    g_arr = np.asarray(genres)
    for g in np.unique(g_arr):
        idx = g_arr == g
        X_out[idx] -= X_out[idx].mean(axis=0)
        if scale_by_genre:
            X_out[idx] /= X_out[idx].std(axis=0) + eps
    return X_out


def _unit_norm(X, eps=1e-12):
    """Unit-length vectors: only the direction (angle) of the embedding is kept."""
    X_arr = np.asarray(X, dtype=np.float64)
    return X_arr / (np.linalg.norm(X_arr, axis=1, keepdims=True) + eps)


def _build_features(X, genres=None, center=False, scale_by_genre=False, l2_normalize=False):
    """center -> scale_by_genre -> l2_normalize (same order as the research space)."""
    feats = _genre_normalize(X, genres, center=center, scale_by_genre=scale_by_genre)
    return _unit_norm(feats) if l2_normalize else feats


class BertAAPipeline(BertModel): # [GEMINI] Implements BertModel (fit, predict, evaluate, save, load)
    def __init__(self, config):
        super().__init__(config)
        if isinstance(config, dict):
            config = BertAAConfig(**config)
        self.config = config
        self.label_col = config.label_col
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda" # automatic mixed precision (when possible use FP16 instead of FP32)
        self.encoder = None
        self.svm = SVMHead(
            kernel=config.svm_kernel,
            C_grid=config.grid["C"],
            class_weight=config.svm_class_weight,
            standardize=config.svm_standardize,
            max_iter=config.svm_max_iter,
            tol=config.svm_tol,
            seed=config.seed,
        )
        self.author2id = None
        self.head_params = {} # [NEW] best (center, scale_by_genre, l2_normalize) combination, chosen on validation
        self.head_rows = []   # [NEW] one row per (center, scale_by_genre, l2_normalize, C): validation macro accuracy of the whole head grid

    def _loader(self, df, shuffle, batch_size):
        """
        Function to transform the dataframe in a DataLoader object.
        """
        records = df[["text", self.label_col]].to_dict("records")
        tokenizer = self.encoder.tokenizer
        max_len = self.config.max_length # [CHANGED] chunk_size + 2 ([CLS] and [SEP])

        def collate(batch):
            encoding = tokenizer([record["text"] for record in batch],
                                 truncation=True, # truncate text with length higher than max defined
                                 max_length=max_len,
                                 padding=True,
                                 return_tensors="pt")
            encoding["labels"] = torch.tensor([self.author2id[record[self.label_col]] for record in batch])
            return encoding
        return DataLoader(records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate) # wrapper for the dataset handler

    def _to_device(self, batch):
        """
        Function to load the batch into the device used for the computation.
        """
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad() # avoid computing gradients
    def _val_f1(self, loader):
        self.encoder.eval() # avoid using dropout
        preds, gold = [], []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                logits = self.encoder(batch["input_ids"], batch["attention_mask"])
            preds.append(logits.argmax(-1).cpu()) # take the author with higher logits
            gold.append(batch["labels"].cpu())
        return f1_score(torch.cat(gold), torch.cat(preds), average="macro", zero_division=0)

    def _fit_encoder(self, train_df, val_df):
        """
        Function to update the weights for the encoder using LoRA.
        """
        cfg = self.config
        model = self.encoder.to(self.device)
        train_loader = self._loader(train_df, True, cfg.train_batch_size)
        val_loader = self._loader(val_df, False, cfg.embed_batch_size) # in validation uses eval(), so it's faster

        head_params = list(model.classifier.parameters()) # params for the classification heads
        head_ids = {id(p) for p in head_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids] # params for lora
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": cfg.lr_lora},
            {"params": head_params, "lr": cfg.lr_head}
        ], weight_decay=cfg.weight_decay)
        total = max(1, len(train_loader) * cfg.epochs)
        sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total) # warm up for the first 10% of steps and then decreases linearly
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1, best_state, bad = -1.0, None, 0
        last_loss = 0.0
        for epoch in range(cfg.epochs):
            model.train()
            for batch in train_loader:
                batch = self._to_device(batch)
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                    logits = model(batch["input_ids"], batch["attention_mask"]) # get classification
                    loss = loss_fn(logits.float(), batch["labels"]) # get the loss for the current epoch
                last_loss = float(loss.item())
                opt.zero_grad()
                scaler.scale(loss).backward() # compute scaled loss
                scaler.unscale_(opt) # return to original scale of the loss
                nn.utils.clip_grad_norm_(model.parameters(), 1.0) # clip to 1.0
                scaler.step(opt) # update params
                scaler.update() # update gradscaler
                sched.step() # update learning rate
            f1 = self._val_f1(val_loader)
            print(f"[TRAINING] [ENCODER] epoch={epoch+1} loss={last_loss:.4f} val macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_state, bad = f1, model.trainable_state(), 0
            else: # if the model does not get better for patience epochs, stop the training and load the best model
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            model.load_trainable_state(best_state)

    @torch.no_grad()
    def _embed(self, df):
        """
        Function to return embeddings for the dataframe
        """
        model = self.encoder.to(self.device).eval()
        loader = self._loader(df, False, self.config.embed_batch_size)
        X, y = [], []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                z = model.embed(batch["input_ids"], batch["attention_mask"])
            X.append(z.float().cpu())
            y.append(batch["labels"].cpu())
        return torch.cat(X).numpy(), torch.cat(y).numpy() # return embeddings in numpy vectors

    def _get_genres(self, df):
        gcol = self.config.genre_col
        return df[gcol].to_numpy() if gcol in df.columns else None

    def fit(self, train_df, val_df) -> None:
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        labels = sorted(int(a) for a in train_df[self.label_col].unique())
        self.author2id = {a: i for i, a in enumerate(labels)}
        self.encoder = Encoder(
            num_authors=len(labels),
            model_name=cfg.model_name,
            pooling=cfg.pooling,
            layers=cfg.active_layers,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            classifier_dropout=cfg.classifier_dropout,
        )

        sub_col = cfg.subsplit_col
        if sub_col in train_df.columns: # in case lora training and svm training are splitted (better in theory)
            enc_df = train_df[train_df[sub_col] == "encoder"]
            svm_df = train_df[train_df[sub_col] == "svm"]
        else:
            print("[WARN] no 'subsplit'. LoRA and SVM use the same books. Possible data leakage.")
            enc_df = svm_df = train_df

        self._fit_encoder(enc_df, val_df)

        # [CHANGED] stage 2 now searches the head part of the research space (center, scale_by_genre, l2_normalize, C).
        # The embeddings are computed ONCE here and reused for every combination, so the grid costs seconds, not a new fine-tuning.
        X, y = self._embed(svm_df)
        X_valid, y_valid = self._embed(val_df)
        g_train = self._get_genres(svm_df)   # [NEW] genre of each chunk, needed by the per-genre normalization
        g_valid = self._get_genres(val_df)

        self.head_rows, best = [], None
        for hp in cfg.head_grid_configs(): # [NEW] only valid combinations (scale_by_genre needs center)
            head = SVMHead(
                kernel=cfg.svm_kernel,
                C_grid=cfg.grid["C"],
                class_weight=cfg.svm_class_weight,
                standardize=cfg.svm_standardize,
                max_iter=cfg.svm_max_iter,
                tol=cfg.svm_tol,
                seed=cfg.seed,
            )
            head.fit(_build_features(X, g_train, **hp), y,
                     _build_features(X_valid, g_valid, **hp), y_valid) # also chooses best values of C hyperparam
            self.head_rows += [{**hp, "C": C, "val_macro_acc": s} for C, s in head.history] # [NEW] keep every row for the results table
            print(f"[VALIDATION] [HEAD] {hp} -> best C={head.best_C} val macro-acc={head.val_score:.4f}")
            if best is None or head.val_score > best[0]: # keep the combination with the best validation macro accuracy
                best = (head.val_score, hp, head)
        _, self.head_params, self.svm = best # [CHANGED] before: a single self.svm.fit(X, y, X_valid, y_valid)

    def predict_scores(self, df):
        """
        Function to compute the SVM points per chunk. Shape: [n_chunk, n_authors].
        """
        X, _ = self._embed(df)
        # [CHANGED] apply the selected head transformation. The genre statistics come from the embeddings of df itself (no author label used),
        # so df must contain a 'genre' column and ideally a whole split (a few chunks give noisy statistics).
        X = _build_features(X, self._get_genres(df), **self.head_params)
        return self.svm.decision_function(X) # return the relative distance with respect to the decisional frontier

    def _scores_to_labels(self, scores):
        id2a = {i: a for a, i in self.author2id.items()}
        cols = self.svm.clf.classes_
        return np.array([id2a[int(cols[i])] for i in scores.argmax(1)])

    def predict(self, test_df) -> tuple: # [GEMINI] Aligned signature and return tuple (preds, scores) with BertModel
        scores = self.predict_scores(test_df)
        return self._scores_to_labels(scores), scores

    def evaluate(self, test_df) -> dict: # [GEMINI] Returns chunk_accuracy, doc_accuracy, macro_f1 per BertModel
        y_pred, scores = self.predict(test_df)
        y_true = test_df[self.label_col].to_numpy()
        out = {
            "chunk_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "doc_accuracy": None,
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "n_samples": len(test_df),
            "classification_report": classification_report(y_true, y_pred, zero_division=0),
        }
        doc_col = self.config.doc_col
        if doc_col in test_df.columns:
            doc = test_df[doc_col].to_numpy()
            books = pd.DataFrame(scores).groupby(doc).mean() # mean of points for each chunk of a book
            gold = pd.Series(y_true).groupby(doc).agg(lambda s: s.mode().iloc[0])
            out["doc_accuracy"] = float(balanced_accuracy_score(gold, self._scores_to_labels(books.to_numpy())))
            out["n_docs"] = len(books)
        return out

    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.trainable_state(), path / "encoder.pt")
        self.svm.save(path / "svm.joblib")
        # [CHANGED] meta also stores the selected head combination and the whole head grid
        meta = {"cfg": asdict(self.config), "author2id": {str(a): i for a, i in self.author2id.items()},
                "head_params": self.head_params, "head_rows": self.head_rows}
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        cfg = BertAAConfig(**meta["cfg"])
        obj = cls(cfg)
        obj.author2id = {int(a): i for a, i in meta["author2id"].items()}
        obj.head_params = meta["head_params"] # [NEW]
        obj.head_rows = meta["head_rows"]     # [NEW]
        obj.encoder = Encoder(
            num_authors=len(obj.author2id),
            model_name=cfg.model_name,
            pooling=cfg.pooling,
            layers=cfg.active_layers,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            classifier_dropout=cfg.classifier_dropout,
        )
        obj.encoder.load_trainable_state(torch.load(path / "encoder.pt", map_location="cpu"))
        obj.svm = SVMHead.load(path / "svm.joblib")
        return obj