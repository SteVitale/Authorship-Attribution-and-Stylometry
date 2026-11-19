import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from transformers import get_linear_schedule_with_warmup
from src.models.base import AuthorshipModel
from .encoder import Encoder
from .svm_head import SVMHead
from .features import build_features, iter_head_configs # [NEW] per-genre centering / scaling / L2 normalization + valid head combinations
import numpy as np
import pandas as pd


class BertAAPipeline:
    def __init__(self, config):
        self.config = config
        self.label_col = config.get("label_col", "target")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda" # automatic mixed precision (when possible use FP16 instead of FP32)
        self.encoder = None
        self.svm = SVMHead(**config.get("svm", {}))
        self.author2id = None
        self.head_params = {} # [NEW] best (center, scale_by_genre, l2_normalize) combination, chosen on validation
        self.head_rows = []   # [NEW] one row per (center, scale_by_genre, l2_normalize, C): validation macro accuracy of the whole head grid


    def _loader(self, df, shuffle, batch_size):
        """
        Function to transform the dataframe in a DataLoader object.
        """
        records = df[["text", self.label_col]].to_dict("records")
        tokenizer = self.encoder.tokenizer
        max_len = self.config["max_length"] # [CHANGED] now set by get_cfg as chunk_size + 2 (the [CLS] and [SEP] tokens)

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
        return f1_score(torch.cat(gold), torch.cat(preds), average="macro")

    def _fit_encoder(self, train_df, val_df):
        """
        Function to update the weights for the encoder using LoRA.
        """
        t = self.config["train"]
        model = self.encoder.to(self.device)
        train_loader = self._loader(train_df, True, t["batch_size"])
        val_loader = self._loader(val_df, False, t["batch_size"]*2) # in validation uses eval(), so it's faster

        head_params = list(model.classifier.parameters()) # params for the classification heads
        head_ids = {id(p) for p in head_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids] # params for lora
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": t["lr_lora"]},
            {"params": head_params, "lr": t["lr_head"]}
        ], weight_decay=t["weight_decay"])
        total = len(train_loader) * t["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(0.1*total), total) # warm up for the first 10% of steps and then decreases linearly
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1, best_state, bad = -1.0, None, 0
        for epoch in range(t["epochs"]):
            model.train()
            for batch in train_loader:
                batch = self._to_device(batch)
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                    logits = model(batch["input_ids"], batch["attention_mask"]) # get classification
                loss = loss_fn(logits.float(), batch["labels"]) # get the loss for the current epoch
                opt.zero_grad()
                scaler.scale(loss).backward() # compute scaled loss
                scaler.unscale_(opt) # return to original scale of the loss
                nn.utils.clip_grad_norm_(model.parameters(), 1.0) # clip to 1.0
                scaler.step(opt) # update params
                scaler.update() # update gradscaler
                sched.step() # update learning rate
            f1 = self._val_f1(val_loader)
            print(f"[TRAINING] [ENCODER] epoch={epoch+1} loss={loss.item():.4f} val macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_state, bad = f1, model.trainable_state(), 0
            else: # if the model does not get better for patience epochs, stop the training and load the best model
                bad += 1
                if bad >= t["patience"]:
                    break
        model.load_trainable_state(best_state)

    @torch.no_grad()
    def _embed(self, df):
        """
        Function to return embeddings for the dataframe
        """
        model = self.encoder.to(self.device).eval()
        loader = self._loader(df, False, self.config["train"]["batch_size"]*2)
        X, y = [], []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                z = model.embed(batch["input_ids"], batch["attention_mask"])
            X.append(z.float().cpu())
            y.append(batch["labels"].cpu())
        return torch.cat(X).numpy(), torch.cat(y).numpy() # return embeddings in numpy vectors

    def fit(self, train_df, val_df):
        torch.manual_seed(self.config.get("seed", 42))
        labels = sorted(int(a) for a in train_df[self.label_col].unique())
        self.author2id = {a: i for i, a in enumerate(labels)}
        self.encoder = Encoder(num_authors=len(labels), **self.config["encoder"])

        if "subsplit" in train_df.columns: # in case lora training and svm training are splitted (better in theory)
            enc_df = train_df[train_df.subsplit == "encoder"]
            svm_df = train_df[train_df.subsplit == "svm"]
        else:
            print("[WARN] no 'subsplit'. LoRA and SVM use the same books. Possible data leakage.")
            enc_df = svm_df = train_df

        self._fit_encoder(enc_df, val_df)

        # [CHANGED] stage 2 now searches the head part of the research space (center, scale_by_genre, l2_normalize, C).
        # The embeddings are computed ONCE here and reused for every combination, so the grid costs seconds, not a new fine-tuning.
        X, y = self._embed(svm_df)
        X_valid, y_valid = self._embed(val_df)
        g_train = svm_df["genre"].to_numpy()   # [NEW] genre of each chunk, needed by the per-genre normalization
        g_valid = val_df["genre"].to_numpy()

        self.head_rows, best = [], None
        for hp in iter_head_configs(self.config["head_space"]): # [NEW] only valid combinations (scale_by_genre needs center)
            head = SVMHead(**self.config["svm"])
            head.fit(build_features(X, g_train, **hp), y,
                     build_features(X_valid, g_valid, **hp), y_valid) # also chooses best values of C hyperparam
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
        X = build_features(X, df["genre"].to_numpy(), **self.head_params)
        return self.svm.decision_function(X) # return the relative distance with respect to the decisional frontier

    def _scores_to_labels(self, scores):
        id2a = {i: a for a, i in self.author2id.items()}
        cols = self.svm.clf.classes_
        return np.array([id2a[int(cols[i])] for i in scores.argmax(1)])

    def predict(self, df):
        scores = self.predict_scores(df)
        return self._scores_to_labels(scores), scores

    def evaluate(self, df):
        y_pred, scores = self.predict(df)
        y_true = df[self.label_col].to_numpy()
        out = {
            "n_samples": len(df),
            "macro_accuracy": balanced_accuracy_score(y_true, y_pred),
            "classification_report": classification_report(y_true, y_pred, zero_division=0)
        }
        if "doc_id" in df.columns:
            doc = df["doc_id"].to_numpy()
            books = pd.DataFrame(scores).groupby(doc).mean() # mean of points for each chunk of a book
            gold = pd.Series(y_true).groupby(doc).mean()
            out["book_macro_accuracy"] = balanced_accuracy_score(gold, self._scores_to_labels(books.to_numpy()))
            out["n_books"] = len(books)
        return out

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.trainable_state(), path / "encoder.pt")
        self.svm.save(path / "svm.joblib")
        # [CHANGED] meta also stores the selected head combination and the whole head grid
        meta = {"cfg": self.config, "author2id": {str(a): i for a, i in self.author2id.items()},
                "head_params": self.head_params, "head_rows": self.head_rows}
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        obj = cls(meta["cfg"])
        obj.author2id = {int(a): i for a, i in meta["author2id"].items()}
        obj.head_params = meta["head_params"] # [NEW]
        obj.head_rows = meta["head_rows"]     # [NEW]
        obj.encoder = Encoder(num_authors=len(obj.author2id), **obj.config["encoder"])
        obj.encoder.load_trainable_state(torch.load(path / "encoder.pt", map_location="cpu"))
        obj.svm = SVMHead.load(path / "svm.joblib")
        return obj