import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup
from src.models.base import AuthorshipModel
from .encoder import Encoder
from .svm_head import SVMHead


class BertAAPipeline(AuthorshipModel):
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_amp = self.device == "cuda"
        self.encoder = None
        self.svm = SVMHead(**config.get("svm", {}))
        self.author2id = None


    def _loader(self, df, shuffle, batch_size):
        """
        Function to transform the dataframe in a DataLoader object.
        """
        records = df[["text", "author"]].to_dict("records")
        tokenizer = self.encoder.tokenizer
        max_len = self.config["max_length"]

        def collate(batch):
            encoding = tokenizer([record["text"] for record in batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            encoding["labels"] = torch.tensor([self.author2id[record["author"]] for record in batch])
            return encoding
        return DataLoader(records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    def _to_device(self, batch):
        """
        Function to load the batch into the device used for the computation.
        """
        return {k: v.to(self.device) for k, v in batch.items()}


    @torch.no_grad()
    def _val_f1(self, loader):
        self.encoder.eval()
        preds, gold = [], []
        for batch in loader:
            batch = self._to_device(batch)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                logits = self.encoder(batch["input_ids"], batch["attention_mask"])
            preds.append(logits.argmax(-1).cpu())
            gold.append(batch["labels"].cpu())
        return f1_score(torch.cat(gold), torch.cat(preds), average="macro")

    def _fit_encoder(self, train_df, val_df):
        """
        Function to update the weights for the encoder using LoRA.
        """
        t = self.config["train"]
        model = self.encoder.to(self.device)
        train_loader = self._loader(train_df, True, t["batch_size"])
        val_loader = self._loader(val_df, False, t["batch_size"]*2)

        head_params = list(model.classifier.parameters()) # params for the classification heads
        head_ids = {id(p) for p in head_params}
        lora_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids] # params for lora
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": t["lr_lora"]},
            {"params": head_params, "lr": t["lr_head"]}
        ], weight_decay=t["weight_decay"])
        total = len(train_loader) * t["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(0.1*total), total) # warm up for the first 10% of steps and then decreases linearly
        loss_fn = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1, best_state, bad = -1.0, None, 0
        for epoch in range(t["epochs"]):
            model.train()
            for batch in train_loader:
                batch = self._to_device(batch)
                with torch.autocast(self.device, dtype=torch.float16, enabled=self.use_amp):
                    logits = model(batch["input_ids"], batch["attention_mask"]) # get classification
                loss = loss_fn(logits.float(), batch["labels"]) # get the loss for the current epoch
                opt.zero_grad()
                scaler.scale(loss).backward() # backward scaled pass
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0) # clip to 1.0
                scaler.step(opt)
                scaler.update()
                sched.step()
            f1 = self._val_f1(val_loader)
            print(f"[TRAINING] [ENCODER] epoch={epoch+1} loss={loss.item():.4f} val macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_f1, best_state, bad = f1, model.trainable_state(), 0
            else: # if the model does not get better for patience epochs, stop the training and load the best model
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
        authors = sorted(train_df.author.unique())
        self.author2id = {a: i for i, a in enumerate(authors)}
        self.encoder = Encoder(num_authors=len(authors), **self.config["encoder"])

        if "subsplit" in train_df.columns: # in case lora training and svm training are splitted (better in theory)
            enc_df = train_df[train_df.subsplit == "encoder"]
            svm_df = train_df[train_df.subsplit == "svm"]
        else:
            print("[WARN] no 'subsplit'. LoRA and SVM use the same books. Possible data leakage.")
            enc_df = svm_df = train_df

        self._fit_encoder(enc_df, val_df)
        X, y = self._embed(svm_df)
        X_valid, y_valid = self._embed(val_df)
        self.svm.fit(X, y, X_valid, y_valid) # also chooses best values of C hyperparam

    def predict_scores(self, df):
        X, _ = self._embed(df)
        return self.svm.decision_function(X)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.trainable_state(), path/"encoder.pt")
        self.svm.save(path/"svm.joblib")
        (path/"meta.json").write_text(json.dumps({"cfg": self.config, "author2id": self.author2id}, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        obj = cls(meta["cfg"])
        obj.author2id = meta["author2id"]
        obj.encoder = Encoder(num_authors=len(obj.author2id), **obj.cfg["encoder"])
        obj.encoder.load_trainable_state(torch.load(path / "encoder.pt"))
        obj.svm = SVMHead.load(path / "svm.joblib")
        return obj