from __future__ import annotations

import gc
import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bert.src.bert_frozen.frozen_bert import _confusion_df, _mcnemar_exact, load_config, load_data  # noqa: F401
from bert.src.bert_frozen.frozen_svm import evaluate_svm
from bert.src.common.bert_interface import BertModel
from bert.src.common.chunking import chunk_documents
from bert.src.common.tokenization import PlaceholderTokenizer

from .berta_config import BertAAConfig
from .bertaa_common import add_subsplit, check_no_leakage, keep_known
from .features import build_features
from .pipeline import BertAAPipeline
from .svm_head import SVMHead

HEAD_KEYS = ("center", "scale_by_genre", "l2_normalize")
BOOL_KEYS = HEAD_KEYS
RANK_KEYS = ["doc_macro_f1", "doc_acc", "chunk_acc"]


class _LoraPipeline(BertAAPipeline):
    def _loader(self, df, shuffle, batch_size):
        tok = self.encoder.tokenizer
        cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        a2i = self.author2id
        records = list(zip(df["input_ids"], df[self.label_col]))

        def collate(batch):
            seqs = [[cls_id] + list(ids) + [sep_id] for ids, _ in batch]
            n = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
            attn = torch.zeros((len(seqs), n), dtype=torch.long)
            for i, s in enumerate(seqs):
                input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
                attn[i, :len(s)] = 1
            labels = torch.tensor([a2i.get(int(a), -1) for _, a in batch], dtype=torch.long)
            return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}

        return DataLoader(records, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


class _NamedHead:
    def __init__(self, head: SVMHead, idx2author: dict):
        self.head, self.idx2author = head, idx2author
        self.classes_ = np.array([idx2author[int(c)] for c in head.clf.classes_])

    def decision_function(self, x):
        return self.head.decision_function(x)

    def predict(self, x):
        return np.array([self.idx2author[int(c)] for c in self.head.predict(x)])


class BertAA(BertModel):
    def __init__(self, data: dict[str, pd.DataFrame] | None, config, svm_ratio: float = 0.3,
                 standardize: bool = True, smoke: bool = False):
        super().__init__(data, config)
        self.svm_ratio = svm_ratio
        self.standardize = standardize
        self.smoke = smoke
        self.tokenizer: PlaceholderTokenizer | None = None
        self.search_results_: pd.DataFrame | None = None
        self.best_params_: pd.DataFrame | None = None
        self.models_: dict[str, SVMHead] = {}
        self._chunk_cache: dict[tuple[str, int], pd.DataFrame] = {}
        self.out_dir = Path(config.output_dir) / ("smoke" if smoke else "")
        self._authors: list | None = None

    @property
    def authors(self) -> list:
        if self._authors is None:
            docs = self.data[next(iter(self.data))]
            self._authors = sorted(docs["author"].unique())
        return self._authors

    def _get_tokenizer(self) -> PlaceholderTokenizer:
        if self.tokenizer is None:
            self.tokenizer = PlaceholderTokenizer(self.config.model_name, placeholder_words=self.config.placeholder_words)
        return self.tokenizer

    def _smoke_subsample(self, chunks: pd.DataFrame) -> pd.DataFrame:
        authors = sorted(chunks.loc[chunks["split"] == "train", "author"].unique())[:3]
        parts = []
        for _, g in chunks[chunks["author"].isin(authors)].groupby(["split", "author"]):
            for d in sorted(g["doc_id"].unique())[:2]:
                parts.append(g[g["doc_id"] == d].head(4))
        return pd.concat(parts).reset_index(drop=True)

    def _get_chunks(self, mask_mode: str, chunk_size: int) -> pd.DataFrame:
        key = (mask_mode, int(chunk_size))
        if key not in self._chunk_cache:
            self._chunk_cache = {}
            chunks = chunk_documents(self.data[mask_mode], self._get_tokenizer(), chunk_size=chunk_size, mask_mode=mask_mode)
            if self.smoke:
                chunks = self._smoke_subsample(chunks)
            chunks["target"] = chunks["author"].map({a: i for i, a in enumerate(self.authors)})
            self._chunk_cache[key] = chunks
        return self._chunk_cache[key]

    def _make_cfg(self, mask_mode: str, chunk_size: int, layer_group: str) -> BertAAConfig:
        g = {k: list(v) for k, v in self.config.grid.items()}
        layer_groups = {k: tuple(v) for k, v in self.config.layer_groups.items()}
        cs = int(chunk_size)
        patience = 2
        max_iter = self.config.svm_max_iter
        if self.smoke:
            cs = 62
            layer_groups[layer_group] = (1, 2)
            g["C"] = [0.1, 1, 10]
            patience = 1
        return BertAAConfig(
            masked_root=self.config.masked_root,
            model_name=self.config.model_name,
            embed_batch_size=self.config.embed_batch_size,
            layer_groups=layer_groups,
            placeholder_words=dict(self.config.placeholder_words),
            grid=g,
            condition_axes=tuple(self.config.condition_axes),
            baseline=dict(self.config.baseline),
            svm_tol=self.config.svm_tol,
            svm_max_iter=max_iter,
            seed=self.config.seed,
            cache_dir=self.config.cache_dir,
            output_dir=self.config.output_dir,
            mask_mode=mask_mode,
            chunk_size=cs,
            pooling="mean",
            layer_group=layer_group,
            patience=patience,
            svm_standardize=self.standardize,
        )

    def _run_dir_name(self, mask_mode, chunk_size, layer_group) -> str:
        return f"runs/{mask_mode}_c{int(chunk_size)}_{layer_group}"

    def _run_signature(self, cfg: BertAAConfig) -> dict:
        return {
            "svm_ratio": float(self.svm_ratio),
            "standardize": bool(self.standardize),
            "seed": int(cfg.seed),
            "epochs": int(cfg.epochs),
            "patience": int(cfg.patience),
            "C_grid": [float(c) for c in cfg.grid["C"]],
            "smoke": bool(self.smoke),
        }

    def _fit_run(self, mask_mode: str, chunk_size: int, layer_group: str) -> list[dict]:
        rel = self._run_dir_name(mask_mode, chunk_size, layer_group)
        run_dir = self.out_dir / rel
        done = run_dir / "heads.joblib"
        cfg = self._make_cfg(mask_mode, chunk_size, layer_group)
        sig = self._run_signature(cfg)

        if done.exists():
            cached = joblib.load(done)
            if cached.get("sig") == sig:
                print(f"[LoRA] {rel}: gia' addestrato, riuso {done}")
                return cached["rows"]
            print(f"[LoRA] {rel}: configurazione cambiata, riaddestro...")

        chunks = self._get_chunks(mask_mode, chunk_size)
        train_df = chunks[chunks["split"] == "train"]
        val_df = chunks[chunks["split"] == "validation"]

        train_df, notes = add_subsplit(train_df, self.svm_ratio, seed=cfg.seed)
        val_df = keep_known(val_df, set(train_df["target"]), "val").reset_index(drop=True)
        notes += check_no_leakage(train=train_df, val=val_df)
        notes += check_no_leakage(encoder=train_df[train_df.subsplit == "encoder"], svm=train_df[train_df.subsplit == "svm"])
        for n in notes:
            print(f"[WARN] {rel}: {n}")

        print(f">>> LoRA run: mask_mode={cfg.mask_mode} chunk_size={cfg.chunk_size} layer_group={cfg.layer_group} | layers {cfg.active_layers} <<<", flush=True)
        pipe = _LoraPipeline(cfg)
        pipe.fit(train_df, val_df)
        pipe.save(run_dir)

        svm_df = train_df[train_df.subsplit == "svm"]
        x_svm, y_svm = pipe._embed(svm_df)
        g_svm = svm_df["genre"].to_numpy()

        x_val, _ = pipe._embed(val_df)
        g_val = val_df["genre"].to_numpy()
        docs = self.data[mask_mode]
        doc_row = pd.Series(np.arange(len(docs)), index=docs["doc_id"]).to_dict()
        val_chunk_doc = val_df["doc_id"].map(doc_row).to_numpy()
        doc_authors = docs["author"].to_numpy()
        idx2author = {i: self.authors[t] for t, i in pipe.author2id.items()}

        head_combos = [
            (bool(c), bool(s), bool(l2))
            for c in cfg.grid["center"]
            for s in cfg.grid["scale_by_genre"]
            for l2 in cfg.grid["l2_normalize"]
            if c or not s
        ]

        rows, best_by_center = [], {}
        for center, scale_by_genre, l2_norm in head_combos:
            hp = {"center": center, "scale_by_genre": scale_by_genre, "l2_normalize": l2_norm}
            xf_svm = build_features(x_svm, g_svm, **hp)
            xf_val = build_features(x_val, g_val, **hp)
            for C in cfg.grid["C"]:
                head = SVMHead(
                    kernel=cfg.svm_kernel,
                    C_grid=(float(C),),
                    class_weight=cfg.svm_class_weight,
                    standardize=cfg.svm_standardize,
                    max_iter=cfg.svm_max_iter,
                    tol=cfg.svm_tol,
                    seed=cfg.seed,
                )
                head.fit(xf_svm, y_svm)
                head.best_C = float(C)
                m, *_ = evaluate_svm(_NamedHead(head, idx2author), xf_val, val_chunk_doc, doc_authors)
                row = {
                    "mask_mode": mask_mode,
                    "chunk_size": int(chunk_size),
                    "pooling": "mean",
                    "layer_group": layer_group,
                    **hp,
                    "C": float(C),
                    **m,
                    "run_dir": rel,
                }
                rows.append(row)
                score_key = tuple(row[k] for k in RANK_KEYS)
                if center not in best_by_center or score_key > best_by_center[center][0]:
                    best_by_center[center] = (score_key, head)

        heads = {center: item[1] for center, item in best_by_center.items()}
        joblib.dump({"sig": sig, "rows": rows, "heads": heads}, done)

        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return rows

    @staticmethod
    def _condition_name(p: dict, axes: tuple) -> str:
        return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)

    @staticmethod
    def _clean(rec: dict) -> dict:
        p = dict(rec)
        for k in BOOL_KEYS:
            v = p[k]
            p[k] = v.strip().lower() in ("true", "1") if isinstance(v, str) else bool(v)
        p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
        return p

    def fit(self) -> "BertAA":
        if self.data is None:
            raise ValueError("Cannot fit without `data`. Pass `data=load_data(config)` to BertAA.")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        g = self.config.grid
        runs = list(itertools.product(g["mask_mode"], [int(c) for c in g["chunk_size"]], g["layer_group"]))
        if self.smoke:
            runs = runs[:1]
        print(f"LoRA: {len(runs)} fine-tuning")

        rows, t0 = [], time.time()
        for k, (mask_mode, chunk_size, layer_group) in enumerate(runs, 1):
            print(f"\n[run {k}/{len(runs)} | {time.time() - t0:.0f}s] mask_mode={mask_mode} chunk_size={chunk_size} layer_group={layer_group}", flush=True)
            rows += self._fit_run(mask_mode, chunk_size, layer_group)
            pd.DataFrame(rows).to_csv(self.out_dir / "search_partial.csv", index=False)
        self._chunk_cache = {}

        table = pd.DataFrame(rows).sort_values(RANK_KEYS, ascending=False, kind="stable").reset_index(drop=True)
        table.to_csv(self.out_dir / "search_results.csv", index=False)
        self.search_results_ = table

        axes = list(self.config.condition_axes)
        best = table.groupby(axes, sort=True).head(1).sort_values(axes).reset_index(drop=True)
        self.best_params_ = best
        print("\nBest setting per condition on VL (criterio: doc_macro_f1):")
        print(best.to_string(index=False))

        self.models_ = {}
        for rec in best.to_dict("records"):
            p = self._clean(rec)
            heads = joblib.load(self.out_dir / p["run_dir"] / "heads.joblib")["heads"]
            self.models_[self._condition_name(p, self.config.condition_axes)] = heads[p["center"]]
        return self

    def _score(self, split: str) -> dict:
        if not self.models_ or self.best_params_ is None:
            raise RuntimeError("Model not fitted: call `model.fit()` or `BertAA.load(...)` first.")
        axes = self.config.condition_axes
        by_run: dict = {}
        for rec in self.best_params_.to_dict("records"):
            p = self._clean(rec)
            by_run.setdefault((p["mask_mode"], p["chunk_size"], p["layer_group"]), []).append(p)

        scored = {}
        for (mask_mode, chunk_size, layer_group), plist in by_run.items():
            docs = self.data[mask_mode]
            doc_row = pd.Series(np.arange(len(docs)), index=docs["doc_id"]).to_dict()
            chunks = self._get_chunks(mask_mode, chunk_size)
            sub = chunks[chunks["split"] == split].reset_index(drop=True)
            pipe = _LoraPipeline.load(self.out_dir / plist[0]["run_dir"])
            x, _ = pipe._embed(sub)
            idx2author = {i: self.authors[t] for t, i in pipe.author2id.items()}
            chunk_doc = sub["doc_id"].map(doc_row).to_numpy()
            for p in plist:
                name = self._condition_name(p, axes)
                xf = build_features(x, sub["genre"].to_numpy(), **{k: p[k] for k in HEAD_KEYS})
                m, ev_docs, doc_true, doc_pred = evaluate_svm(
                    _NamedHead(self.models_[name], idx2author), xf, chunk_doc, docs["author"].to_numpy())
                scored[name] = (p, m, docs["doc_id"].to_numpy()[ev_docs], doc_true, doc_pred)
            del pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._chunk_cache = {}
        order = [self._condition_name(self._clean(r), axes) for r in self.best_params_.to_dict("records")]
        return {n: scored[n] for n in order}

    def predict(self, split: str = "test") -> dict[str, pd.DataFrame]:
        return {name: pd.DataFrame({"doc_id": ids, "true_author": t, "pred_author": pr})
                for name, (_, _, ids, t, pr) in self._score(split).items()}

    def evaluate(self, split: str = "test") -> pd.DataFrame:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        axes = self.config.condition_axes
        tag = "test" if split == "test" else split
        print(f"\n=== {tag.upper()}: evaluate on '{split}' (LoRA) ===")

        results, correct = [], {}
        authors = sorted(self.data[next(iter(self.data))]["author"].unique())
        for name, (p, m, ids, doc_true, doc_pred) in self._score(split).items():
            results.append({"condition": name, **{k: v for k, v in p.items() if k != "run_dir"}, **m})
            print(f"{name} | chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | doc macro-F1 {m['doc_macro_f1']:.3f}")
            _confusion_df(doc_true, doc_pred, authors).to_csv(self.out_dir / f"{tag}_confusion_{name}.csv")
            correct[name] = pd.Series(doc_true == doc_pred, index=ids)

        summary_df = pd.DataFrame(results)
        summary_df.to_csv(self.out_dir / f"{tag}_results.csv", index=False)

        base = self._condition_name(self.config.baseline, axes)
        if base in correct:
            mc_rows = []
            for name, flags in correct.items():
                if name == base:
                    continue
                both = pd.concat([correct[base], flags], axis=1, join="inner").to_numpy(dtype=bool)
                b, c, p_value = _mcnemar_exact(both[:, 0], both[:, 1])
                mc_rows.append({"A": base, "B": name, "n_docs": len(both), "A_right_B_wrong": b,
                                "A_wrong_B_right": c, "p_value": p_value})
            mc_df = pd.DataFrame(mc_rows)
            mc_df.to_csv(self.out_dir / f"{tag}_mcnemar.csv", index=False)
            print(f"\nMcNemar (exact, document level, {split}), baseline vs other conditions:")
            print(mc_df.to_string(index=False))
        return summary_df

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models_, path / "svm_models.joblib")
        if self.best_params_ is not None:
            self.best_params_.to_csv(path / "best_params.csv", index=False)
        if self.search_results_ is not None:
            self.search_results_.to_csv(path / "search_results.csv", index=False)
        (path / "meta.json").write_text(json.dumps(
            {"model_name": self.config.model_name, "condition_axes": list(self.config.condition_axes),
             "smoke": self.smoke, "svm_ratio": self.svm_ratio, "standardize": self.standardize}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, data: dict[str, pd.DataFrame] | None = None, config=None) -> "BertAA":
        path = Path(path)
        cfg = config if config is not None else load_config()
        if data is None:
            data = load_data(cfg)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        obj = cls(data, cfg, svm_ratio=meta["svm_ratio"], standardize=meta["standardize"], smoke=meta["smoke"])
        obj.models_ = joblib.load(path / "svm_models.joblib")
        obj.best_params_ = pd.read_csv(path / "best_params.csv", keep_default_na=False)
        if (path / "search_results.csv").exists():
            obj.search_results_ = pd.read_csv(path / "search_results.csv", keep_default_na=False)
        return obj