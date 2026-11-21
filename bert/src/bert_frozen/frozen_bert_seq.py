from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel

from bert.src.common.bert_interface import BertModel
from bert.src.common.chunking import chunk_documents
from bert.src.common.data import check_consistency, check_split_design, read_documents
from bert.src.common.tokenization import PlaceholderTokenizer
from bert.src.bert_frozen.frozen_config import FEATURE_KEYS, PARAM_KEYS, POOLINGS, Config

BOOL_KEYS = ("center", "scale_by_genre", "l2_normalize")
RANK_KEYS = ["doc_macro_f1", "doc_acc", "chunk_acc"]


# --------------------------------------------------------------------------
# Evaluation helpers (from metrics.py, self-contained for FrozenBert)
# --------------------------------------------------------------------------
def _evaluate_svm(clf, x: np.ndarray, chunk_doc: np.ndarray, doc_authors: np.ndarray):
    """Score a fitted LinearSVC pipeline on chunks and aggregate scores at document level."""
    chunk_true = doc_authors[chunk_doc]
    chunk_pred = clf.predict(x)

    scores = clf.decision_function(x)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    docs, inverse = np.unique(chunk_doc, return_inverse=True)
    sums = np.zeros((len(docs), scores.shape[1]))
    np.add.at(sums, inverse, scores)
    doc_scores = sums / np.bincount(inverse)[:, None]
    doc_pred = clf.classes_[doc_scores.argmax(axis=1)]
    doc_true = doc_authors[docs]

    metrics = {
        "chunk_acc": float(accuracy_score(chunk_true, chunk_pred)),
        "doc_acc": float(accuracy_score(doc_true, doc_pred)),
        "doc_macro_f1": float(
            f1_score(doc_true, doc_pred, labels=sorted(set(doc_true)), average="macro", zero_division=0)
        ),
    }
    return metrics, docs, doc_true, doc_pred


def _confusion_df(doc_true: np.ndarray, doc_pred: np.ndarray, authors: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(doc_true, doc_pred, labels=authors)
    return pd.DataFrame(cm, index=authors, columns=authors)


def _mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)


# --------------------------------------------------------------------------
# Top-level loaders
# --------------------------------------------------------------------------
def load_config(**overrides) -> Config:
    """Instantiate Config with optional keyword overrides (e.g. masked_root, final_train_splits)."""
    return Config(**overrides)


def load_data(config: Config) -> dict[str, pd.DataFrame]:
    """Verify manifest consistency across mask modes and read all document DataFrames."""
    modes = tuple(config.grid["mask_mode"])
    check_consistency(config.masked_root, modes=modes)
    data = {mode: read_documents(config.masked_root, mode) for mode in modes}
    check_split_design(data[modes[0]])
    return data


# --------------------------------------------------------------------------
# Main model class
# --------------------------------------------------------------------------
class FrozenBert(BertModel):
    """Frozen Transformer + per-genre feature normalization + LinearSVC authorship classifier."""

    def __init__(self, data: dict[str, pd.DataFrame] | None, config: Config):
        super().__init__(data, config)
        self.tokenizer: PlaceholderTokenizer | None = None
        self.search_results_: pd.DataFrame | None = None
        self.best_params_: pd.DataFrame | None = None
        self.models_: dict[str, object] = {}
        self._chunk_cache: dict[tuple[str, int], pd.DataFrame] = {}

    def _get_tokenizer(self) -> PlaceholderTokenizer:
        if self.tokenizer is None:
            self.tokenizer = PlaceholderTokenizer(
                self.config.model_name,
                placeholder_words=self.config.placeholder_words,
            )
        return self.tokenizer

    def _get_chunks(self, mask_mode: str, chunk_size: int) -> pd.DataFrame:
        key = (mask_mode, int(chunk_size))
        if key not in self._chunk_cache:
            if self.data is None or mask_mode not in self.data:
                raise ValueError(f"Missing documents for mask_mode='{mask_mode}' in self.data")
            self._chunk_cache[key] = chunk_documents(
                self.data[mask_mode],
                self._get_tokenizer(),
                chunk_size=chunk_size,
                mask_mode=mask_mode,
            )
        return self._chunk_cache[key]

    def _cache_path(self, mask_mode: str, chunk_size: int, pooling: str) -> Path:
        safe_model = self.config.model_name.replace("/", "_")
        return Path(self.config.cache_dir) / f"{safe_model}__{mask_mode}__cs{chunk_size}__{pooling}.npz"

    def _expected_cache_meta(self, mask_mode: str, chunk_size: int, pooling: str) -> str:
        docs = self.data[mask_mode]
        payload = {
            "model_name": self.config.model_name,
            "mask_mode": mask_mode,
            "chunk_size": int(chunk_size),
            "pooling": pooling,
            "layer_groups": {k: list(v) for k, v in self.config.layer_groups.items()},
            "placeholder_words": dict(self.config.placeholder_words),
            "doc_ids": docs["doc_id"].tolist(),
        }
        return json.dumps(payload, sort_keys=True)

    def _is_cache_valid(self, path: Path, expected_meta: str) -> bool:
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as npz:
                if "__meta__" not in npz.files:
                    return False
                stored_meta = str(npz["__meta__"].item())
                if stored_meta != expected_meta:
                    return False
                return all(lg in npz.files for lg in self.config.layer_groups)
        except Exception:
            return False

    def _extract_and_cache(self, mask_mode: str, chunk_size: int) -> None:
        """Compute and atomically save embeddings for all poolings & layer_groups if cache is missing or stale."""
        from tqdm.auto import tqdm

        if self.data is None or mask_mode not in self.data:
            raise ValueError(f"Missing documents for mask_mode='{mask_mode}' in self.data")

        paths = {p: self._cache_path(mask_mode, chunk_size, p) for p in POOLINGS}
        metas = {p: self._expected_cache_meta(mask_mode, chunk_size, p) for p in POOLINGS}
        if all(self._is_cache_valid(paths[p], metas[p]) for p in POOLINGS):
            return

        chunks_df = self._get_chunks(mask_mode, chunk_size)
        tok = self._get_tokenizer()
        pad_id = tok.tok.pad_token_id if tok.tok.pad_token_id is not None else 0

        sequences = [[tok.cls_id] + list(ids) + [tok.sep_id] for ids in chunks_df["input_ids"]]
        n = len(sequences)
        bs = int(self.config.embed_batch_size)
        if bs <= 0:
            raise ValueError(f"embed_batch_size must be > 0, got {bs}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        print(f"  -> Encoding {n} chunks on {device} (batch_size={bs}, fp16={use_amp})...", flush=True)
        encoder = AutoModel.from_pretrained(self.config.model_name, output_hidden_states=True).to(device).eval()

        buffers = {p: {lg: [] for lg in self.config.layer_groups} for p in POOLINGS}

        with torch.inference_mode():
            for start in tqdm(range(0, n, bs), desc=f"{mask_mode} cs={chunk_size}", unit="batch"):
                batch_seqs = sequences[start:start + bs]
                b_size = len(batch_seqs)
                max_len = max(len(s) for s in batch_seqs)

                input_ids = np.full((b_size, max_len), pad_id, dtype=np.int64)
                attn_mask = np.zeros((b_size, max_len), dtype=np.int64)
                text_mask = np.zeros((b_size, max_len), dtype=np.float32)

                for i, seq in enumerate(batch_seqs):
                    seq_len = len(seq)
                    input_ids[i, :seq_len] = seq
                    attn_mask[i, :seq_len] = 1
                    if seq_len > 2:
                        text_mask[i, 1:seq_len - 1] = 1.0  # exclude [CLS] and [SEP]

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    out = encoder(
                        input_ids=torch.from_numpy(input_ids).to(device),
                        attention_mask=torch.from_numpy(attn_mask).to(device),
                    )
                hidden_states = tuple(h.float() for h in out.hidden_states)  # back to FP32 before pooling
                t_mask = torch.from_numpy(text_mask).to(device).unsqueeze(-1)
                denom = t_mask.sum(dim=1).clamp(min=1.0)

                for lg, (first_layer, last_layer) in self.config.layer_groups.items():
                    if not (1 <= first_layer <= last_layer < len(hidden_states)):
                        raise ValueError(
                            f"Invalid layer_group '{lg}': {(first_layer, last_layer)} "
                            f"for model with {len(hidden_states) - 1} hidden layers"
                        )
                    layer_stack = torch.stack(hidden_states[first_layer:last_layer + 1], dim=0).mean(dim=0)
                    cls_vec = layer_stack[:, 0, :].cpu().numpy().astype(np.float32)
                    mean_vec = ((layer_stack * t_mask).sum(dim=1) / denom).cpu().numpy().astype(np.float32)
                    buffers["cls"][lg].append(cls_vec)
                    buffers["mean"][lg].append(mean_vec)

        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

        Path(self.config.cache_dir).mkdir(parents=True, exist_ok=True)
        for p in POOLINGS:
            arrays = {}
            for lg in self.config.layer_groups:
                mat = np.vstack(buffers[p][lg])
                assert mat.shape[0] == n, f"Expected {n} rows for {p}/{lg}, got {mat.shape[0]}"
                arrays[lg] = mat
            arrays["__meta__"] = np.array(metas[p])
            tmp_path = paths[p].with_suffix(".tmp.npz")
            np.savez(tmp_path, **arrays)
            os.replace(tmp_path, paths[p])

    def build_cache(self) -> None:
        """Pre-build all embedding caches needed by `config.grid` (equivalent to `run.py cache`)."""
        if self.data is None:
            raise ValueError("Cannot build cache without `data`. Pass `data=load_data(config)` to FrozenBert.")
        modes = self.config.grid["mask_mode"]
        chunk_sizes = self.config.grid["chunk_size"]
        total, k = len(modes) * len(chunk_sizes), 0
        for mask_mode in modes:
            for chunk_size in chunk_sizes:
                k += 1
                print(f"[cache {k}/{total}] mask_mode={mask_mode} chunk_size={chunk_size}")
                self._extract_and_cache(mask_mode, int(chunk_size))
        print(f"Cache ready in '{self.config.cache_dir}/'.")

    def _make_features(self, fp: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        mask_mode = fp["mask_mode"]
        chunk_size = int(fp["chunk_size"])
        self._extract_and_cache(mask_mode, chunk_size)

        docs = self.data[mask_mode]
        chunks_df = self._get_chunks(mask_mode, chunk_size)
        with np.load(self._cache_path(mask_mode, chunk_size, fp["pooling"]), allow_pickle=False) as npz:
            x = npz[fp["layer_group"]].astype(np.float32, copy=True)

        if fp["center"]:
            genres = chunks_df["genre"].to_numpy()
            for g in np.unique(genres):
                idx = genres == g
                mean = x[idx].mean(axis=0, keepdims=True)
                x[idx] -= mean
                if fp["scale_by_genre"]:
                    std = x[idx].std(axis=0, keepdims=True)
                    x[idx] /= np.where(std > 1e-8, std, 1.0)

        doc_id_to_row = pd.Series(np.arange(len(docs)), index=docs["doc_id"]).to_dict()
        chunk_doc = chunks_df["doc_id"].map(doc_id_to_row).to_numpy()
        return x, chunk_doc, docs

    def _make_classifier(self, p: dict):
        steps = [StandardScaler()]
        if p["l2_normalize"]:
            steps.append(Normalizer(norm="l2"))
        steps.append(
            LinearSVC(
                C=float(p["C"]),
                class_weight="balanced",
                dual="auto",
                tol=self.config.svm_tol,
                max_iter=self.config.svm_max_iter,
                random_state=self.config.seed,
            )
        )
        return make_pipeline(*steps)

    @staticmethod
    def _condition_name(p: dict, axes: tuple) -> str:
        return "__".join(f"{k}-{int(p[k]) if isinstance(p[k], (bool, np.bool_)) else p[k]}" for k in axes)

    @staticmethod
    def _clean_params(rec: dict) -> dict:
        p = {k: rec[k] for k in PARAM_KEYS}
        for k in BOOL_KEYS:
            val = p[k]
            p[k] = val.strip().lower() in ("true", "1") if isinstance(val, str) else bool(val)
        p["chunk_size"], p["C"] = int(p["chunk_size"]), float(p["C"])
        for k in ("mask_mode", "pooling", "layer_group"):
            p[k] = str(p[k])
        return p

    # ------------------------------------------------------------------
    # Public API: fit() -> model selection, evaluate() -> testing
    # ------------------------------------------------------------------
    def fit(self) -> "FrozenBert":
        """1) Grid search on TR -> VL; 2) Select best per condition; 3) Fit final SVMs on `final_train_splits`."""
        if self.data is None:
            raise ValueError("Cannot fit without `data`. Pass `data=load_data(config)` to FrozenBert.")

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        total, t0 = sum(1 for _ in self.config.grid_points()), time.time()
        print(f"Grid search: {total} combinations")

        for feat, group in itertools.groupby(
            self.config.grid_points(),
            key=lambda p: tuple(p[k] for k in FEATURE_KEYS),
        ):
            fp = dict(zip(FEATURE_KEYS, feat))
            x, chunk_doc, docs = self._make_features(fp)
            split = docs["split"].to_numpy()
            authors = docs["author"].to_numpy()
            tr = split[chunk_doc] == "train"
            vl = split[chunk_doc] == "validation"

            for p in group:
                clf = self._make_classifier(p)
                clf.fit(x[tr], authors[chunk_doc[tr]])
                m, *_ = _evaluate_svm(clf, x[vl], chunk_doc[vl], authors)
                rows.append({**p, **m})

                done = len(rows)
                elapsed = time.time() - t0
                print(
                    f"[{done}/{total} | {elapsed:.1f}s] {p} -> "
                    f"chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | "
                    f"doc macro-F1 {m['doc_macro_f1']:.3f}"
                )
            pd.DataFrame(rows).to_csv(out_dir / "search_partial.csv", index=False)

        table = pd.DataFrame(rows).sort_values(RANK_KEYS, ascending=False, kind="stable").reset_index(drop=True)
        table.to_csv(out_dir / "search_results.csv", index=False)
        self.search_results_ = table

        axes = list(self.config.condition_axes)
        best = table.groupby(axes, sort=True).head(1).sort_values(axes).reset_index(drop=True)
        self.best_params_ = best

        print("\nBest setting per condition on VL:")
        print(best.to_string(index=False))

        self.models_ = {}
        final_splits = list(self.config.final_train_splits)
        for rec in best.to_dict("records"):
            p = self._clean_params(rec)
            name = self._condition_name(p, self.config.condition_axes)
            x, chunk_doc, docs = self._make_features(p)
            tr = np.isin(docs["split"].to_numpy()[chunk_doc], final_splits)
            clf = self._make_classifier(p)
            clf.fit(x[tr], docs["author"].to_numpy()[chunk_doc[tr]])
            self.models_[name] = clf

        return self

    def predict(self, split: str = "test") -> dict[str, pd.DataFrame]:
        """Predict document-level authors for every fitted condition on `split`."""
        if not self.models_ or self.best_params_ is None:
            raise RuntimeError("Model not fitted: call `model.fit()` or `FrozenBert.load(...)` first.")

        preds = {}
        for rec in self.best_params_.to_dict("records"):
            p = self._clean_params(rec)
            name = self._condition_name(p, self.config.condition_axes)
            x, chunk_doc, docs = self._make_features(p)
            ev = docs["split"].to_numpy()[chunk_doc] == split
            _, ev_docs, doc_true, doc_pred = _evaluate_svm(
                self.models_[name], x[ev], chunk_doc[ev], docs["author"].to_numpy()
            )
            preds[name] = pd.DataFrame({
                "doc_id": docs["doc_id"].to_numpy()[ev_docs],
                "true_author": doc_true,
                "pred_author": doc_pred,
            })
        return preds

    def evaluate(self, split: str = "test") -> pd.DataFrame:
        """Evaluate all selected condition models on `split` (default: 'test') and save reports."""
        if not self.models_ or self.best_params_ is None:
            raise RuntimeError("Model not fitted: call `model.fit()` or `FrozenBert.load(...)` first.")

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        axes = self.config.condition_axes
        tag = "test" if split == "test" else split

        print(f"\n=== {tag.upper()}: evaluate on '{split}' ===")
        results, correct = [], {}

        for rec in self.best_params_.to_dict("records"):
            p = self._clean_params(rec)
            name = self._condition_name(p, axes)
            x, chunk_doc, docs = self._make_features(p)
            ev = docs["split"].to_numpy()[chunk_doc] == split
            m, ev_docs, doc_true, doc_pred = _evaluate_svm(
                self.models_[name], x[ev], chunk_doc[ev], docs["author"].to_numpy()
            )
            results.append({"condition": name, **p, **m})
            print(
                f"{name} | chunk acc {m['chunk_acc']:.3f} | "
                f"doc acc {m['doc_acc']:.3f} | doc macro-F1 {m['doc_macro_f1']:.3f}"
            )

            authors = sorted(docs["author"].unique())
            _confusion_df(doc_true, doc_pred, authors).to_csv(out_dir / f"{tag}_confusion_{name}.csv")
            correct[name] = pd.Series(doc_true == doc_pred, index=docs["doc_id"].to_numpy()[ev_docs])

        summary_df = pd.DataFrame(results)
        summary_df.to_csv(out_dir / f"{tag}_results.csv", index=False)

        base = self._condition_name(self.config.baseline, axes)
        if base in correct:
            mc_rows = []
            for name, flags in correct.items():
                if name == base:
                    continue
                both = pd.concat([correct[base], flags], axis=1, join="inner").to_numpy(dtype=bool)
                b, c, p_value = _mcnemar_exact(both[:, 0], both[:, 1])
                mc_rows.append({
                    "A": base,
                    "B": name,
                    "n_docs": len(both),
                    "A_right_B_wrong": b,
                    "A_wrong_B_right": c,
                    "p_value": p_value,
                })
            mc_df = pd.DataFrame(mc_rows)
            mc_df.to_csv(out_dir / f"{tag}_mcnemar.csv", index=False)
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
        (path / "meta.json").write_text(
            json.dumps({"model_name": self.config.model_name, "condition_axes": list(self.config.condition_axes)}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path, data: dict[str, pd.DataFrame] | None = None, config: Config | None = None) -> "FrozenBert":
        path = Path(path)
        cfg = config if config is not None else load_config()
        if data is None:
            data = load_data(cfg)
        obj = cls(data, cfg)
        obj.models_ = joblib.load(path / "svm_models.joblib")
        obj.best_params_ = pd.read_csv(path / "best_params.csv", keep_default_na=False)
        if (path / "search_results.csv").exists():
            obj.search_results_ = pd.read_csv(path / "search_results.csv", keep_default_na=False)
        return obj