from __future__ import annotations

import gc
import itertools
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from encoder_bert_embedding.src.common.bert_interface import BertModel
from encoder_bert_embedding.src.common.chunking import chunk_documents
from encoder_bert_embedding.src.common.data import check_consistency, check_split_design, read_documents
from encoder_bert_embedding.src.common.reporting import confusion_df as _confusion_df, mcnemar_exact as _mcnemar_exact
from encoder_bert_embedding.src.common.splits import split_books
from encoder_bert_embedding.src.common.tokenization import PlaceholderTokenizer
from encoder_bert_embedding.src.bert_frozen.frozen_config import FEATURE_KEYS, PARAM_KEYS, POOLINGS, Config
from encoder_bert_embedding.src.bert_frozen.frozen_svm import build_features, run_task
from encoder_bert_embedding.src.bert_frozen.frozen_svm import evaluate_svm as _evaluate_svm  # SVM helpers live in a light module (see its docstring)

BOOL_KEYS = ("center", "scale_by_genre", "l2_normalize")
RANK_KEYS = ["doc_macro_f1", "doc_acc", "chunk_acc"]


# --------------------------------------------------------------------------
# Evaluation helpers (`_evaluate_svm` is in frozen_svm.py so that worker processes can import it cheaply)
# --------------------------------------------------------------------------
def _available_ram_gb() -> float:
    """RAM the OS says is still free (inside WSL: the limit set in .wslconfig). Conservative fallback if unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 4.0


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
        self._meta_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}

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

    def _meta_cache_path(self, mask_mode: str, chunk_size: int) -> Path:
        safe_model = self.config.model_name.replace("/", "_")
        return Path(self.config.cache_dir) / f"{safe_model}__{mask_mode}__cs{chunk_size}__meta.npz"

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

    def _expected_chunk_meta_header(self, mask_mode: str, chunk_size: int) -> str:
        docs = self.data[mask_mode]
        payload = {
            "model_name": self.config.model_name,
            "mask_mode": mask_mode,
            "chunk_size": int(chunk_size),
            "placeholder_words": dict(self.config.placeholder_words),
            "doc_ids": docs["doc_id"].tolist(),
            "genres": docs["genre"].tolist(),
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
                cs = int(chunk_size)
                print(f"[cache {k}/{total}] mask_mode={mask_mode} chunk_size={cs}")
                self._extract_and_cache(mask_mode, cs)
                self._chunk_meta(mask_mode, cs)
                self._chunk_cache.pop((mask_mode, cs), None)
        print(f"Cache ready in '{self.config.cache_dir}/'.")

    def _chunk_meta(self, mask_mode: str, chunk_size: int) -> dict[str, np.ndarray]:
        """Light per-chunk metadata (document row + genre code), cached on disk and in RAM."""
        key = (mask_mode, int(chunk_size))
        if key in self._meta_cache:
            return self._meta_cache[key]

        if self.data is None or mask_mode not in self.data:
            raise ValueError(f"Missing documents for mask_mode='{mask_mode}' in self.data")

        meta_path = self._meta_cache_path(*key)
        expected_header = self._expected_chunk_meta_header(*key)
        if meta_path.exists():
            try:
                with np.load(meta_path, allow_pickle=False) as npz:
                    if (
                        "__meta__" in npz.files
                        and "chunk_doc" in npz.files
                        and "genre" in npz.files
                        and str(npz["__meta__"].item()) == expected_header
                    ):
                        self._meta_cache[key] = {
                            "chunk_doc": npz["chunk_doc"],
                            "genre": npz["genre"],
                        }
                        return self._meta_cache[key]
            except Exception:
                pass

        docs = self.data[mask_mode]
        chunks_df = self._get_chunks(*key)
        doc_id_to_row = pd.Series(np.arange(len(docs)), index=docs["doc_id"]).to_dict()
        meta = {
            "chunk_doc": chunks_df["doc_id"].map(doc_id_to_row).to_numpy(),
            "genre": pd.factorize(chunks_df["genre"])[0],
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = meta_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            chunk_doc=meta["chunk_doc"],
            genre=meta["genre"],
            __meta__=np.array(expected_header),
        )
        os.replace(tmp_path, meta_path)

        self._meta_cache[key] = meta
        return meta

    def _make_features(self, fp: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        mask_mode = fp["mask_mode"]
        chunk_size = int(fp["chunk_size"])
        self._extract_and_cache(mask_mode, chunk_size)

        meta = self._chunk_meta(mask_mode, chunk_size)
        x = build_features(
            self._cache_path(mask_mode, chunk_size, fp["pooling"]),
            fp["layer_group"], meta["genre"], fp["center"], fp["scale_by_genre"],
        )
        return x, meta["chunk_doc"], self.data[mask_mode]

    # ------------------------------------------------------------------
    # Parallel execution of the SVM fits (see frozen_svm.run_task)
    # ------------------------------------------------------------------
    def _make_task(self, fp: dict, jobs: list, fit_splits: tuple, eval_split: str | None = None,
                   keep_model: bool = False) -> dict:
        """Everything a worker needs for ONE feature setting, as small picklable arrays (no text, no `self`).

        `jobs` = [(idx, params), ...] classifier settings sharing the same X. The fit/eval masks are
        built HERE, from the documents' split, so the splits are decided in one place only.
        """
        mask_mode, chunk_size = fp["mask_mode"], int(fp["chunk_size"])
        docs = self.data[mask_mode]
        meta = self._chunk_meta(mask_mode, chunk_size)
        chunk_split = docs["split"].to_numpy()[meta["chunk_doc"]]
        fit_mask = np.isin(chunk_split, list(fit_splits))
        if self.config.fit_book_ratio is not None:
            # CONTROL: fit only on the training books that BertAA gives to its SVM head (same function, same seed)
            fit_mask &= self._svm_book_mask(docs)[meta["chunk_doc"]]
        return {
            "npz_path": str(self._cache_path(mask_mode, chunk_size, fp["pooling"])),
            "layer_group": fp["layer_group"],
            "center": bool(fp["center"]),
            "scale_by_genre": bool(fp["scale_by_genre"]),
            "genre": meta["genre"],
            "chunk_doc": meta["chunk_doc"],
            "authors": docs["author"].to_numpy(),
            "fit_mask": fit_mask,
            "eval_mask": None if eval_split is None else chunk_split == eval_split,
            "jobs": jobs,
            "svm": (self.config.svm_tol, self.config.svm_max_iter, self.config.seed),
            "keep_model": keep_model,
        }

    def _svm_book_mask(self, docs: pd.DataFrame) -> np.ndarray:
        """Per document row: True if the document may be used to fit the SVM (control with `fit_book_ratio`).

        Only TRAINING books are restricted; the other splits (e.g. VL when refitting on TR + VL) are kept whole.
        """
        train = docs[docs["split"] == "train"]
        svm_books, report = split_books(train, self.config.fit_book_ratio, self.config.seed)
        if not getattr(self, "_book_report_printed", False):
            print(f"[control] SVM fitted on {len(svm_books)}/{len(train)} training books "
                  f"(fit_book_ratio={self.config.fit_book_ratio}):\n{report.to_string(index=False)}", flush=True)
            self._book_report_printed = True
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
            report.to_csv(Path(self.config.output_dir) / "svm_books_report.csv", index=False)
        return ((docs["split"] != "train") | docs["doc_id"].isin(svm_books)).to_numpy()

    def _resolve_n_jobs(self, tasks: list) -> int:
        """`config.n_jobs` if set (> 0), otherwise as many workers as CPU AND free RAM allow."""
        if int(self.config.n_jobs) > 0:
            return max(1, min(int(self.config.n_jobs), len(tasks)))
        rows_fit = max(int(t["fit_mask"].sum()) for t in tasks)
        rows_all = max(len(t["chunk_doc"]) for t in tasks)
        with np.load(tasks[0]["npz_path"], allow_pickle=False) as npz:
            dim = npz[tasks[0]["layer_group"]].shape[1]
        # Peak of a fit: x_fit f32 (4 B) + scaled copy f32 (4) + float64 copy (8) + liblinear's own copy (16) per value.
        # Peak of loading: the embedding array + its float32 copy (8 B per value). +0.5 GB of Python/sklearn.
        need_gb = max(rows_fit * dim * 32, rows_all * dim * 8) / 1e9 + 0.5
        avail_gb = _available_ram_gb()
        n = int(max(1, min(os.cpu_count() or 1, len(tasks), 0.85 * avail_gb // need_gb)))
        print(f"  -> {n} worker(s): ~{need_gb:.1f} GB needed per worker, {avail_gb:.1f} GB RAM available, "
              f"{os.cpu_count()} CPUs (override with config.n_jobs)", flush=True)
        return n

    def _run_tasks(self, tasks: list, on_result) -> None:
        """Run `tasks` in worker processes; `on_result(res)` is called HERE, in the main process, as each one finishes."""
        n_jobs = self._resolve_n_jobs(tasks)
        peak, base = 0.0, float("inf")
        # "spawn": workers start clean (they do not inherit this process' memory) and only import frozen_svm.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(run_task, t) for t in tasks]
            try:
                for fut in as_completed(futures):
                    res = fut.result()  # a worker exception is re-raised here
                    peak = max(peak, res["peak_rss_gb"])
                    base = min(base, res["base_rss_gb"])
                    on_result(res)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        print(f"  -> worker RSS: {base:.1f} GB at start (imports only), {peak:.1f} GB peak", flush=True)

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
        """1) Grid search on TR -> VL (parallel); 2) Select best per condition; 3) Fit final SVMs on `final_train_splits` (parallel)."""
        if self.data is None:
            raise ValueError("Cannot fit without `data`. Pass `data=load_data(config)` to FrozenBert.")

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        points = list(self.config.grid_points())
        total = len(points)
        print(f"Grid search: {total} combinations")

        # Embedding caches + light chunk metadata are prepared HERE (BERT would run here, on the GPU, if a
        # cache were missing); then the heavy chunk tables are dropped to leave the RAM to the workers.
        for mask_mode, chunk_size in sorted({(p["mask_mode"], int(p["chunk_size"])) for p in points}):
            self._extract_and_cache(mask_mode, chunk_size)
            self._chunk_meta(mask_mode, chunk_size)
            # Keep only the light metadata: one heavy chunk table (all token ids as Python ints, >1 GB) at a time
            self._chunk_cache.pop((mask_mode, chunk_size), None)
            gc.collect()

        # One task per FEATURE setting (X is built once and reused by its classifier settings).
        # Every point keeps its position `i` in the grid so the serial order can be restored afterwards.
        tasks = [
            self._make_task(
                dict(zip(FEATURE_KEYS, feat)), [(i, p) for i, p in group],
                fit_splits=("train",), eval_split="validation",
            )
            for feat, group in itertools.groupby(
                enumerate(points), key=lambda ip: tuple(ip[1][k] for k in FEATURE_KEYS)
            )
        ]
        tasks.sort(key=lambda t: -int(t["fit_mask"].sum()))  # biggest first: shorter tail at the end

        rows, t0 = [], time.time()

        def on_search_result(res: dict) -> None:
            for r in res["results"]:
                m = r["metrics"]
                rows.append({"grid_idx": r["idx"], **r["params"], **m})
                print(
                    f"[{len(rows)}/{total} | {time.time() - t0:.1f}s] {r['params']} -> "
                    f"chunk acc {m['chunk_acc']:.3f} | doc acc {m['doc_acc']:.3f} | "
                    f"doc macro-F1 {m['doc_macro_f1']:.3f} | fit {r['fit_s']:.0f}s"
                )
            pd.DataFrame(rows).to_csv(out_dir / "search_partial.csv", index=False)

        self._run_tasks(tasks, on_search_result)

        # Results arrive in completion order. Restoring the grid order BEFORE the stable sort makes ties
        # resolve exactly as in a serial run, so `best_params_` does not depend on which worker was faster.
        table = (
            pd.DataFrame(rows).sort_values("grid_idx").drop(columns="grid_idx")
            .sort_values(RANK_KEYS, ascending=False, kind="stable").reset_index(drop=True)
        )
        table.to_csv(out_dir / "search_results.csv", index=False)
        self.search_results_ = table

        axes = list(self.config.condition_axes)
        best = table.groupby(axes, sort=True).head(1).sort_values(axes).reset_index(drop=True)
        self.best_params_ = best

        print("\nBest setting per condition on VL:")
        print(best.to_string(index=False))

        final_splits = tuple(self.config.final_train_splits)
        names, final_tasks = [], []
        for k, rec in enumerate(best.to_dict("records")):
            p = self._clean_params(rec)
            names.append(self._condition_name(p, self.config.condition_axes))
            final_tasks.append(self._make_task(p, [(k, p)], fit_splits=final_splits, keep_model=True))

        print(f"\nFinal fits on {list(final_splits)}: {len(final_tasks)} conditions")
        fitted = {}

        def on_final_result(res: dict) -> None:
            for r in res["results"]:
                fitted[names[r["idx"]]] = r["model"]
                print(f"  [{len(fitted)}/{len(names)}] {names[r['idx']]} done (fit {r['fit_s']:.0f}s)")

        self._run_tasks(final_tasks, on_final_result)
        self.models_ = {name: fitted[name] for name in names}  # same order as `best_params_`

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
            pd.DataFrame({
                "doc_id": docs["doc_id"].to_numpy()[ev_docs], "true_author": doc_true, "pred_author": doc_pred,
            }).to_csv(out_dir / f"{tag}_predictions_{name}.csv", index=False)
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