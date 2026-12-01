"""Shared infrastructure of the stylometric models (one file per model on top of this one).

What is shared (so that every stylometric model is evaluated exactly like the BERT ones):
  * data: the PRE-MASKED datasets read with `bert/src/common/data.py` (mask_mode is a hyperparameter);
  * chunks: by default EXACTLY the BERT chunks (same tokenizer, placeholders = 1 token, 510 tokens, same tail rule),
    turned back into the original text; `--chunking words` uses an own word-level chunker instead;
  * features: fitted on the TRAIN chunks only (vocabulary, idf), then applied to validation and test;
  * hyperparameters: mask_mode x count_type (count | tfidf) x normalize (per-genre centering + std scaling) x C;
  * classifier: StandardScaler -> LinearSVC(class_weight="balanced"), as in the frozen BERT model;
  * metrics: chunk_acc, doc_acc, doc_macro_f1 computed by the SAME function as the BERT models
    (`bert_frozen.frozen_svm.evaluate_svm`);
  * output: ONE csv per model with every grid point (params, train error, VL metrics, times) and one csv
    with the test metrics of the selected condition(s).

A model file only has to provide a `ModelSpec` (how to build the vectorizer) and call `main(spec)`.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

_STYLO_DIR = Path(__file__).resolve().parents[1]          # .../stylometry
_REPO_ROOT = _STYLO_DIR.parent
#sys.path.insert(0, str(_REPO_ROOT / "bert" / "src"))       # reuse the data layer and the metrics of the BERT code
sys.path.insert(0, str(_REPO_ROOT)) 

from encoder_bert_embedding.src.common.data import MASK_MODES, check_consistency, check_split_design, read_documents  # noqa: E402
from encoder_bert_embedding.src.common.chunking import chunk_ids  # noqa: E402
from encoder_bert_embedding.src.common.tokenization import MODE_TAGS, PLACEHOLDER_RE, PLACEHOLDER_TAGS, PlaceholderTokenizer  # noqa: E402
from encoder_bert_embedding.src.bert_frozen.frozen_config import Config as BertConfig  # noqa: E402
from encoder_bert_embedding.src.bert_frozen.frozen_svm import evaluate_svm  # noqa: E402

C_VALUES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0)
COUNT_TYPES = ("count", "tfidf")


# --------------------------------------------------------------------------------------- configuration
@dataclass
class StyloConfig:
    masked_root: str = str(_REPO_ROOT / "dataset" / "masked_dataset")
    mask_modes: tuple = MASK_MODES
    chunk_size: int = 510
    chunking: str = "bert"                    # "bert": same chunks as the BERT models | "words": own word-level chunker
    model_name: str = BertConfig.model_name    # tokenizer used for chunking = the one of the BERT models
    count_types: tuple = COUNT_TYPES
    normalize: tuple = (False, True)          # per-genre centering + std scaling before the SVM
    c_values: tuple = C_VALUES
    seeds: tuple = (42,)                       # e.g. (42, 43, 44, 45, 46) for 5 seeds
    max_features: int | None = None            # no cap in the first version (n-gram models only)
    max_dense_gb: float = 2.0                  # `normalize=True` needs a dense matrix: skip the point above this size
    svm_tol: float = 1e-3                      # same solver settings as the frozen BERT model
    svm_max_iter: int = 2000
    n_jobs: int = 1                            # threads used to fit the different C values
    output_dir: str = ""                       # filled by main()


# --------------------------------------------------------------------------------------------- chunks
# One token = a placeholder ([NOUN] ...), a word (with internal apostrophes), a number, or one punctuation mark.
_PH = "|".join(PLACEHOLDER_TAGS)
TOKEN_RE = re.compile(rf"\[(?:{_PH})\]|[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]|_")


def chunk_texts(text: str, chunk_size: int) -> list[str]:
    """Split one document into chunks of `chunk_size` tokens and return the ORIGINAL text of each chunk.

    Same rule as `common.chunking.chunk_ids`: non-overlapping windows; a final tail shorter than half a chunk is
    dropped, unless it is the only chunk. The chunk text is sliced from the original string, so spacing, case and
    placeholders are untouched.
    """
    spans = [m.span() for m in TOKEN_RE.finditer(text)]
    chunks = []
    for start in range(0, len(spans), chunk_size):
        piece = spans[start:start + chunk_size]
        if len(piece) < chunk_size // 2 and chunks:
            break
        chunks.append(text[piece[0][0]:piece[-1][1]])
    return chunks


def _ids_and_spans(text: str, ptok: PlaceholderTokenizer):
    """Token ids exactly as `PlaceholderTokenizer.encode` makes them, plus the (start, end) character span of each."""
    ids, spans, seg_texts, seg_starts, ph_spans, ph_tags = [], [], [], [], [], []
    last = 0
    for m in PLACEHOLDER_RE.finditer(text):
        seg_texts.append(text[last:m.start()]); seg_starts.append(last)
        ph_spans.append(m.span()); ph_tags.append(m.group(1))
        last = m.end()
    seg_texts.append(text[last:]); seg_starts.append(last)

    enc = ptok.tok(seg_texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    for i, (seg_ids, seg_off) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
        ids += seg_ids
        spans += [(seg_starts[i] + a, seg_starts[i] + b) for a, b in seg_off]
        if i < len(ph_tags):
            ids.append(ptok.placeholder_ids[ph_tags[i]])
            spans.append(ph_spans[i])
    return ids, spans


def bert_chunk_texts(text: str, ptok: PlaceholderTokenizer, chunk_size: int) -> list[str]:
    """Same chunks as the BERT models, returned as ORIGINAL text.

    The document is tokenized exactly as in `PlaceholderTokenizer.encode` (the text between two placeholders goes
    through the BERT tokenizer, each placeholder is ONE token) but keeping the character offsets of every token.
    The ids are cut with the same `chunk_ids` function used for BERT, and every chunk is "de-tokenized" by slicing
    the original string from the first to the last character of its tokens. Unlike `tokenizer.decode`, this is
    lossless: no [UNK], no changed spacing, case kept, placeholders stay as "[NOUN]".
    """
    ids, spans = _ids_and_spans(text, ptok)
    chunks, start = [], 0
    for piece in chunk_ids(ids, chunk_size):
        end = start + len(piece)
        chunks.append(text[spans[start][0]:spans[end - 1][1]])
        start = end
    return chunks


def make_bert_tokenizer(cfg: "StyloConfig") -> PlaceholderTokenizer:
    """The tokenizer of the BERT models (same model name and placeholder words as `frozen_config.Config`)."""
    ptok = PlaceholderTokenizer(cfg.model_name, BertConfig().placeholder_words)
    if not getattr(ptok.tok, "is_fast", False):
        raise ValueError(f"{cfg.model_name} needs a fast tokenizer (character offsets)")
    return ptok


def verify_chunking(docs: pd.DataFrame, ptok: PlaceholderTokenizer, chunk_size: int, n: int = 10) -> None:
    """Safety check on the first documents: the token ids used here are exactly those of the BERT code."""
    for d in docs.head(n).itertuples(index=False):
        if _ids_and_spans(d.text, ptok)[0] != ptok.encode(d.text)[0]:
            raise AssertionError(f"{d.doc_id}: token ids differ from PlaceholderTokenizer.encode (BERT chunks would not match)")


def build_chunks(docs: pd.DataFrame, chunk_size: int, mask_mode: str, ptok: PlaceholderTokenizer | None = None) -> pd.DataFrame:
    """Columns: doc_id, split, author, genre, chunk_idx, text.  `ptok` given -> BERT chunks, else own word chunker."""
    rows, found = [], set()
    for d in docs.itertuples(index=False):
        found.update(PLACEHOLDER_RE.findall(d.text))
        pieces = bert_chunk_texts(d.text, ptok, chunk_size) if ptok is not None else chunk_texts(d.text, chunk_size)
        for k, t in enumerate(pieces):
            rows.append((d.doc_id, d.split, d.author, d.genre, k, t))
    unexpected = found - set(MODE_TAGS[mask_mode])
    if unexpected:
        raise ValueError(f"mask_mode='{mask_mode}' but the texts contain {sorted(unexpected)}: wrong dataset folder?")
    if not rows:
        raise ValueError("no chunks produced")
    return pd.DataFrame(rows, columns=["doc_id", "split", "author", "genre", "chunk_idx", "text"])


def sentence_lengths(text: str, n_words_of) -> list[int]:
    """Length (in words) of every sentence; sentences end at . ! ? (placeholders contain none of them)."""
    lens = [n_words_of(p) for p in re.split(r"[.!?]+", text)]
    return [n for n in lens if n > 0] or [0]


# --------------------------------------------------------------------------------- feature post-processing
def genre_normalize(x: np.ndarray, genre: np.ndarray) -> np.ndarray:
    """Per-genre centering + std scaling: same formula as `frozen_svm.build_features` (std with ddof=0,
    dimensions with std <= 1e-8 are not divided). Statistics are taken on the chunks of each genre."""
    x = np.array(x, dtype=np.float32, copy=True)
    for g in np.unique(genre):
        idx = genre == g
        x[idx] -= x[idx].mean(axis=0, keepdims=True)
        std = x[idx].std(axis=0, keepdims=True)
        x[idx] /= np.where(std > 1e-8, std, 1.0)
    return x


@dataclass
class ModelSpec:
    """What a model file has to say: its name and how to build the (unfitted) count vectorizer."""
    name: str
    make_vectorizer: Callable[[str, StyloConfig], CountVectorizer]       # (mask_mode, cfg) -> vectorizer
    description: str = ""
    count_types: tuple | None = None          # None = use the config; hand-made statistics only make sense as "count" (raw values)
    extra: dict = field(default_factory=dict)


@dataclass
class SplitData:
    doc_ids: np.ndarray
    doc_authors: np.ndarray
    chunk_doc: np.ndarray            # chunk -> index into doc_ids
    chunk_author: np.ndarray
    genre: np.ndarray                # one genre per chunk
    texts: list


def _split_data(chunks: pd.DataFrame) -> SplitData:
    doc_ids, chunk_doc = np.unique(chunks.doc_id.to_numpy(), return_inverse=True)
    first = pd.Series(chunks.author.to_numpy()).groupby(chunk_doc).first()
    return SplitData(doc_ids, first.reindex(range(len(doc_ids))).to_numpy(), chunk_doc,
                     chunks.author.to_numpy(), chunks.genre.to_numpy(), chunks.text.tolist())


def _fit_svm(x_tr, y_tr, c: float, seed: int, cfg: StyloConfig) -> LinearSVC:
    clf = LinearSVC(C=float(c), class_weight="balanced", dual="auto", tol=cfg.svm_tol,
                    max_iter=cfg.svm_max_iter, random_state=seed)
    return clf.fit(x_tr, y_tr)


def _score(clf, x, sd: SplitData) -> dict:
    metrics, ids, true, pred = evaluate_svm(clf, x, sd.chunk_doc, sd.doc_authors)
    metrics["_doc_ids"], metrics["_true"], metrics["_pred"] = sd.doc_ids[ids], true, pred
    return metrics


def _selection_key(row: dict):
    return (row["val_doc_macro_f1"], row["val_doc_acc"], row["val_chunk_acc"])


# ------------------------------------------------------------------------------------------------ main
def run(spec: ModelSpec, cfg: StyloConfig) -> None:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== {spec.name}: {spec.description}")
    grid_rows, test_rows = [], []
    t_start = time.time()
    ptok = make_bert_tokenizer(cfg) if cfg.chunking == "bert" else None

    for mask_mode in cfg.mask_modes:
        docs = read_documents(cfg.masked_root, mask_mode)
        if mask_mode == cfg.mask_modes[0]:
            check_split_design(docs)
        if ptok is not None:
            verify_chunking(docs, ptok, cfg.chunk_size)
        chunks = build_chunks(docs, cfg.chunk_size, mask_mode, ptok)
        parts = {s: _split_data(chunks[chunks.split == s].reset_index(drop=True)) for s in ("train", "validation", "test")}
        print(f"[{mask_mode}] chunks: " + ", ".join(f"{s}={len(p.texts)}" for s, p in parts.items()))

        winners = {}
        # ---- features fitted on TRAIN only (vocabulary), then applied to VL and TS
        t0 = time.time()
        vec = spec.make_vectorizer(mask_mode, cfg)
        counts = {"train": vec.fit_transform(parts["train"].texts)}
        counts["validation"] = vec.transform(parts["validation"].texts)
        counts["test"] = vec.transform(parts["test"].texts)
        n_features = counts["train"].shape[1]
        t_feat = time.time() - t0
        print(f"[{mask_mode}] {n_features} features, extracted in {t_feat:.1f}s")

        for count_type in (spec.count_types or cfg.count_types):
            if count_type == "tfidf":
                tfidf = TfidfTransformer().fit(counts["train"])
                mats = {s: tfidf.transform(m) for s, m in counts.items()}
            else:
                mats = {s: m.astype(np.float32) for s, m in counts.items()}

            for normalize in cfg.normalize:
                dense_gb = sum(m.shape[0] for m in mats.values()) * n_features * 4 / 1e9
                base = {"model": spec.name, "mask_mode": mask_mode, "count_type": count_type, "normalize": normalize,
                        "chunk_size": cfg.chunk_size, "n_features": n_features, "feature_time_s": round(t_feat, 2),
                        "n_train_chunks": len(parts["train"].texts)}
                if normalize and dense_gb > cfg.max_dense_gb:
                    print(f"[{mask_mode}/{count_type}/normalize] SKIPPED: dense matrix would need {dense_gb:.1f} GB "
                          f"(> {cfg.max_dense_gb} GB); use --max-features")
                    grid_rows.append({**base, "status": f"skipped_dense_{dense_gb:.0f}GB"})
                    continue

                t0 = time.time()
                if normalize:
                    x = {s: genre_normalize(m.toarray() if sp.issparse(m) else m, parts[s].genre) for s, m in mats.items()}
                    scaler = StandardScaler().fit(x["train"])
                else:
                    x = mats
                    scaler = StandardScaler(with_mean=False).fit(x["train"])
                x = {s: scaler.transform(m) for s, m in x.items()}
                t_prep = time.time() - t0

                for seed in cfg.seeds:
                    def fit_one(c):
                        t1 = time.time()
                        clf = _fit_svm(x["train"], parts["train"].chunk_author, c, seed, cfg)
                        tr, va = _score(clf, x["train"], parts["train"]), _score(clf, x["validation"], parts["validation"])
                        return {**base, "seed": seed, "C": c, "status": "ok",
                                "train_chunk_err": 1 - tr["chunk_acc"], "train_doc_acc": tr["doc_acc"],
                                "val_chunk_acc": va["chunk_acc"], "val_doc_acc": va["doc_acc"],
                                "val_doc_macro_f1": va["doc_macro_f1"], "fit_time_s": round(time.time() - t1, 2),
                                "prep_time_s": round(t_prep, 2), "n_iter": int(np.max(clf.n_iter_))}
                    rows = Parallel(n_jobs=cfg.n_jobs, prefer="threads")(delayed(fit_one)(c) for c in cfg.c_values)
                    grid_rows += rows
                    best = max(rows, key=_selection_key)
                    print(f"[{mask_mode}/{count_type}/norm={int(normalize)}/seed={seed}] best C={best['C']} "
                          f"VL doc_acc={best['val_doc_acc']:.3f} macro-F1={best['val_doc_macro_f1']:.3f}")
                    key = (normalize, seed)           # condition = (mask_mode, normalize); count_type and C are tuned inside
                    if key not in winners or _selection_key(best) > _selection_key(winners[key]["row"]):
                        winners[key] = {"row": best, "x": x}      # keep only the best matrices of the condition

        # ---- test: only the selected setting of every condition (the model is fitted on TR only)
        for (normalize, seed), w in winners.items():
            r = w["row"]
            clf = _fit_svm(w["x"]["train"], parts["train"].chunk_author, r["C"], seed, cfg)
            te = _score(clf, w["x"]["test"], parts["test"])
            test_rows.append({**r, "test_chunk_acc": te["chunk_acc"], "test_doc_acc": te["doc_acc"],
                              "test_doc_macro_f1": te["doc_macro_f1"]})
            pd.DataFrame({"doc_id": te["_doc_ids"], "true_author": te["_true"], "pred_author": te["_pred"]}).to_csv(
                out / f"test_predictions_{spec.name}_{mask_mode}_norm{int(normalize)}_seed{seed}.csv", index=False)
        winners.clear()
        counts = mats = x = parts = None              # free the big matrices before the next mask_mode

    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / f"{spec.name}_results.csv", index=False)
    test = pd.DataFrame(test_rows)
    test.to_csv(out / f"{spec.name}_test.csv", index=False)
    if len(cfg.seeds) > 1 and len(test):
        keys = ["model", "mask_mode", "normalize"]
        metrics = [c for c in test.columns if c.startswith(("val_", "test_")) or c == "train_chunk_err"]
        agg = test.groupby(keys)[metrics].agg(["mean", "std"])
        agg.columns = ["_".join(c) for c in agg.columns]
        agg.reset_index().to_csv(out / f"{spec.name}_test_mean_std.csv", index=False)
    print(f"\nDone in {time.time() - t_start:.0f}s. Files in {out}")
    if len(test):
        cols = ["mask_mode", "count_type", "normalize", "C", "val_doc_macro_f1", "test_chunk_acc", "test_doc_acc", "test_doc_macro_f1"]
        print(test[cols].round(3).to_string(index=False))


def main(spec: ModelSpec, argv=None) -> None:
    ap = argparse.ArgumentParser(description=spec.description)
    ap.add_argument("--masked-root", default=StyloConfig.masked_root)
    ap.add_argument("--mask-modes", nargs="+", default=list(MASK_MODES), choices=MASK_MODES)
    ap.add_argument("--chunk-size", type=int, default=510)
    ap.add_argument("--chunking", choices=("bert", "words"), default="bert",
                    help="bert = the same 510-BERT-token chunks as the BERT models (default); words = own word-level chunker, no transformers needed")
    ap.add_argument("--model-name", default=BertConfig.model_name, help="tokenizer for --chunking bert")
    ap.add_argument("--count-types", nargs="+", default=None, choices=COUNT_TYPES,
                    help="default: both for the n-gram / function-word / punctuation models, only raw values for the statistics models")
    ap.add_argument("--normalize", nargs="+", type=int, default=[0, 1], choices=[0, 1])
    ap.add_argument("--c-values", nargs="+", type=float, default=list(C_VALUES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--max-features", type=int, default=None, help="cap on the number of n-gram features (default: none)")
    ap.add_argument("--max-dense-gb", type=float, default=8.0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--output-dir", default=str(_STYLO_DIR / "outputs" / spec.name))
    a = ap.parse_args(argv)
    cfg = StyloConfig(masked_root=a.masked_root, mask_modes=tuple(a.mask_modes), chunk_size=a.chunk_size, chunking=a.chunking, model_name=a.model_name,
                      count_types=tuple(a.count_types or spec.count_types or COUNT_TYPES), normalize=tuple(bool(n) for n in a.normalize),
                      c_values=tuple(a.c_values), seeds=tuple(a.seeds), max_features=a.max_features,
                      max_dense_gb=a.max_dense_gb, n_jobs=a.n_jobs, output_dir=a.output_dir)
    if len(cfg.mask_modes) == len(MASK_MODES):
        check_consistency(cfg.masked_root)
    run(spec, cfg)
