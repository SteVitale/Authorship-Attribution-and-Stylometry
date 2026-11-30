"""Lexical statistics model: 5 numbers per chunk.

  vocab_size        number of distinct word types (lower-cased)
  ttr               type-token ratio = vocab_size / n_tokens
  n_hapax           word types that occur exactly once in the chunk
  hapax_ratio       n_hapax / vocab_size
  std_word_len      standard deviation (ddof=0) of the word length in characters (real words only)

Tokens are the words and the placeholders (each placeholder is one type, kept as written); numbers and punctuation
are ignored. `count_type` is not a hyperparameter here: raw values are used.

Run:  python stylometry/src/lexical_stats.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from stylo_common import ModelSpec, StyloConfig, main
from word_ngram import word_tokens

FEATURES = ["vocab_size", "ttr", "n_hapax", "hapax_ratio", "std_word_len"]


def chunk_stats(text: str) -> list[float]:
    words = word_tokens(text)
    counts = Counter(words)
    v, n = len(counts), max(len(words), 1)
    hapax = sum(1 for c in counts.values() if c == 1)
    lens = [len(w) for w in words if not w.startswith("[")]
    return [v, v / n, hapax, hapax / max(v, 1), float(np.std(lens)) if lens else 0.0]


def transform(texts) -> np.ndarray:
    return np.array([chunk_stats(t) for t in texts], dtype=np.float32)


def make_vectorizer(mask_mode: str, cfg: StyloConfig):
    return FunctionTransformer(transform)


SPEC = ModelSpec(name="lexical_stats", make_vectorizer=make_vectorizer, count_types=("count",),
                 description="lexical statistics (vocabulary, TTR, hapax legomena, word-length std) + SVM")

if __name__ == "__main__":
    main(SPEC)
