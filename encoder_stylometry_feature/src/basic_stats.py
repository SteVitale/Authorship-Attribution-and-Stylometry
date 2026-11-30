"""Basic statistics model: 7 numbers per chunk.

  n_chars          characters of the chunk (a placeholder counts as ONE character, as in the char n-gram model)
  n_words          words + placeholders (numbers and punctuation are not words)
  n_sentences      segments ending with . ! ?  (naive splitter: abbreviations such as "Mr." also split)
  avg_word_len     mean length in characters of the real words (placeholders are skipped: their length is unknown)
  avg_sent_len     mean sentence length in words
  std_sent_len     standard deviation (ddof=0) of the sentence length in words
  punct_per_word   punctuation marks / words

`count_type` is not a hyperparameter here (tf-idf of lengths makes no sense): raw values are used.

Run:  python stylometry/src/basic_stats.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from stylo_common import PLACEHOLDER_RE, ModelSpec, StyloConfig, main, sentence_lengths
from word_ngram import word_tokens

FEATURES = ["n_chars", "n_words", "n_sentences", "avg_word_len", "avg_sent_len", "std_sent_len", "punct_per_word"]
_PUNCT = __import__("re").compile(r"[^\w\s]")


def _n_words(text: str) -> int:
    return len(word_tokens(text))


def chunk_stats(text: str) -> list[float]:
    words = word_tokens(text)
    real = [w for w in words if not w.startswith("[")]
    sent = sentence_lengths(text, _n_words)
    n_punct = len(_PUNCT.findall(PLACEHOLDER_RE.sub(" ", text)))
    n_words = max(len(words), 1)
    return [len(PLACEHOLDER_RE.sub("x", text)), len(words), len(sent),
            float(np.mean([len(w) for w in real])) if real else 0.0,
            float(np.mean(sent)), float(np.std(sent)), n_punct / n_words]


def transform(texts) -> np.ndarray:
    return np.array([chunk_stats(t) for t in texts], dtype=np.float32)


def make_vectorizer(mask_mode: str, cfg: StyloConfig):
    return FunctionTransformer(transform)


SPEC = ModelSpec(name="basic_stats", make_vectorizer=make_vectorizer, count_types=("count",),
                 description="basic text statistics (chars, words, sentences, lengths, punctuation per word) + SVM")

if __name__ == "__main__":
    main(SPEC)
