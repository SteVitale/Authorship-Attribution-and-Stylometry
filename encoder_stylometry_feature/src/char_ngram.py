"""Character n-gram model (2-, 3-, 4- and 5-grams together).

Placeholders ([NOUN], [VERB], [MASK], ...) are ONE symbol each: they are never split into characters, so for
"the [NOUN] [VERB] no" the 3-grams are  "the", "he ", "e [NOUN]", " [NOUN] ", "[NOUN] [VERB]", ... with each
placeholder counted as a single character. The feature names keep the original placeholder text.

Implementation: every placeholder is replaced by a private-use Unicode character before the n-grams are built,
and mapped back in the feature names.

Run:  python stylometry/src/char_ngram.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer

from stylo_common import PLACEHOLDER_RE, PLACEHOLDER_TAGS, ModelSpec, StyloConfig, main

NGRAM_RANGE = (2, 5)
# one private-use character per placeholder (U+E000 ...): cannot occur in the Gutenberg text
TAG_TO_CHAR = {tag: chr(0xE000 + i) for i, tag in enumerate(PLACEHOLDER_TAGS)}
CHAR_TO_TAG = {c: f"[{t}]" for t, c in TAG_TO_CHAR.items()}


def encode_placeholders(text: str) -> str:
    return PLACEHOLDER_RE.sub(lambda m: TAG_TO_CHAR[m.group(1)], text)


def decode_feature_name(name: str) -> str:
    return "".join(CHAR_TO_TAG.get(c, c) for c in name)


def make_vectorizer(mask_mode: str, cfg: StyloConfig, ngram_range=NGRAM_RANGE) -> CountVectorizer:
    # analyzer="char": whitespace runs are collapsed to one space by scikit-learn; case is kept
    return CountVectorizer(analyzer="char", ngram_range=tuple(ngram_range), lowercase=False,
                           preprocessor=encode_placeholders, max_features=cfg.max_features, dtype="float32", min_df=50)


SPEC = ModelSpec(name="char_ngram", make_vectorizer=make_vectorizer,
                 description="character 2-5-grams (placeholders = 1 symbol) + SVM")

if __name__ == "__main__":
    import argparse
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--ngram-range", nargs=2, type=int, default=list(NGRAM_RANGE), metavar=("MIN", "MAX"),
                     help="e.g. --ngram-range 2 2 for character 2-grams only (default: 2 5)")
    known, rest = pre.parse_known_args()
    lo, hi = known.ngram_range
    name = "char_ngram" if (lo, hi) == NGRAM_RANGE else f"char_{lo}gram" if lo == hi else f"char_{lo}_{hi}gram"
    spec = ModelSpec(name=name, make_vectorizer=lambda m, c: make_vectorizer(m, c, (lo, hi)),
                     description=f"character {lo}-{hi}-grams (placeholders = 1 symbol) + SVM")
    main(spec, rest)
