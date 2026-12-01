"""Word bigram model: pairs of consecutive words.

Tokens are lower-cased words; punctuation is ignored; each placeholder ([NOUN], [VERB], ...) is one token that
is kept exactly as written, so "the [NOUN] [VERB] no" gives the bigrams "the [NOUN]", "[NOUN] [VERB]", "[VERB] no".

Run:  python stylometry/src/word_ngram.py [--mask-modes none ner content] [--seeds 42 43 ...]
"""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer

from stylo_common import PLACEHOLDER_RE, TOKEN_RE, ModelSpec, StyloConfig, main


def word_tokens(text: str) -> list[str]:
    """Words (lower-cased) and placeholders (unchanged); punctuation and numbers are dropped."""
    out = []
    for m in TOKEN_RE.finditer(text):
        t = m.group(0)
        if PLACEHOLDER_RE.fullmatch(t):
            out.append(t)
        elif t[0].isalpha():
            out.append(t.lower().replace("’", "'"))
    return out


def make_vectorizer(mask_mode: str, cfg: StyloConfig) -> CountVectorizer:
    return CountVectorizer(tokenizer=word_tokens, token_pattern=None, lowercase=False, ngram_range=(2, 2),
                           max_features=cfg.max_features, dtype="float32", min_df=50)


SPEC = ModelSpec(name="word_bigram", make_vectorizer=make_vectorizer,
                 description="word bigrams (placeholders = 1 token) + SVM")

if __name__ == "__main__":
    main(SPEC)
