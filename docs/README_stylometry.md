# Stylometric Models

Code in `encoder_stylometry_feature/src/`. One file per feature family, all built on `stylo_common.py`. Every model is trained and evaluated with the same protocol as the BERT models (same data layer, same chunk rule, same SVM, same metric function), so results are directly comparable.

```text
encoder_stylometry_feature/
├── src/
│   ├── stylo_common.py     # shared pipeline: chunks, features, grid search, test, outputs
│   ├── basic_stats.py      # 7 surface statistics
│   ├── punctuation.py      # frequency of each punctuation mark
│   ├── lexical_stats.py    # 5 vocabulary-richness statistics
│   ├── function_words.py   # spaCy English stop-word frequencies
│   ├── word_ngram.py       # word bigrams
│   └── char_ngram.py       # character n-grams
└── outputs/<model_name>/   # results of each model
```

---

## 1. Pipeline

Implemented once in `stylo_common.run()` and shared by all models. For every `mask_mode`:

```text
read_documents (encoder_bert_embedding/src/common/data.py)
   ▼
build_chunks            510-token chunks, original text of each chunk
   ▼
vectorizer.fit(train)   vocabulary fitted on TRAIN chunks only
vectorizer.transform(validation, test)
   ▼
for count_type in {count, tfidf}:                 # tf-idf (idf fitted on train)
  for normalize in {False, True}:                 # per-genre centering + scaling
      StandardScaler -> LinearSVC, one fit per C
      score on VALIDATION
   ▼
select best (count_type, C) per condition (mask_mode, normalize, seed)  -> fit on TRAIN -> score on TEST
```

### Chunks

`chunk_texts` cuts each document into non-overlapping windows of `chunk_size` (default 510) tokens, where a token is a word (internal apostrophes kept), a number, a punctuation mark or a placeholder (`TOKEN_RE`). The tail rule is the same as `common/chunking.py`: a final piece shorter than half a chunk is dropped unless it is the only chunk. Each chunk keeps the **original text** (spacing, case, placeholders untouched). `build_chunks` raises if the placeholders found do not match the `mask_mode` (wrong dataset folder).

### Features

- The vectorizer is built by the model file (`make_vectorizer(mask_mode, cfg)`), fitted on the train chunks only, then applied to validation and test.
- `count_type = tfidf` applies `TfidfTransformer` (fitted on train) on top of the counts; `count` uses raw values.
- `normalize = True` (`genre_normalize`): for every genre, subtract the per-genre mean and divide by the per-genre std (dims with std ≤ 1e-8 are not divided), then `StandardScaler`. This makes the matrix **dense**. `normalize = False` keeps the matrix sparse (`StandardScaler(with_mean=False)`).
- Points with `normalize=True` whose dense matrix would exceed `--max-dense-gb` are skipped and marked `skipped_dense_<N>GB` in the results CSV. Use `--max-features` to reduce the size.

### Classifier and selection

- `LinearSVC(class_weight="balanced", dual="auto", tol=1e-3, max_iter=5000)` after `StandardScaler`. `C` ∈ `1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10`.
- Metrics (same function as the BERT models, `frozen_svm.evaluate_svm`): `chunk_acc`, `doc_acc`, `doc_macro_f1`. Document prediction = mean of chunk decision scores, then `argmax`.
- Ranking on validation: `(val_doc_macro_f1, val_doc_acc, val_chunk_acc)`.
- A **condition** is `(mask_mode, normalize, seed)`; `count_type` and `C` are tuned inside it. The selected setting is refit on **train only** and scored on test.
- `seed` only affects the `LinearSVC` random state.

### Grid size

| Model type | Grid per `mask_mode` | Total (3 mask modes) |
|---|---|---|
| Vocabulary models (`count_type` tuned) | 2 count types × 2 normalize × 11 C = 44 | 132 |
| Statistics models (`count` only) | 1 × 2 × 11 = 22 | 66 |

---

## 2. Models

| File | `name` | Features | `count_type` tuned |
|---|---|---|---|
| `basic_stats.py` | `basic_stats` | 7 values: `n_chars`, `n_words`, `n_sentences`, `avg_word_len`, `avg_sent_len`, `std_sent_len`, `punct_per_word` | no (raw) |
| `punctuation.py` | `punctuation` | count of each punctuation mark (set learned on train) | yes |
| `lexical_stats.py` | `lexical_stats` | 5 values: `vocab_size`, `ttr`, `n_hapax`, `hapax_ratio`, `std_word_len` | no (raw) |
| `function_words.py` | `function_words` | frequency of each word of the spaCy English stop-word list (fixed vocabulary) | yes |
| `word_ngram.py` | `word_bigram` | word bigrams, `min_df=5` | yes |
| `char_ngram.py` | `char_<n>gram` (see below) | character n-grams, `min_df=50` | yes |

Placeholder handling (`[NOUN]`, `[VERB]`, `[MASK]`, ...):

- **Counts as one unit** in `char_ngram.py` (replaced by a private-use Unicode character, mapped back in feature names) and in `word_ngram.py` / the statistics models (one token, kept as written).
- **Ignored** in `punctuation.py` (removed before counting, so the brackets are not counted) and `function_words.py`.

Other details:

- Words are lower-cased; punctuation and numbers are not words (`word_tokens` in `word_ngram.py`, also imported by `basic_stats.py` and `lexical_stats.py`).
- `function_words.py` splits contractions like spaCy (`don't` → `do` + `n't`). Only the spaCy stop-word list is needed, not the language model.
- Sentences (`basic_stats.py`) are split naively at `. ! ?`: abbreviations such as `Mr.` also split.
- Avg/std word length skip placeholders (their length is unknown).

### Character n-gram range

The n-gram range is set by `NGRAM_RANGE` at the top of `char_ngram.py`:

```python
NGRAM_RANGE = (2, 5)   # 2-, 3-, 4- and 5-grams together
NGRAM_RANGE = (2, 2)   # character bigrams only  (current value in the file)
```

The model name and output folder follow the range: `(2, 2)` → `char_2gram`, `(2, 5)` → `char_2to5gram`.

---

## 3. Running

Run from the repository root (each file is a standalone script):

```bash
python encoder_stylometry_feature/src/char_ngram.py     --max-features 768 --max-dense-gb 2.0 --n-jobs 4
python encoder_stylometry_feature/src/word_ngram.py     --max-features 768 --max-dense-gb 2.0 --n-jobs 4
python encoder_stylometry_feature/src/function_words.py --n-jobs 4
python encoder_stylometry_feature/src/punctuation.py    --n-jobs 4
python encoder_stylometry_feature/src/lexical_stats.py  --n-jobs 4
python encoder_stylometry_feature/src/basic_stats.py    --n-jobs 4

# several seeds, one mask mode
python encoder_stylometry_feature/src/word_ngram.py --mask-modes none --seeds 42 43 44 45 46
```

| Flag | Default | Meaning |
|---|---|---|
| `--masked-root` | `<repo>/dataset/masked_dataset` | Pre-masked dataset root. |
| `--mask-modes` | `none ner content` | Mask modes to run. |
| `--chunk-size` | `510` | Tokens per chunk. |
| `--count-types` | model default | `count`, `tfidf` or both. Statistics models always use `count`. |
| `--normalize` | `0 1` | Per-genre normalization off / on. |
| `--c-values` | 11 values (see above) | `C` grid. |
| `--seeds` | `42` | `LinearSVC` seeds; with more than one, mean/std is written. |
| `--max-features` | none | Cap on the number of n-gram features (`char_ngram.py`, `word_ngram.py`). Pass `768` for parity with the BERT embedding size. |
| `--max-dense-gb` | `8.0` | Skip `normalize=True` points whose dense matrix is larger. |
| `--n-jobs` | `1` | Threads used to fit the different `C` values. |
| `--output-dir` | `encoder_stylometry_feature/outputs/<name>` | Output folder. |

Requirements: `spacy` (only for `function_words.py`), plus the packages of the repo `requirements.txt`. The scripts import the data layer, `PlaceholderTokenizer` constants and `evaluate_svm` from `encoder_bert_embedding/src/`.

---

## 4. Outputs

In `encoder_stylometry_feature/outputs/<name>/`:

| File | Content |
|---|---|
| `<name>_results.csv` | Every grid point: `mask_mode`, `count_type`, `normalize`, `C`, `seed`, `n_features`, `train_chunk_err`, `train_doc_acc`, `val_chunk_acc`, `val_doc_acc`, `val_doc_macro_f1`, timings (`feature_time_s`, `prep_time_s`, `fit_time_s`), `n_iter`, `status` (`ok` or `skipped_dense_<N>GB`). |
| `<name>_test.csv` | Selected setting of every condition `(mask_mode, normalize, seed)` with `test_chunk_acc`, `test_doc_acc`, `test_doc_macro_f1`. |
| `test_predictions_<name>_<mask_mode>_norm<0/1>_seed<s>.csv` | Document-level `doc_id, true_author, pred_author`. |
| `<name>_test_mean_std.csv` | Mean and std over seeds per `(model, mask_mode, normalize)`. Written only when more than one seed is run. |

The prediction files have the same columns as the BERT ones, so they can be compared with the BERT predictions by `doc_id`.

---

## 5. Adding a model

Create a file in `src/` that provides a `ModelSpec` and calls `main`:

```python
from sklearn.feature_extraction.text import CountVectorizer
from stylo_common import ModelSpec, StyloConfig, main

def make_vectorizer(mask_mode: str, cfg: StyloConfig) -> CountVectorizer:
    return CountVectorizer(...)          # unfitted; fitted on train chunks by the pipeline

SPEC = ModelSpec(name="my_model", make_vectorizer=make_vectorizer,
                 description="what it does",
                 count_types=None)       # None = tune count/tfidf; ("count",) = raw values only

if __name__ == "__main__":
    main(SPEC)
```

For fixed-length hand-made statistics, return a `FunctionTransformer` (see `basic_stats.py`) and set `count_types=("count",)`.