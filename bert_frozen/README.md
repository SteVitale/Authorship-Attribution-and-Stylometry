# Authorship Attribution: frozen BERT + linear SVM

## What the code does

Given a set of books written by a fixed set of authors, it predicts **who wrote each book**.

```
pre-masked documents (TR / VL / TS), one dataset per mask_mode: none | ner | content
   (already cleaned: Gutenberg header/footer and the author's own name removed)
   -> tokenization (every placeholder = exactly ONE token) -> chunks of N tokens
   -> frozen BERT (bert-base-cased, layer group "middle" or "last", pooling mean or cls)
   -> optional per-genre centering (center) and z-score (scale_by_genre)
   -> standardization -> optional L2 normalization (l2_normalize)
   -> linear soft-margin SVM (one-vs-rest: one binary SVM per author)
   -> chunk prediction -> document prediction (mean of the chunk scores)
```

BERT is never trained. Only the SVM is. The masking (spaCy) is done **outside** this project: here `mask_mode` only selects which pre-masked dataset is read.

## Objectives

1. Measure how well frozen BERT embeddings + SVM attribute books to authors **when the genre changes** (the test genre is never seen in training).
2. Separate **style from content**: does masking (`mask_mode`) or removing the genre mean (`center`) change the result, and is the change statistically significant?

## Hyperparameters (selected on VL)

Edit them in `config.py` (`grid`). Values below are the defaults.

| Name | Values | Level | Meaning |
|---|---|---|---|
| `mask_mode` | none / ner / content | dataset | which folder of `masked_dataset/` is read. `ner`: named entities, proper nouns and numbers -> `[MASK]`. `content`: every NOUN, PROPN, VERB, ADJ, ADV, NUM -> `[NOUN]` `[PROPN]` `[VERB]` `[ADJ]` `[ADV]` `[NUM]` (no `[MASK]`, stop words included). See `python make_masked_dataset.py --describe` |
| `chunk_size` | 256, 510 | text | tokens per chunk (max 510) |
| `pooling` | mean / cls | BERT | mean of the text tokens / embedding of the `[CLS]` token (both come from the same BERT run) |
| `layer_group` | last / middle | BERT | mean of layers 10-12 / 6-9 (`layer_groups` in config; all groups come from one BERT run) |
| `center` | off / on | NumPy | subtract the mean embedding of each genre |
| `scale_by_genre` | off / on | NumPy | also divide by the per-genre std (z-score). Needs `center=on`: the invalid combination is skipped |
| `l2_normalize` | off / on | classifier | unit-norm vectors after standardization (angle / cosine only) |
| `C` | 0.01, 0.1, 1 | classifier | SVM soft-margin parameter |

**Conditions.** `condition_axes` (default `mask_mode`, `center`, `layer_group`) defines the ablation conditions: for each combination the best setting of all the other hyperparameters is selected on VL, then confusion matrices and McNemar (vs the `baseline` in config) are computed.

**Cost.** BERT runs = `mask_mode` x `chunk_size`. One run writes both poolings and all layer groups. Everything else is NumPy/SVM only.

## Placeholders and tokenization

The masked texts contain `[MASK]` (`ner`) and `[NOUN]` `[PROPN]` `[VERB]` `[ADJ]` `[ADV]` `[NUM]` (`content`). In `bert-base-cased` only `[MASK]` is a single (special) token: the others would be split into pieces (`[`, `NO`, `##UN`, `]`), so `content` would waste chunk space and would not be comparable with `ner`. `embed.py` therefore cuts the text at every placeholder and gives each one a single token id: **all** of them, `[MASK]` included, become the plain words in `Config.placeholder_words` (`mask`, `noun`, `name`, `verb`, `quality`, `manner`, `number`), so `ner` and `content` are treated in exactly the same way (set `"MASK": None` to use BERT's special mask token instead). At start-up the code checks that each word is a single token and stops with an error otherwise (then pick another word in config). While building a cache it prints the share of placeholder tokens of each (mask_mode, chunk_size). The dataset files are never modified. If you change `placeholder_words` the cache is recomputed automatically.

## Metrics

| Metric | Level | Notes |
|---|---|---|
| `chunk_acc` | chunk | accuracy of single chunks |
| `doc_acc` | document | accuracy after averaging the chunk scores of each book |
| `doc_macro_f1` | document | macro-F1 over the authors present in the evaluated set (**selection metric**; ties: `doc_acc`, then `chunk_acc`) |
| Confusion matrix | document | rows = true author, columns = predicted author |
| McNemar test | document | exact test; baseline vs each other condition; p-value |

## Requirements

Python >= 3.10, scikit-learn >= 1.3 (`LinearSVC(dual="auto")`), torch, transformers, pandas, numpy, scipy, tqdm.
spaCy is **not** needed any more.

A GPU speeds up the BERT encoding but is not required.

## Folder structure

```
svm_pipeline/
├── README.md
├── requirements.txt
├── config.py        # all settings (paths, encoder, hyperparameter grid)
├── data.py          # read the pre-masked datasets, consistency check
├── embed.py         # chunking, frozen BERT (layer groups), cache
├── features.py      # per-genre centering / z-score, feature matrix builder
├── metrics.py       # chunk/doc metrics, confusion matrix, McNemar
├── run.py           # entry point: `cache`, `search`, `test`, `merge`
├── check_tokens.py  # run once: checks that every placeholder is a single token
├── tests/           # automatic checks (no download needed): test_units.py, test_encoder.py, test_pipeline.py
├── cache/           # (generated) embeddings
└── outputs/         # (generated) results
```

Expected dataset. Set its path in `config.py` (`masked_root`) or with `--masked-root`:

```
masked_dataset/
├── none/
│   ├── dataset_manifest.csv      # columns: split, author, genre, gutenberg_id, [status]
│   ├── train/<author>/<gutenberg_id>.txt
│   ├── validation/<author>/<gutenberg_id>.txt
│   └── test/<author>/<gutenberg_id>.txt
├── ner/       (same layout)
└── content/   (same layout)
```

The manifest is required: it is the only place where the genre of each book is stored. The three datasets must contain **exactly the same** documents, splits, authors and genres: this is checked at the start of `cache`, `search` and `test` (the run stops with an error otherwise).

## How to run

```bash
python check_tokens.py    # (once) every placeholder must be a single token of the encoder
python run.py cache       # (optional) build ALL embedding caches for the grid in config.py, then stop
python run.py search      # TR -> VL: grid search + confusion matrices on VL
python run.py test        # TR -> TS with the best setting of each condition + McNemar on TS
python run.py test --refit-on-val    # same, but the final model is trained on TR + VL
```

Run `cache` first if you want the SVM experiments to be fast. If you skip it, `search` builds the missing caches on the fly. Run `search` before `test`. Optional: `--masked-root <path>` works on every command.

## Tests

Run them from the project folder after any change (they use a tiny random BERT and synthetic data, nothing is downloaded):

```bash
python tests/test_units.py      # grid, chunking, genre centering, scaler without leakage, doc-level scores, McNemar
python tests/test_encoder.py    # FrozenBert: mean/cls pooling, layer groups, padding, placeholders, cache
python tests/test_pipeline.py   # cache -> search -> test -> refit, end to end
```

## Embedding cache

Files in `cache/` have a readable name, one per (mask_mode, chunk_size, pooling):

```
bert-base-cased_none_chunk256_mean.npz
bert-base-cased_none_chunk256_cls.npz
bert-base-cased_ner_chunk510_mean.npz
...
```

Each file contains the chunk embeddings of **all** layer groups (`x_last`, `x_middle`), the document index of every chunk (`doc`) and a `fingerprint` (hash of the texts, model, layer groups and chunk size). If you regenerate the masked datasets, change `layer_groups` or the model, the stale files are detected and recomputed automatically: no need to delete the cache by hand. Old caches with a different naming scheme (`dataset_splits_*`, `masked_*.pkl`) are never read and can be deleted.

## Outputs (`outputs/`)

| File | Content |
|---|---|
| `search_results.csv` | all grid combinations scored on VL |
| `val_results.csv` | chunk_acc, doc_acc, doc_macro_f1 on VL for each condition (best setting each, all hyperparameters listed) |
| `val_confusion_<condition>.csv` | document confusion matrix on VL |
| `test_results.csv` | same as `val_results.csv`, on TS |
| `test_confusion_<condition>.csv` | document confusion matrix on TS |
| `test_mcnemar.csv` | McNemar p-values on TS |

Condition names are built from `condition_axes`, e.g. `mask_mode-none__center-0__layer_group-last` (baseline), `mask_mode-ner__center-1__layer_group-last`, ... (1 = on).

## Notes

- Delete `outputs/` from older runs (they contain a `strip_punct` column and come from a different pipeline) before running `search` again.
- The `val_*` files are diagnostics: the settings were selected on VL, so their scores are optimistic. McNemar is computed only on TS (`test_mcnemar.csv`).
- Every genre must belong to exactly one split, so centering by genre never mixes documents from different splits and uses no author labels. `search` prints a warning if this is violated.
- The StandardScaler is fitted on the training chunks only; L2 normalization is stateless; the test set is never used for any choice.
