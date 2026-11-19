# Authorship Attribution: frozen BERT + linear SVM

## What the code does

Given a set of books written by a fixed set of authors, it predicts **who wrote each book**.

```
documents (TR / VL / TS)
   -> cleaning (Gutenberg header/footer, author's own name)
   -> optional spaCy masking (mask_mode: none | ner | content)
   -> optional punctuation stripping (strip_punct)
   -> split into chunks of N tokens
   -> frozen BERT (bert-base-cased, layer group "middle" or "last", pooling mean or cls)
   -> optional per-genre centering (center) and z-score (scale_by_genre)
   -> standardization -> optional L2 normalization (l2_normalize)
   -> linear soft-margin SVM (one-vs-rest: one binary SVM per author)
   -> chunk prediction -> document prediction (mean of the chunk scores)
```

BERT is never trained. Only the SVM is.

## Objectives

1. Measure how well frozen BERT embeddings + SVM attribute books to authors **when the genre changes** (the test genre is never seen in training).
2. Separate **style from content**: does masking proper nouns/numbers (`mask`) or removing the genre mean (`center`) change the result, and is the change statistically significant?

## Hyperparameters (selected on VL)

| Name | Values | Level | Meaning |
|---|---|---|---|
| `mask_mode` | none / ner / content | text (spaCy) | `ner`: entities, proper nouns, numbers -> `[MASK]`. `content`: `ner` + non-stop-word nouns, verbs, adjectives, adverbs -> `[NOUN]`, `[VERB]`, `[ADJ]`, `[ADV]` |
| `strip_punct` | off / on | text | remove punctuation (applied after masking; `[MASK]`/`[NOUN]`... are kept) |
| `chunk_size` | 128, 256, 510 | text | tokens per chunk |
| `pooling` | mean / cls | BERT | mean of the text tokens / embedding of the `[CLS]` token (both come from the same BERT run; `cls` caches end with `_cls.npz`) |
| `layer_group` | last / middle | BERT | mean of layers 10-12 / 6-9 (`layer_groups` in config; all groups come from one BERT run) |
| `center` | off / on | NumPy | subtract the mean embedding of each genre |
| `scale_by_genre` | off / on | NumPy | also divide by the per-genre std (z-score). Needs `center=on`: the invalid combination is skipped |
| `l2_normalize` | off / on | classifier | unit-norm vectors after standardization (angle / cosine only) |
| `C` | 0.01, 0.1, 1, 10 | classifier | SVM soft-margin parameter |

**Conditions.** `condition_axes` (default `mask_mode`, `center`) defines the ablation conditions: for each combination the best setting of all the other hyperparameters is selected on VL, then confusion matrices and McNemar (vs the `baseline` in config) are computed. Add `strip_punct` or `layer_group` to the axes to get their ablations too.

**Cost.** BERT runs = `mask_mode` x `strip_punct` x `chunk_size` (one run writes both poolings). Everything else is NumPy/SVM only. Trim the grid in `config.py` if needed.

Edit them in `config.py` (`grid`).

## Metrics

| Metric | Level | Notes |
|---|---|---|
| `chunk_acc` | chunk | accuracy of single chunks |
| `doc_acc` | document | accuracy after averaging the chunk scores of each book |
| `doc_macro_f1` | document | macro-F1 over the authors present in the evaluated set (**selection metric**) |
| Confusion matrix | document | rows = true author, columns = predicted author |
| McNemar test | document | exact test; baseline (no mask, no center) vs each other condition; p-value |

## Requirements

Python >= 3.10.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

A GPU speeds up the BERT encoding but is not required.

## Folder structure

```
svm_pipeline/
├── README.md
├── requirements.txt
├── config.py        # all settings (paths, encoder, hyperparameter grid)
├── data.py          # read dataset, cleaning, spaCy masking, punctuation stripping
├── embed.py         # chunking, frozen BERT (layer groups), cache
├── features.py      # per-genre centering / z-score, feature matrix builder
├── metrics.py       # chunk/doc metrics, confusion matrix, McNemar
├── run.py           # entry point: `search` and `test`
├── cache/           # (generated) embeddings and masked texts
└── outputs/         # (generated) results
```

Expected dataset (produced by `python 10_optimize_genre_split.py --min-test 3 --min-val 3 --min-train 5 --download`). Set its path in `config.py` (`split_dir`) or with `--split-dir`:

```
dataset_splits/
├── dataset_manifest.csv          # split, author, genre, gutenberg_id, status, ...
├── train/<author>/<id>.txt
├── validation/<author>/<id>.txt
└── test/<author>/<id>.txt
```

The manifest is required: it is the only place where the genre of each book is stored.

## How to run

```bash
python run.py cache       # (optional) build ALL caches for the grid in config.py, then stop
python run.py search      # TR -> VL: grid search + confusion matrices and McNemar on VL
python run.py test        # TR -> TS with the best setting of each (mask, center) condition
python run.py test --refit-on-val    # same, but the final model is trained on TR + VL
```

Run `cache` first if you want the SVM experiments to be fast: it computes the masked texts (one spaCy pass for all modes) and the BERT embeddings for every `mask_mode` x `strip_punct` x `chunk_size` in the grid. If you skip it, `search` builds the missing caches on the fly. Run `search` before `test`. Optional: `--split-dir <path>` works on every command.

## Outputs (`outputs/`)

| File | Content |
|---|---|
| `search_results.csv` | all grid combinations scored on VL |
| `val_results.csv` | chunk_acc, doc_acc, doc_macro_f1 on VL for each condition (best setting each, all hyperparameters listed) |
| `val_confusion_<condition>.csv` | document confusion matrix on VL |
| `test_results.csv` | same as `val_results.csv`, on TS |
| `test_confusion_<condition>.csv` | document confusion matrix on TS |
| `test_mcnemar.csv` | McNemar p-values on TS |

Condition names are built from `condition_axes`, e.g. `mask_mode-none__center-0` (baseline), `mask_mode-ner__center-1`, ... (1 = on).

## Notes

- Embeddings and masked texts are cached in `cache/`. Delete it if the texts change but the file names stay the same, or if you change `layer_groups` (the cache name already includes them).
- The first `mask=on` run is slow (spaCy on every book); later runs reuse the cache.
- The `val_*` files are diagnostics: the settings were selected on VL, so their scores and p-values are optimistic. McNemar is computed only on TS (`test_mcnemar.csv`).
- Every genre belongs to exactly one split, so centering by genre never mixes documents from different splits and uses no author labels.