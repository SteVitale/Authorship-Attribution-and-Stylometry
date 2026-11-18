# Authorship Attribution: frozen BERT + linear SVM

## What the code does

Given a set of books written by a fixed set of authors, it predicts **who wrote each book**.

```
documents (TR / VL / TS)
   -> cleaning (Gutenberg header/footer, author's own name)
   -> optional spaCy masking (proper nouns, entities, numbers -> [MASK])
   -> split into chunks of N tokens
   -> frozen BERT (bert-base-cased, last layer, mean pooling)
   -> optional centering by genre
   -> standardization + linear soft-margin SVM (one-vs-rest: one binary SVM per author)
   -> chunk prediction -> document prediction (mean of the chunk scores)
```

BERT is never trained. Only the SVM is.

## Objectives

1. Measure how well frozen BERT embeddings + SVM attribute books to authors **when the genre changes** (the test genre is never seen in training).
2. Separate **style from content**: does masking proper nouns/numbers (`mask`) or removing the genre mean (`center`) change the result, and is the change statistically significant?

## Hyperparameters (selected on VL)

| Name | Values | Meaning |
|---|---|---|
| `C` | 0.01, 0.1, 1, 10 | SVM soft-margin parameter |
| `chunk_size` | 128, 256, 510 | tokens per chunk |
| `mask` | off / on | spaCy content masking |
| `center` | off / on | subtract the mean embedding of each genre |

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
├── data.py          # read dataset, cleaning, spaCy masking
├── embed.py         # chunking, frozen BERT, cache, centering by genre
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

Run `cache` first if you want the SVM experiments to be fast: it computes the masked texts and the BERT embeddings for every `mask` x `chunk_size` in the grid (`center` and `C` need no cache). If you skip it, `search` builds the missing caches on the fly. Run `search` before `test`. Optional: `--split-dir <path>` works on every command.

## Outputs (`outputs/`)

| File | Content |
|---|---|
| `search_results.csv` | all grid combinations scored on VL |
| `val_results.csv` | chunk_acc, doc_acc, doc_macro_f1 on VL for the 4 conditions (best setting each) |
| `val_confusion_<condition>.csv` | document confusion matrix on VL |
| `val_mcnemar.csv` | McNemar p-values on VL: baseline vs the other conditions |
| `test_results.csv` | same as `val_results.csv`, on TS |
| `test_confusion_<condition>.csv` | document confusion matrix on TS |
| `test_mcnemar.csv` | McNemar p-values on TS |

Condition names: `mask0_center0` (baseline), `mask1_center0`, `mask0_center1`, `mask1_center1` (1 = on).

## Notes

- Embeddings and masked texts are cached in `cache/`. Delete it if the texts change but the file names stay the same.
- The first `mask=on` run is slow (spaCy on every book); later runs reuse the cache.
- The `val_*` files are diagnostics: the settings were selected on VL, so their scores and p-values are optimistic. Report significance on TS (`test_*`).
- Every genre belongs to exactly one split, so centering by genre never mixes documents from different splits and uses no author labels.