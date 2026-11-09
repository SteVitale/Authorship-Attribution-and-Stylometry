# Authorship Attribution: Frozen BERT + MLP

Baseline for the project *Authorship Attribution and Stylometry* (HLT, topic 12).
Given a text, predict which of the 12 authors wrote it, also when the genre was never seen in training.

**Pipeline:** clean texts → split documents → cut into chunks → embed chunks with frozen BERT (cached) → train an MLP on the embeddings → average chunk probabilities per document.

## Quick start

```bash
pip install torch transformers scikit-learn pandas tqdm numpy
python inspect_cleaning.py   # optional: look at the cleaned texts
python train.py              # embeddings + hyperparameter search (test set untouched)
```

Run everything from the project root. Data layout: `<data_dir>/<author>/<genre>_<id>.txt`, e.g. `Shaw, Bernard/drama_PG1097.txt`.
The author folder must be named `Surname, Forename`; the genre is the file name prefix before `_`.

## Folder structure

```
train.py                  Entry point: runs one experiment per split (search, optional final test)
inspect_cleaning.py       Read-only check of the texts after cleaning (start/end, leftovers)
common/
  config.py               ALL settings (a single Config dataclass)
  utils.py                Seed and device (GPU if available)
preprocessing/
  cleaning.py             Removes the Gutenberg header/footer and the author's name
  loading.py              Reads documents, DocInfo (labels/genres), select_chunks, genre centering
  chunking.py             Cuts a token list into chunks
  labels.py               Author name <-> integer id
  splits.py               Document-level splits and CV folds
models/
  encoder.py              Frozen BERT: chunks -> one vector each (fp16 on GPU)
  classifier.py           MLP head, with built-in standardization of the inputs
training/
  extract.py              Chunks + embeds all documents, caches the result
  fit.py                  Builds and trains one MLP; computes sample weights
  trainer.py              Training loop on GPU, early stopping, prediction
  cross_val.py            Cross-validation of one hyperparameter set
  search.py               Coarse (random) -> fine (grid) hyperparameter search
  ensemble.py             Final model: N MLPs with different seeds, probabilities averaged
  metrics.py              Chunk/document metrics, per-author report, confusion matrix, bootstrap CI
cache/                    (generated) embeddings, one file per chunk size
outputs/                  (generated) results, one subfolder per experiment
```

**Generated files.** `outputs/labels.json`, then per experiment `outputs/<name>/`:
`splits.json` (doc ids of train/test), `search_results.csv` (all trials), `best_params.json`;
only with `run_test=True`: `test_metrics.json` (metrics, 95% CI, per-author report, confusion matrix) and `ensemble.pt`.

## How the TR / VL / TS split works

Splits are always made on **documents**, before chunking: chunks of one book never end up in two sets.

- **TS (test):** documents that the search never sees. Used once, at the end, only if `run_test=True`.
- **TR / VL (train / validation):** the remaining documents, divided by cross-validation. VL is used for early stopping and for choosing hyperparameters.

### Default: `split_mode="cross_genre"`, `cv_mode="logo"`

One genre is the test set; the other two are used for training. With `test_genre=None` all 3 experiments run one after another.
Inside the training genres, leave-one-genre-out gives 2 folds.

| Experiment | TS (locked) | Fold 1 (TR → VL) | Fold 2 (TR → VL) |
| :-- | :-- | :-- | :-- |
| `cross_genre_test_drama_logoCV` | drama | fiction → nonfiction | nonfiction → fiction |
| `cross_genre_test_fiction_logoCV` | fiction | drama → nonfiction | nonfiction → drama |
| `cross_genre_test_nonfiction_logoCV` | nonfiction | drama → fiction | fiction → drama |

So in every fold the model is trained on one genre and validated on a different one: this is the strictest setting.

### Final model (only if `run_test=True`)

After the search, an ensemble of `n_ensemble` MLPs is trained on **all** training documents (both genres) for the mean number of epochs found by early stopping, then evaluated **once** on TS.

### How to change the split (`common/config.py`)

| Setting | Meaning |
| :-- | :-- |
| `split_mode` | `"cross_genre"` (test on an unseen genre) or `"random"` (random test documents, stratified by author) |
| `test_genre` | `None` = all genres in turn; or e.g. `"drama"` for a single experiment |
| `cv_mode` | `"logo"` = leave-one-genre-out (2 folds); `"stratified"` = `n_folds` random folds on the 2 training genres mixed, stratified by author |
| `n_folds` | Number of folds for `"stratified"` (every author needs at least this many training documents) |
| `test_size` | Test fraction, only in `"random"` mode (default 0.2) |
| `run_test` | **Golden rule:** `False` while tuning. Set `True` only for the final evaluation |

`split_mode="random"` (in-genre) next to `"cross_genre"` gives the gap between known and unseen genre.

## Key settings

| Setting | Default | Meaning |
| :-- | :-- | :-- |
| `model_name` | `bert-base-cased` | Frozen encoder |
| `layers` | `(6, 7, 8, 9)` | BERT layers averaged (0 = embeddings, 12 = last). `(12,)` = last layer only |
| `pooling` | `"mean"` | `"mean"` over text tokens, or `"cls"` |
| `center_by_genre` | `True` | Subtract the mean embedding of each genre (no labels used) |
| `use_sample_weights` | `True` | Equal weight per author, and per genre inside an author |
| `selection_metric` | `"val_loss"` | Trial ranking: `"val_loss"` (stable) or `"doc_macro_f1"` (noisy) |
| `search_space`, `n_trials` | 20 random trials | Stage 1. Stage 2 is a grid on the top `top_k_fine` configs, capped by `max_fine_trials` |
| `clean_text`, `remove_author_name` | `True` | Texts cleaning (see below) |

For a "pure" baseline: `layers=(12,)` and `center_by_genre=False`.

## Important points and assumptions

**Texts: what the cleaning removes and what it keeps**

Removed (`clean_text=True`):
- Everything outside the Project Gutenberg `*** START OF ... ***` / `*** END OF ... ***` markers (license, header, footer).
- The "Produced by ..." credit paragraph right after the start marker.
- The closing line "End of the Project Gutenberg EBook of X, by Y".

Removed (`remove_author_name=True`), only in the author's own documents:
- The author's surname, with possessive (`Bennett`, `Bennett's`) and with forenames/initials
  written in the folder name (`Arnold Bennett`, `A. Bennett`). Case is ignored.
- The folder name is read as `[NN_]Surname, Forename`: the numeric prefix and parentheses are ignored.

Kept as they are (nothing else is touched):
- Title page, "by <author>" line when the forename is not in the folder name, table of contents, dedications.
- Prefaces and introductions, including those of translators (e.g. Strindberg).
- Character names, speaker tags, stage directions, chapter and act headings.
- "Other books by the same author" lists at the end of the file (titles can hint at the author).
- Names of other authors, and the author's name written in other forms (pseudonyms, initials only, e.g. "G.B.S.").

Check:
- `python inspect_cleaning.py` shows start/end of random documents and any leftover
  "Gutenberg" word or author surname, with context.
- `train.py` prints how many name occurrences were removed per author: a very high number
  means the surname is also a common word (e.g. Wells, James, Butler).

**Embeddings**
- BERT is frozen: only the MLP is trained. Documents are tokenized whole, cut into non-overlapping chunks (`chunk_size` ≤ 510); a final tail shorter than half a chunk is dropped.
- Mean pooling ignores padding, `[CLS]` and `[SEP]`. On GPU, BERT runs in fp16.
- The cache file name contains a fingerprint of the cleaned corpus: after any change to the texts the embeddings are recomputed automatically. Old files in `cache/` are unused and can be deleted.
- MLP inputs are standardized with the training statistics; the statistics are saved inside the model.

**Training and metrics**
- The final prediction for a document is the mean of its chunk probabilities. Main metric: document-level macro-F1 (only authors present in the evaluated set).
- Sample weights stop novels (many chunks) from dominating plays (few chunks).
- Early stopping watches the validation loss (patience `early_stopping_patience`, ceiling `max_epochs`); the best weights are restored.

**Caveats to report**
- CV scores are optimistic: the validation fold is used for early stopping, for choosing hyperparameters, and for scoring. Only the test score estimates generalization.
- With few documents per author the metrics are noisy: a single document changes the score by several points. Use the bootstrap confidence intervals.
- In `"logo"` the hyperparameters are chosen training on one genre, while the final model sees two. The number of epochs transfers only approximately.
- Report all 3 test genres, not just the best.
- Seeds are fixed (`seed=42`), but GPU runs may still differ slightly.