# Frozen BERT + MLP (Authorship Attribution)

## Idea
- BERT is **frozen**: it only turns each text chunk into a vector.
- A small **MLP + softmax** is trained on top to predict the author.
- BERT runs **once per chunk size**, embeddings are cached. Training the MLP is fast.

## Pipeline
1. Split **documents** (not chunks) into train / test (see "Split modes")
2. Split the train documents into **folds** (see "Split modes")
3. Chunk documents, embed chunks with frozen BERT (cached)
4. **Random search**: for each trial, k-fold cross-validation
   - train MLP on k-1 folds, score on the held-out fold, repeat k times
   - trial score = mean over folds
5. Best trial -> retrain on all train documents (ensemble of MLPs, different seeds)
6. **Final test** on the test documents (used only once)

## Split modes (`split_mode` in config)
- `random`
  - test: random documents, stratified by author
  - folds: k-fold, stratified by author
- `cross_genre` (leave-one-genre-out)
  - test: ALL documents of one genre; train: all other genres
  - folds: each fold validates on one train genre, trains on the others
  - `test_genre = None`: one full experiment for every genre
  - `test_genre = "poem"`: only that genre
  - needs at least 3 genres; authors must have documents in several genres
  - a warning is printed if an author has no training documents

## Metric
- Computed on the **held-out fold** (never on training data)
- Main metric: **document-level macro-F1**
  - chunk probabilities of a document are averaged -> one prediction per document
  - macro-F1: every author counts the same
  - document level: comparable across chunk sizes
- Also saved: document accuracy, chunk accuracy, chunk macro-F1
- Epochs are a hyperparameter (no early stopping on the validation fold)

## Input format
- File: `data/processed/documents.csv`
- **One row per document**: `text` (full text), `author`, `doc_id`
- `genre` is needed only for `cross_genre` mode
- `random` mode: each author needs at least `n_folds` train documents (default 5)
- Column names can be changed in `common/config.py`

## Folder structure
```
bert_frozen/
├── train.py              # run everything
├── requirements.txt
├── README.md
├── common/               # shared basics
│   ├── config.py
│   └── utils.py
├── dataset/              # data handling
│   ├── labels.py
│   ├── loading.py
│   ├── chunking.py
│   └── splits.py
├── models/               # neural parts
│   ├── encoder.py
│   └── classifier.py
└── training/             # pipeline steps
    ├── extract.py
    ├── fit.py
    ├── cross_val.py
    ├── search.py
    ├── ensemble.py
    ├── trainer.py
    └── metrics.py
```

## Files
- `train.py`: entry point, runs all steps
- `common/config.py`: all settings and the search space
- `common/utils.py`: random seed, GPU/CPU choice
- `dataset/labels.py`: author name <-> id
- `dataset/loading.py`: read documents, select chunks of given documents, DataLoader
- `dataset/chunking.py`: cut a document into token chunks
- `dataset/splits.py`: random split + k-fold, or leave-one-genre-out, on documents
- `models/encoder.py`: frozen BERT + pooling
- `models/classifier.py`: MLP head (1 or more hidden layers)
- `training/extract.py`: chunk + embed all documents, save/load cache
- `training/fit.py`: build and train one MLP from hyperparameters
- `training/cross_val.py`: k-fold cross-validation of one trial
- `training/search.py`: random search (or full grid) over the search space
- `training/ensemble.py`: train several MLPs, average their probabilities
- `training/trainer.py`: training loop and probabilities
- `training/metrics.py`: chunk and document metrics, per-author report

## Hyperparameters searched (`search_space` in config)
- `chunk_size` (tokens, max 510)
- `hidden_dim`, `n_hidden_layers`, `dropout`
- `lr`, `weight_decay`, `epochs`
- Search type: all combinations are listed and shuffled, the first `n_trials` are run
- `n_trials = None` runs ALL combinations = full grid search
- Code: `make_trials` in `training/search.py`

## Run
```
pip install -r requirements.txt
python train.py
```

## Output (`outputs/`)
- `labels.json`: author -> id
- One folder per experiment: `random/` or `cross_genre_<genre>/`
  - `search_results.csv`: every trial, sorted by cross-validation score
  - `test_metrics.json`: best params, test metrics, per-author scores
  - `splits.json`: which documents are train / test
  - `ensemble.pt`: weights of the final MLPs

## Notes
- Changed the dataset? Delete `cache/` (embeddings depend on the documents).
- Changed model, pooling, chunk size or overlap? New cache files are made automatically.
- Use `bert-base-cased`: capital letters are part of the style.
- Authors imbalanced? Set `use_class_weights = True` in `common/config.py`.
