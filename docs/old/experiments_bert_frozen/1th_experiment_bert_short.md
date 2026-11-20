# Authorship Attribution — First Experiment

## Goal
Test whether frozen BERT representations can identify which of 12 authors wrote a text, including when the text belongs to a genre not seen during training.

## Setup
- **Dataset:** 335 Project Gutenberg documents, 12 authors, 3 genres (`drama`, `fiction`, `nonfiction`).
- **Preprocessing:** removed Gutenberg boilerplate and author-name mentions; split at document level to prevent chunks from the same book leaking across sets.
- **Pipeline:** split documents → create non-overlapping chunks → extract frozen `bert-base-cased` embeddings → train an MLP → average chunk probabilities to predict each document's author.
- **Main configuration:** mean-pooled embeddings from BERT layers 6–9, genre centering, and chunk sizes of 128, 256, and 510 tokens.
- **Validation:** compared LOGO (leave-one-genre-out) with 5-fold stratified CV. One genre was held out as the test set; the test set was not evaluated in these runs (maybe).

## Main Features
- Frozen BERT encoder; only the MLP classifier was trained.
- Cached embeddings to avoid recomputing BERT representations.
- Coarse-to-fine hyperparameter search and early stopping.
- Document-level probability aggregation.
- Author-balanced and genre-balanced sample weighting.

## Results
| Validation setup | Document Macro-F1 |
|---|---:|
| LOGO — drama held out | 0.711 ± 0.181 |
| LOGO — fiction held out | 0.509 ± 0.089 |
| LOGO — nonfiction held out | 0.535 ± 0.127 |
| Stratified — drama held out | 0.971 ± 0.015 |
| Stratified — fiction held out | 0.979 ± 0.025 |
| Stratified — nonfiction held out | 0.964 ± 0.034 |

- Performance was much higher with stratified validation (0.96–0.98) than with cross-genre LOGO validation (0.51–0.71), indicating a substantial genre/domain shift.
- A 510-token chunk size consistently outperformed 128 and 256 tokens.
- Averaging predictions across a document improved attribution by roughly 0.15–0.23 Macro-F1 compared with individual chunks.
- Drama was particularly difficult to transfer to or from, likely because of its distinctive formatting and dialogue structure.

## Limitations Identified
The initial dataset contained duplicate or multi-volume works, translated authors, and a small, imbalanced nonfiction subset. These issues may have inflated some validation scores or made them unstable. The reported figures are **validation results, not final test results**.
