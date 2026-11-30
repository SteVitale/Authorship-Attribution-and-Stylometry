# Stylometric models

One file per model in `src/`, all built on `src/stylo_common.py` (chunks of 510 tokens, features fitted on train only,
grid over mask_mode x count_type x normalize x C, StandardScaler + LinearSVC, same metrics as the BERT models).

| File | Features | count_type tuned? |
|---|---|---|
| `basic_stats.py` | chars, words, sentences, avg word len, avg/std sentence len, punctuation per word | no (raw values) |
| `punctuation.py` | frequency of each punctuation mark | yes |
| `lexical_stats.py` | vocabulary size, TTR, hapax count and ratio, std word length | no (raw values) |
| `function_words.py` | spaCy English stop words | yes |
| `word_ngram.py` | word bigrams | yes |
| `char_ngram.py` | character 2-5-grams | yes |

Run from the repo root: `python stylometry/src/<model>.py [--mask-modes ...] [--seeds 42 43 44 45 46] [--n-jobs 4]`.
Output (default `stylometry/outputs/<model>/`): `<model>_results.csv` (every grid point), `<model>_test.csv` (selected
condition per mask_mode x normalize), `test_predictions_*.csv`, and `<model>_test_mean_std.csv` with several seeds.
Needs `spacy` (only for `function_words.py`). `normalize=True` makes the matrix dense: points above `--max-dense-gb`
are skipped (marked in the csv); use `--max-features` for the n-gram models.
