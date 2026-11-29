# Stylometry feature extraction

Extract hand-crafted authorship-attribution features from a text file:

```bash
python stylometry/extract_features.py input.txt
```

Write the dictionary as JSON:

```bash
python stylometry/extract_features.py input.txt --output features.json
```

The default feature set includes:

- character 3-, 4- and 5-grams;
- function-word counts;
- word 1- and 2-grams;
- word and sentence statistics;
- vocabulary/type-token and hapax-legomena metrics;
- punctuation counts.

The character n-gram text is lowercased and has whitespace runs collapsed to one
space. All n-gram keys map to their raw counts in the input text.

By default, n-grams are limited to those appearing at least twice and to the
100 most frequent items for each n-gram length and for function-word /
mask-placeholder and punctuation dictionaries. This keeps the JSON compact without discarding
the strongest stylometric signal:

```bash
python stylometry/extract_features.py input.txt --min-count 5 --max-features 100
```

Use `--no-feature-limit` to keep every n-gram that passes `--min-count`, or set
`--min-count 1` to allow all n-grams while keeping the maximum-feature cap.

## Batch of one to three preprocessing modes

Pass the text files and their modes in the same order:

```bash
python stylometry/extract_features.py \
  stylometry/422.txt \
  stylometry/422_ner.txt \
  stylometry/422_content.txt \
  --modes none ner content \
  --output stylometry/422_combined_features.json
```

The output is one JSON containing a `documents` list. Each document uses only
the feature policy for its mode:

- `none`: surface, lexical, function words and character n-gram 3–5;
- `ner`: only `[MASK]` placeholder counts;
- `content`: only POS-placeholder counts and word 2-grams.

No feature type is extracted from more than one mode. Word unigram 1-grams are
not extracted because they overlap strongly with function-word counts.

Top-level feature names in the JSON are prefixed by their mode, for example
`none.surface`, `none.character_ngrams`, `ner.lexical`, and
`content.word_ngrams`.

Customize n-gram lengths:

```bash
python stylometry/extract_features.py input.txt --char-ngram 2 3 4 --word-ngram 1
```

The script does not run spaCy or any other preprocessing. It reads the already
processed files from the configured dataset root's `none`, `ner`, or `content`
directories.
Pre-existing placeholders such as `[MASK]`, `[NOUN]` and `[VERB]` are retained
as tokens and counted separately.

## Extract features for the whole dataset without masking

The dataset script uses only the configured dataset root's `none` training
documents as one aggregate, and does not run NER or POS tagging. This keeps
validation and test out of feature-vocabulary selection:

```bash
python stylometry/extract_dataset_features.py \
  --output stylometry/dataset_full_train_none_features.json
```

For the full-dataset feature pool the defaults are `--min-count 2` and
`--max-features 4000` per feature dictionary (each character n-gram order has
its own cap). The JSON reports retained feature counts per type and in total.
The pool includes surface and lexical statistics, function-word counts,
word 2-grams and character 3-, 4- and 5-grams. Word unigram counts are omitted
to avoid overlap with function-word counts. Use `--max-features` or
`--min-count` to adjust the pool. The previously generated
`dataset_combined_features.json` and the earlier all-splits
`dataset_none_features.json` are kept unchanged. The SVM configuration uses
`dataset_full_train_none_features.json`.

## Prepare the balanced stylometry dataset

Build the unmasked dataset from the downloaded Gutenberg books before creating
the feature pool:

```bash
python stylometry/15_build_balanced_author_genre_dataset.py
```

The builder uses the same fast `bert-base-cased` tokenizer and 510-token chunk
rule as the stylometric trainer. By default, it writes all cleaned training
text, without equalizing or truncating author training data, and creates the
largest common per-author chunk quotas supported by the data for validation
and test. Output is written under `dataset/stylometry_dataset_full_train/none/`
and can be read directly by the feature extractor and trainer. The genre
assignments and author set are fixed in the builder; the test split remains
unused during feature-pool construction and model selection.

## Stylometric LinearSVC experiments

`svm_config.py` lists feature configurations and how many top-ranked pool
features each one uses. For example, `char_3gram_4000` uses the top 4,000
character 3-grams, while `char_4gram_4000` uses the top 4,000 character
4-grams. The trainer uses the `none` texts and BERT's 510-token non-overlapping
chunk rule, tokenizer (`bert-base-cased`), splits, and shared
document-level score aggregation:

```bash
python stylometry/train_stylometric_svm.py --dry-run
```

Remove `--dry-run` to run the validation search and refit each selected
configuration on train+validation. The test split is not read, chunked or
evaluated by this script. Results and serialized models are written to
`stylometry/svm_outputs/`. The search selects `C` by validation document
macro-F1, then document accuracy and chunk accuracy. Sparse count vectors use
`StandardScaler(with_mean=False)` followed by `LinearSVC`. Unlike the BERT SVM,
whose inputs are dense encoder embeddings, this SVM receives sparse vectors of
selected character/word n-gram and stylometric feature counts; it does not
load or run the BERT encoder. Per-C fit times are saved in
`validation_search.csv`; per-configuration validation, candidate-fit,
final-fit and total times are saved in `training_times.csv` and the
corresponding results CSV.
