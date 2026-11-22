HLT Group 12

Traditional Stylometry: Experimental Report

1.  Executive Summary

This report documents the traditional stylometry experiments conducted
for the HLT Group 12 authorship attribution project.

The primary objective was to investigate the effectiveness of
character-level linguistic representations for distinguishing authors
across literary genres.

The work involved four main experimental stages:

1.  Comparing individual stylometric feature families and combinations.
2.  Optimizing character n-gram representations, including n-gram size
    and feature budget.
3.  Exporting reusable sparse feature matrices for subsequent
    classification experiments.
4.  Training and evaluating a final Linear Support Vector Classifier
    (LinearSVC) using the selected character 4-gram representation.

The experiments indicate that character-level TF-IDF representations
provide the strongest results among the evaluated traditional feature
families.

The best result in the validation comparison was achieved using
lowercase character 4-grams with 12,000 features:

-   Validation accuracy: 74.91%
-   Validation Macro F1: 72.54%

The selected 4-gram configuration was subsequently evaluated on the
held-out nonfiction test set:

-   Test accuracy: 91.49%
-   Test Macro F1: 91.30%

The test result belongs specifically to the 4-gram, 12,000-feature
LinearSVC configuration described in this report. An earlier 5-gram,
5,000-feature test result is retained separately as a historical
experiment and must not be conflated with the final evaluation.

The experiments also demonstrate that combining character n-grams with
additional dense stylometric features does not necessarily improve
classification performance.

⸻

2.  Research Objective

The objective of the traditional stylometry component is to investigate
whether linguistic patterns associated with individual authors can be
represented through measurable textual features.

The main research questions are:

1.  How effectively can character n-grams distinguish authors?
2.  Which character n-gram size provides the strongest validation
    performance?
3.  How does the number of selected features affect classification?
4.  Do additional stylometric feature families improve character-based
    representations?
5.  How well do the selected representations generalize across literary
    genres?

The experiments focus on closed-set authorship attribution, where the
model predicts one of the authors represented in the training dataset.

⸻

3.  Dataset and Experimental Design

3.1 Dataset

The experiments use the Standardized Project Gutenberg Corpus (SPGC).

The selected dataset contains:

-   10 authors
-   308 books
-   English-language literary texts
-   Multiple literary genres

3.2 Genre-based split

The experimental design separates the data according to literary genre.

  Split        Genres                      Chunks per author   Total chunks
  ------------ ------------------------- ------------------- --------------
  Training     Fiction, drama, letters                   243          2,430
  Validation   Poetry                                     57            570
  Test         Nonfiction                                141          1,410

This design provides a cross-genre evaluation setting.

The model learns from fiction, drama, and letters, is evaluated during
model selection on poetry, and uses nonfiction for final evaluation.

3.3 Chunk generation

Books are processed individually.

The existing preprocessing pipeline:

1.  Reads the original book text.
2.  Removes Project Gutenberg headers and footers.
3.  Normalizes text.
4.  Segments text using sentence boundaries.
5.  Generates approximately 1,000-word chunks.

Each generated chunk retains its author, genre, split, book identifier,
and chunk identifier.

3.4 Balanced sampling

A deterministic sampling procedure selects a fixed number of chunks per
author and split.

Chunks are allocated proportionally across available books, using
largest-remainder allocation. Within each book, selected chunks are
distributed evenly.

This produces a balanced experimental dataset while retaining the
relationship between chunks and their original books.

⸻

4.  Stylometric Feature Extraction

Several traditional stylometric feature families were investigated.

4.1 Lexical features

Lexical features describe basic properties of word usage and sentence
construction.

The implemented features include:

-   Mean word length
-   Standard deviation of word length
-   Short-word ratio
-   Mean sentence length
-   Standard deviation of sentence length

4.2 Lexical richness

Lexical richness features measure vocabulary diversity.

The implemented features include:

-   Type-token ratio
-   Hapax ratio
-   Yule's K

4.3 Function words

Function words are frequent grammatical words that generally carry less
topic-specific meaning than content words.

Their frequencies are represented using relative frequencies.

The implementation includes 317 function-word features.

4.4 Punctuation

Punctuation features represent the distribution and frequency of
punctuation marks.

The implementation includes 12 punctuation features.

4.5 Character n-grams

Character n-grams represent consecutive sequences of characters.

They can capture recurring orthographic and morphological patterns,
spelling conventions, punctuation usage, and other textual regularities.

Character n-grams are extracted using TF-IDF weighting.

The main experiments compare character 3-grams, 4-grams, and 5-grams.

⸻

5.  Experimental Methodology

5.1 Classification algorithm

The principal traditional classification algorithm is Linear Support
Vector Classification (LinearSVC).

The classifier is configured with:

  Parameter               Value
  -------------------- --------
  C                         1.0
  Maximum iterations     50,000
  Random seed                42

5.2 Evaluation metrics

The experiments use:

-   Accuracy
-   Macro F1-score
-   Weighted F1-score
-   Balanced accuracy

Macro F1 is especially relevant because it evaluates performance across
authors by calculating the F1-score independently for each class and
averaging the results.

5.3 Vocabulary fitting and data separation

For the character n-gram experiments, the vocabulary and IDF weights are
fitted exclusively on training data. Validation data is transformed
using the vocabulary learned from training.

For the final 4-gram evaluation, the same training-fitted vectorizer is
used to transform the validation and nonfiction test texts. The
LinearSVC classifier is fitted on the training matrix only. Validation
data is used for evaluation, and the nonfiction test data is used for
the final held-out evaluation.

The test set is not used to fit the vectorizer or train the classifier.

⸻

6.  Experiment 1: Feature-Family Comparison

The first experimental stage investigated the predictive contribution of
individual feature families.

The following results were obtained using the earlier experimental
configuration.

  Feature family        Accuracy   Macro F1
  ------------------- ---------- ----------
  Lexical                 14.74%     11.47%
  Lexical richness        10.18%      6.57%
  Function words          45.26%     45.44%
  Punctuation             25.61%     23.85%
  Character 3-grams       65.61%     61.25%
  All features            55.61%     54.28%

Interpretation

Character 3-grams substantially outperformed the individual dense
feature families.

The combination of all feature families also performed worse than
character 3-grams alone.

This suggests that adding more features does not automatically improve
classification. Feature relevance, representation quality, and the
relationship between feature families are important.

⸻

7.  Experiment 2: Feature Combination and Weighting

The second stage investigated whether combining character n-grams with
other stylometric representations could improve performance.

7.1 Feature combinations

  Configuration                    Accuracy   Macro F1
  ------------------------------ ---------- ----------
  Character 3-grams                  65.61%     61.25%
  Character + function words         45.44%     45.53%
  Character + lexical                65.26%     61.18%
  Character + punctuation            64.91%     61.21%
  Character + lexical richness       62.11%     57.77%
  All features                       55.61%     54.28%

The addition of lexical features and punctuation resulted in performance
close to the character-only baseline.

Function-word combinations produced a substantial reduction in
performance.

7.2 Function-word weighting

Different weights were tested to investigate whether reducing the
contribution of function-word features would improve the combined
representation.

    Function-word weight   Accuracy   Macro F1
  ---------------------- ---------- ----------
                    0.10     61.40%     59.18%
                    0.25     52.98%     51.97%
                    0.50     46.67%     46.58%
                    0.75     45.44%     45.64%
                    1.00     45.44%     45.53%
                    1.50     44.91%     45.03%
                    2.00     45.09%     45.23%

Lowering the function-word contribution improved the combined
representation, but it did not outperform the character-only baseline.

Interpretation

The results indicate that character n-grams provide a strong standalone
representation in this experimental setting.

Although function words are traditionally important in stylometry, their
direct combination with character features did not improve the observed
classification results.

⸻

8.  Experiment 3: Character N-gram Optimization

The third stage focused on optimizing character n-gram size and feature
budget.

The comparison evaluated:

-   3-grams
-   4-grams
-   5-grams

Across feature budgets of:

-   3,000
-   5,000
-   8,000
-   12,000

8.1 Configuration

  Parameter                    Value
  ---------------------------- ---------------
  Analyzer                     Character
  N-gram sizes                 3, 4, 5
  Lowercase                    Enabled
  Minimum document frequency   5
  Maximum feature budgets      3,000--12,000
  Sublinear TF                 Enabled
  Data type                    float32
  Classifier                   LinearSVC

8.2 Validation results

    N-gram   Feature budget   Actual features   Accuracy   Macro F1
  -------- ---------------- ----------------- ---------- ----------
         4           12,000            12,000     74.91%     72.54%
         5           12,000            12,000     73.68%     72.17%
         3           12,000            11,875     74.74%     71.88%
         5            5,000             5,000     73.33%     71.56%
         5            8,000             8,000     73.33%     71.48%
         3            8,000             8,000     74.04%     70.97%
         4            8,000             8,000     73.33%     70.93%
         3            5,000             5,000     73.33%     69.94%
         4            5,000             5,000     71.58%     68.88%
         5            3,000             3,000     69.65%     68.34%
         3            3,000             3,000     70.88%     66.89%
         4            3,000             3,000     68.77%     66.59%

8.3 Interpretation

The highest observed validation accuracy and Macro F1 were obtained
using character 4-grams with 12,000 features.

Character 3-grams with 12,000 features achieved very similar accuracy.

The difference between the two configurations is small. These results
should therefore be interpreted as empirical validation findings rather
than evidence of statistically significant superiority.

The results also suggest that larger feature budgets generally improved
the performance of several configurations.

The 3-gram representation generated 11,875 features rather than the
requested 12,000 because fewer features satisfied the vocabulary
constraints.

8.4 Configuration recommendation

The 4-gram, 12,000-feature representation is the leading configuration
based on the validation comparison.

The subsequent final LinearSVC evaluation uses this configuration. The
3-gram and 5-gram representations are also retained for further
comparison and integration with other project experiments.

⸻

9.  Experiment 4: Text Cleaning Comparison

An additional experiment compared normalized text with a conservative
cleaning procedure.

The procedure attempted to remove standalone decorative separator lines
and standalone page-number lines.

The compared configurations used 3-, 4-, and 5-character n-grams with a
5,000-feature budget.

All six results were identical between the two conditions.

  N-gram     Accuracy   Macro F1
  -------- ---------- ----------
  3-gram       73.33%     69.94%
  4-gram       71.58%     68.88%
  5-gram       73.33%     71.56%

Methodological limitation

The existing chunk-generation pipeline normalizes whitespace and
collapses line breaks before the additional cleaning procedure is
applied.

Consequently, the cleaning expressions may not encounter the standalone
lines they were designed to remove.

The identical results therefore establish only that this additional
cleaning operation did not change the already-normalized chunks.

They do not demonstrate that editorial artifacts have no effect on
authorship attribution.

Further investigation would require applying the cleaning procedure
before normalization and chunk generation.

⸻

10. Historical Test Evaluation: 5-gram, 5,000 Features

An earlier experiment evaluated a separate lowercase character 5-gram
model with 5,000 features.

This experiment produced:

  Metric                Validation   Nonfiction test
  ------------------- ------------ -----------------
  Accuracy                  73.33%            88.58%
  Macro F1                  71.56%            88.35%
  Weighted F1               71.56%            88.35%
  Balanced accuracy         73.33%            88.58%

Interpretation

The earlier 5-gram model achieved higher performance on the nonfiction
test set than on poetry validation.

This is an interesting cross-genre result, but it should be interpreted
cautiously. Differences in genre, text characteristics, and
author-specific sample composition may affect classification difficulty.

This result belongs exclusively to the earlier 5-gram, 5,000-feature
configuration. It is retained as a historical result and must not be
attributed to the final 4-gram, 12,000-feature model.

The final 4-gram evaluation is reported separately in Section 12.

⸻

11. Final Feature Export

The final export stage creates reusable character-level feature
representations for integration with other project experiments.

Three representations were generated:

-   Character 3-grams
-   Character 4-grams
-   Character 5-grams

Each representation uses:

-   Lowercase character analysis
-   TF-IDF weighting
-   Minimum document frequency of 5
-   Sublinear term frequency
-   float32 data type
-   Maximum feature budget of 12,000

11.1 Export dimensions

  Representation        Training matrix   Validation matrix
  ------------------- ----------------- -------------------
  Character 3-grams      2,430 × 11,875        570 × 11,875
  Character 4-grams      2,430 × 12,000        570 × 12,000
  Character 5-grams      2,430 × 12,000        570 × 12,000

11.2 Exported artifacts

Each representation contains:

  Artifact            Purpose
  ------------------- ----------------------------------
  X_train.npz         Sparse training feature matrix
  X_validation.npz    Sparse validation feature matrix
  y_train.csv         Training labels
  y_validation.csv    Validation labels
  feature_names.csv   Feature names and column indices
  vectorizer.joblib   Fitted TF-IDF vectorizer
  config.json         Extraction configuration

Shared metadata files preserve author, genre, split, book ID, and chunk
ID information.

11.3 Reproducibility

The feature export reuses the existing chunk-generation and
balanced-sampling pipeline.

Each vectorizer is fitted exclusively on training texts. Validation
texts are transformed using the corresponding fitted vectorizer.

The matrices are saved in compressed sparse format to reduce storage
requirements.

The final package also includes a trained LinearSVC model and its
evaluation outputs. The exported matrices and fitted vectorizers remain
available for independent experiments and comparison with other
classification models.

⸻

12. Final Linear SVM Evaluation: 4-gram, 12,000 Features

Following the validation comparison and feature export, a final
LinearSVC baseline was trained and evaluated using the character 4-gram,
12,000-feature representation.

12.1 Model configuration

  Parameter                Value
  ------------------------ -------------------------
  Feature representation   Character 4-gram TF-IDF
  Feature vocabulary       12,000
  Classifier               LinearSVC
  C                        1.0
  Maximum iterations       50,000
  Random seed              42
  Training samples         2,430
  Validation samples       570
  Test samples             1,410
  Number of authors        10

The vectorizer was fitted on the training texts. The classifier was
trained on the resulting training matrix. The validation matrix was used
to evaluate the model on poetry. The same fitted vectorizer and trained
classifier were then used for the held-out nonfiction test evaluation.

12.2 Final evaluation results

  Metric                Validation (Poetry)   Test (Nonfiction)
  ------------------- --------------------- -------------------
  Samples                               570               1,410
  Accuracy                           74.91%              91.49%
  Macro F1                           72.54%              91.30%
  Weighted F1                        72.54%              91.30%
  Balanced accuracy                  74.91%              91.49%

The test set contains 141 chunks for each of the 10 authors. The
resulting test matrix has 1,410 rows and 12,000 features.

12.3 Interpretation

The final 4-gram model achieved 74.91% accuracy and 72.54% Macro F1 on
poetry validation. On the held-out nonfiction test set, it achieved
91.49% accuracy and 91.30% Macro F1.

The higher observed test performance indicates that this nonfiction
sample was easier for the model to classify than the poetry validation
sample under this experimental setup. It does not, by itself, establish
why the difference occurred or prove that the model relies exclusively
on authorial style.

The evaluation is balanced across authors, with 141 test chunks per
author. Nevertheless, chunks are not independent books, and the results
should be interpreted at the chunk level rather than as a direct
estimate of performance on entirely unseen books.

The 4-gram test result is specific to this configuration. It is distinct
from the historical 5-gram, 5,000-feature test result reported in
Section 10.

12.4 Saved evaluation artifacts

The directory `traditional_stylometry_final/outputs/svm_baseline/`
contains:

-   `trained_model.joblib` --- trained LinearSVC model.
-   `final_metrics.json` --- final validation and test metrics.
-   `evaluation_metrics.csv` --- compact metrics table.
-   `validation_predictions.csv` --- validation predictions.
-   `test_predictions.csv` --- test predictions.
-   `validation_classification_report.csv` --- per-class validation
    metrics.
-   `test_classification_report.csv` --- per-class test metrics.
-   `validation_confusion_matrix.csv` --- validation confusion matrix.
-   `test_confusion_matrix.csv` --- test confusion matrix.

The fitted vectorizer used by the model is available in the
corresponding `char_4gram` feature directory as `vectorizer.joblib`.

⸻

13. Limitations

Several limitations should be considered when interpreting the
experimental results.

13.1 Genre and author characteristics

The genre-based split provides a cross-genre evaluation setting, but it
does not eliminate all possible correlations between authors, genres,
topics, and historical periods.

13.2 Topic-related information

Character n-grams can capture both stylistic patterns and topic-related
textual information.

High classification performance alone does not establish that the model
relies exclusively on authorial style.

13.3 Sampling and evaluation unit

The experiments use balanced chunk sampling. Results may differ under
alternative sampling procedures or when entire books are used as
evaluation units. Multiple chunks from the same book may share textual
characteristics, so chunk-level evaluation should not be interpreted as
equivalent to book-level generalization.

13.4 Feature selection and test interpretation

The 4-gram, 12,000-feature configuration was selected based on the
poetry validation comparison and then evaluated on the nonfiction test
set. The test set was not used to fit the vectorizer or classifier.

The test result should be treated as the held-out evaluation for this
selected configuration. Further model or feature changes should not be
guided by repeated optimization against the same test results.

13.5 Cleaning experiment

The cleaning experiment has a preprocessing-order limitation and should
not be interpreted as a definitive test of editorial artifact removal.

13.6 Historical test results

The earlier 5-gram, 5,000-feature nonfiction test result belongs to a
different feature configuration. It should remain separate from the
final 4-gram, 12,000-feature evaluation.

⸻

14. Conclusions and Recommendations

The traditional stylometry experiments provide several findings.

First, character n-grams were the strongest individual feature family
among those evaluated.

Second, combining character n-grams with additional dense feature
families did not improve performance in the tested configurations.

Third, lowercase character 4-grams with 12,000 features achieved the
strongest observed validation result, although the 3-gram result was
very close.

Fourth, the final LinearSVC evaluation using the 4-gram, 12,000-feature
representation achieved 74.91% validation accuracy and 91.49% nonfiction
test accuracy. The corresponding Macro F1 scores were 72.54% and 91.30%.

Fifth, the final package provides reusable 3-, 4-, and 5-gram sparse
feature representations, as well as the trained SVM model and detailed
evaluation outputs.

Recommendations

1.  Retain the 3-, 4-, and 5-gram representations for subsequent
    comparison.
2.  Use the 4-gram, 12,000-feature LinearSVC as the completed
    traditional baseline for comparison with the project's neural
    approaches.
3.  Preserve the nonfiction test results as the held-out evaluation for
    this configuration; avoid tuning further against the same test set.
4.  Investigate genre and topic leakage through additional analyses.
5.  Revisit the cleaning experiment only if preprocessing can be applied
    before normalization.
6.  Compare the traditional feature representations with the project's
    neural approaches using consistent data splits and evaluation
    procedures.
7.  Consider book-level evaluation in future experiments to assess
    generalization beyond individual chunks.

⸻

15. Reproducibility

The experiments can be reproduced from the repository root using:

Character n-gram comparison

``` bash
python3 traditional_stylometry_final/scripts/01_compare_character_ngrams.py
```

Text cleaning comparison

``` bash
python3 traditional_stylometry_final/scripts/02_compare_text_cleaning.py
```

Final feature export

``` bash
python3 traditional_stylometry_final/scripts/03_export_final_features.py
```

Final Linear SVM training and evaluation

``` bash
python3 traditional_stylometry_final/scripts/04_train_evaluate_svm.py
```

The scripts depend on the SPGC dataset and the existing feature
extraction pipeline. The dataset itself must be available in the
expected project directory before running the pipeline.

Required Python packages include NumPy, pandas, SciPy, scikit-learn, and
joblib.

The final evaluation script reconstructs the balanced nonfiction test
chunks from the dataset and applies the already-fitted training
vectorizer before evaluating the trained classifier.

⸻

16. Final Summary

The traditional stylometry component establishes a reproducible
character-level feature extraction, classification, and evaluation
pipeline for the HLT Group 12 authorship attribution project.

The experiments found that character n-gram TF-IDF representations
provided the strongest results among the tested traditional feature
families. The 4-gram, 12,000-feature configuration achieved the best
observed validation result.

The final LinearSVC baseline achieved 74.91% accuracy and 72.54% Macro
F1 on poetry validation, and 91.49% accuracy and 91.30% Macro F1 on the
held-out nonfiction test set.

The completed package includes the 3-, 4-, and 5-gram training and
validation matrices, labels, feature names, fitted vectorizers,
configurations, metadata, the trained LinearSVC model, predictions,
classification reports, confusion matrices, and reproducibility scripts.

These artifacts provide a reusable traditional stylometry baseline for
comparison with the project's neural authorship attribution approaches.

HLT Group 12 --- Authorship Attribution and Stylometry
