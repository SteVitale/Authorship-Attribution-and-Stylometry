HLT Group 12 — Traditional Stylometry

1. Overview

This package implements the traditional stylometry component of the HLT Group 12 authorship attribution project.

The objective is to investigate how character-level linguistic patterns can distinguish authors across different literary genres.

The experiments focus on character n-gram TF-IDF representations and compare different n-gram sizes and feature budgets using a Linear Support Vector Classifier (LinearSVC).

The package also provides reproducible feature extraction outputs for integration with other classification experiments.

2. Experimental Dataset

The experiments use the Standardized Project Gutenberg Corpus (SPGC).

The selected dataset contains:

* 10 authors
* 308 books
* English-language literary texts
* Closed-set authorship attribution

Genre-based experimental design

Split	Genres	Samples
Training	Fiction, drama, letters	2,430
Validation	Poetry	570
Test	Nonfiction	1,410

Each author contributes:

* 243 training chunks
* 57 validation chunks
* 141 test chunks

Chunks contain approximately 1,000 words and are generated using sentence-aware segmentation.

Sampling is balanced across authors and proportionally distributed across books.

Important: The new character n-gram comparison and feature export experiments use training and validation data only. The nonfiction test set is not used for feature selection or fitting.
2.1 Dataset Prerequisites

The SPGC dataset must be prepared locally before running the experiment scripts. The dataset is not included in this repository.

Expected directory structure:

dataset/
final_dataset/
dataset/
dataset_manifest.csv
train/
AUTHOR/
GUTENBERG_ID.txt
validation/
AUTHOR/
GUTENBERG_ID.txt
test/
AUTHOR/
GUTENBERG_ID.txt

The dataset manifest must contain at least the following columns:

* split
* author
* genre
* gutenberg_id

Book filenames must match their Gutenberg IDs and be stored under the corresponding split and author directories.

The scripts expect this directory relative to the project root:

dataset/final_dataset/dataset/

Ensure that the prepared dataset and manifest are available at this location before running the scripts.
3. Methodology

Character n-gram representations

Character-level TF-IDF features are extracted using scikit-learn’s TfidfVectorizer.

The experimental configurations include:

Parameter	Value
Analyzer	Character
N-gram sizes	3, 4, 5
Feature budgets	3,000, 5,000, 8,000, 12,000
Lowercase	Enabled
Minimum document frequency	5
Sublinear TF	Enabled
Data type	float32

The vocabulary and inverse document frequency weights are fitted exclusively on the training data.

Validation data is transformed using the fitted training vocabulary.

Classification

The comparison experiment uses LinearSVC with:

* C = 1.0
* Maximum iterations = 50,000
* Random seed = 42

Evaluation metrics

The experiments report:

* Accuracy
* Macro F1-score
* Weighted F1-score
* Balanced accuracy

Macro F1 is particularly useful for evaluating performance across all authors.

4. Experiments

Experiment 1 — Character n-gram comparison

Script:

scripts/01_compare_character_ngrams.py

Compares character 3-, 4-, and 5-grams across four feature budgets.

Best observed validation configuration:

Parameter	Result
N-gram size	4
Feature budget	12,000
Accuracy	74.91%
Macro F1	72.54%

The 3-gram configuration with 12,000 features achieved 74.74% accuracy and 71.88% Macro F1.

The observed differences are relatively small and should not be interpreted as statistically conclusive.

Experiment 2 — Text cleaning comparison

Script:

scripts/02_compare_text_cleaning.py

Compares the existing normalized text representation with an additional conservative cleaning procedure.

The experiment produced identical results for the compared configurations.

However, the cleaning procedure operates after text normalization has already collapsed whitespace and line breaks. Therefore, this experiment does not establish that editorial artifacts have no influence on authorship attribution.

Experiment 3 — Final feature export

Script:

scripts/03_export_final_features.py

Exports three character-level feature representations:

* Character 3-grams
* Character 4-grams
* Character 5-grams

Each representation uses a maximum feature budget of 12,000.

The export contains training and validation matrices, labels, metadata, feature names, fitted vectorizers, and configuration files.

5. Results

Character n-gram comparison

The best observed validation result was obtained using lowercase character 4-grams with 12,000 features.

N-gram	Features	Accuracy	Macro F1
3-gram	12,000 requested	74.74%	71.88%
4-gram	12,000	74.91%	72.54%
5-gram	12,000	73.68%	72.17%

The 3-gram representation generated 11,875 actual features because fewer features satisfied the vocabulary constraints.

These results are validation results, not final test performance.

6. Project Structure

traditional_stylometry_final/
│
├── README.md
│
├── configs/
│   └── ngram_comparison_config.json
│
├── scripts/
│   ├── 01_compare_character_ngrams.py
│   ├── 02_compare_text_cleaning.py
│   └── 03_export_final_features.py
│
└── outputs/
    ├── character_ngram_comparison.csv
    ├── text_cleaning_comparison.csv
    │
    └── final_features/
        ├── train_metadata.csv
        ├── validation_metadata.csv
        ├── class_labels.csv
        │
        ├── char_3gram/
        ├── char_4gram/
        └── char_5gram/

Each character n-gram directory contains:

File	Description
X_train.npz	Sparse training feature matrix
X_validation.npz	Sparse validation feature matrix
y_train.csv	Training author labels
y_validation.csv	Validation author labels
feature_names.csv	Feature names in matrix column order
vectorizer.joblib	Fitted TF-IDF vectorizer
config.json	Representation configuration

7. Reproduction Instructions

Run commands from the repository root.

Run the character n-gram comparison

python3 traditional_stylometry_final/scripts/01_compare_character_ngrams.py

Run the text cleaning comparison

python3 traditional_stylometry_final/scripts/02_compare_text_cleaning.py

Export final feature representations

python3 traditional_stylometry_final/scripts/03_export_final_features.py

The scripts use the existing dataset and feature extraction pipeline in the repository.

The Python environment must have the required project dependencies installed, including NumPy, pandas, SciPy, scikit-learn, and joblib.

8. Loading the Exported Features

The exported matrices use SciPy sparse format.

Example:

from scipy.sparse import load_npz
import pandas as pd
base = "traditional_stylometry_final/outputs/final_features/char_4gram"
X_train = load_npz(f"{base}/X_train.npz")
X_validation = load_npz(f"{base}/X_validation.npz")
y_train = pd.read_csv(f"{base}/y_train.csv")["author"]
y_validation = pd.read_csv(f"{base}/y_validation.csv")["author"]
print("Training:", X_train.shape)
print("Validation:", X_validation.shape)

The feature names are stored in feature_names.csv and correspond to the matrix column order.

The fitted vectorizer is also available for transforming additional text using the same learned vocabulary.

9. Limitations and Considerations

1. The validation set contains poetry, while training uses fiction, drama, and letters. This evaluates generalization across genres but does not eliminate every possible source of author or genre-related bias.
2. The comparison uses a fixed balanced sample of chunks. Results may vary under different sampling strategies.
3. The highest observed validation score does not necessarily represent the best-performing configuration on unseen nonfiction data.
4. The cleaning comparison has a preprocessing limitation because normalization occurs before the additional cleaning procedure.
5. Character n-grams can capture both authorial style and topic-related patterns. Validation performance alone cannot establish that the model has learned purely stylistic characteristics.


10. Test Evaluation Status


The 4-gram, 12,000-feature configuration has now been evaluated on the nonfiction test set, achieving 91.49% accuracy and 91.30% macro F1. The earlier 5-gram, 5,000-feature result remains a separate historical experiment.

That historical result belongs to its own configuration and must not be attributed to the new 4-gram, 12,000-feature configuration.

The nonfiction test set should remain reserved for the final evaluation after the team agrees on the model configuration.

⸻

HLT Group 12 — Traditional Stylometry

Authorship Attribution and Stylometry

## 11. Final Linear SVM Baseline

The final traditional stylometry baseline uses character-level TF-IDF features and a Linear Support Vector Machine (LinearSVC).

### Configuration

- Feature type: Character 4-grams
- Vocabulary size: 12,000 features
- Training samples: 2,430
- Validation samples: 570
- Test samples: 1,410
- Number of authors: 10
- Classifier: LinearSVC
- C: 1.0
- Maximum iterations: 50,000
- Random seed: 42

### Final Results

| Metric | Validation (Poetry) | Test (Nonfiction) |
|---|---:|---:|
| Accuracy | 74.91% | 91.49% |
| Macro F1 | 72.54% | 91.30% |
| Weighted F1 | 72.54% | 91.30% |
| Balanced Accuracy | 74.91% | 91.49% |

The model was trained on fiction, drama, and letters, validated on poetry, and evaluated on nonfiction. The test set contains 141 chunks per author.

### Exported Artifacts

The `outputs/final_features/` directory contains the exported 3-, 4-, and 5-gram feature representations, including:

- Sparse training and validation matrices (`.npz`)
- Corresponding labels (`.csv`)
- Feature names (`.csv`)
- Fitted TF-IDF vectorizers (`.joblib`)
- Configuration files and metadata

The `outputs/svm_baseline/` directory contains:

- `trained_model.joblib`
- `final_metrics.json`
- `evaluation_metrics.csv`
- Validation and test predictions
- Classification reports
- Confusion matrices

### Reproducing the SVM Evaluation

From the repository root, run:

```bash
python3 traditional_stylometry_final/scripts/04_train_evaluate_svm.py

```
