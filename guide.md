# Authorship Attribution: Stylometric Baselines

A modular NLP pipeline for **Authorship Attribution** across literary genres (`fiction`, `nonfiction`, `drama`), evaluating how classic stylometric features generalize both within the same genre and across unseen genres.

## Repository Structure

```text
├── data/                  # Raw author folders (<id>_<Author Name>/<genre>_<doc_id>.txt)
├── dataset.py             # Text preprocessing and 510-char chunk extraction
├── model.py               # Stylometric SVM classifiers & hyperparameter grids
├── train.py               # Model selection, training, and evaluation (in-genre & cross-genre)
└── results/               # Generated evaluation reports and tuning logs

```

## Setup

Requires **Python 3.10+**:

```bash
python -m venv .venv
source .venv/bin/activate
pip install spacy scikit-learn pandas joblib

```

## Pipeline & Methodology

1. **Dataset Construction (`dataset.py`)**
* Filters the 4 selected authors (`01_London, Jack`, `04_Bangs, John Kendrick`, `05_Bennett, Arnold`, `06_Jerome, Jerome K. (Jerome Klapka)`).


* Parses `<genre>_<doc_id>.txt` files, normalizes whitespace while preserving punctuation and casing, and splits documents into fixed **510-character chunks** (dropping incomplete trailing chunks).




2. **Stylometric Models (`model.py`)**
* **Function Words + Linear SVM**: Extracts L1-normalized relative frequencies of spaCy's English function/stop words.
* **Character 3-Grams + Linear SVM**: Extracts sublinear TF-IDF representations over case-sensitive character 3-grams (`analyzer="char"`).


3. **Tuning & Evaluation (`train.py`)**
* Performs automated grid search selecting hyperparameters (`C`, `class_weight`, `min_df`) by **Macro Accuracy** (`balanced_accuracy_score`) on the validation set.
* **In-Genre**: Splits each genre at the book level (`doc_id`) into train/val/test to prevent chunk-level data leakage, refitting on `train + val` before testing.
* **Cross-Genre**: Trains on `fiction`, tunes on `nonfiction`, and tests cross-genre generalization on `drama`.



## Usage

```bash
# 1. Generate the processed chunk dataset
python dataset.py

# 2. Run tuning and evaluation for all models and experimental paths
python train.py --model all --mode all

# Optional: run a specific model or evaluation setting
python train.py --model function_words --mode cross_genre
python train.py --model char_3gram --mode in_genre
```