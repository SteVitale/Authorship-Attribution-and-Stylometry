# Cross-Genre Authorship Attribution and Stylometry

<h3 align="center">HTL Group 12</h3>



<table align="center">
  <tr>
    <td align="center" width="50%">
      <strong>Matthew Bernardi</strong><br>
      <a href="mailto:m.bernardi18@studenti.unipi.it">
        m.bernardi18@studenti.unipi.it
      </a>
    </td>
    <td align="center" width="50%">
      <strong>Matteo Chiaramonte</strong><br>
      <a href="mailto:m.chiaramonte@studenti.unipi.it">
        m.chiaramonte@studenti.unipi.it
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Alessio Iacullo</strong><br>
      <a href="mailto:a.iacullo@studenti.unipi.it">
        a.iacullo@studenti.unipi.it
      </a>
    </td>
    <td align="center" width="50%">
      <strong>Stefano Vitale</strong><br>
      <a href="mailto:s.vitale11@studenti.unipi.it">
        s.vitale11@studenti.unipi.it
      </a>
    </td>
  </tr>
</table>

<br>

---

A comparative study on **zero-shot cross-genre authorship attribution** across 10 Victorian-era English authors (1830–1930) from Project Gutenberg. The repository benchmarks two distinct representation paradigms under a unified chunking, normalization, and linear SVM evaluation protocol:

1. **Classical Stylometric Representations (`encoder_stylometry_feature/`):** Hand-crafted lexical, syntactic, and subword statistics—including character $n$-grams ($n \in \{2, 3, 4, 5\}$), word bigrams, function words, punctuation distributions, and surface lexical metrics, capped at $D = 768$ dimensions for direct capacity parity with Transformer embeddings.
2. **Neural Transformer Representations (`encoder_bert_embedding/`):** Contextualized chunk embeddings extracted from `bert-base-cased` via hierarchical layer-and-token pooling, evaluated both in a **Frozen BERT** regime and with parameter-efficient **LoRA fine-tuning (BertAA)**.

Both families are tested across three progressive content-masking regimes (`none`, `ner`, `content`) and evaluated with and without **unsupervised per-genre geometric normalization** (centering and standard scaling) to mitigate cross-genre domain shift between training (*fiction*, *drama*, *letters*), validation (*poetry*), and test (*non-fiction*) splits.

---

## Repository Structure

```text
Authorship-Attribution-and-Stylometry/
├── dataset/
│   ├── original_dataset/           # Raw cleaned texts partitioned into train / validation / test by author
│   │   ├── train/                  # Fiction, drama, and letters across 10 authors
│   │   ├── validation/             # Poetry (held-out validation genre)
│   │   ├── test/                   # Non-fiction (held-out zero-shot test genre)
│   │   ├── dataset_manifest.csv    # Author, title, genre, and split metadata
│   │   └── chunk_length_report.csv # Token and chunk statistics per document
│   ├── masked_dataset/             # Pre-masked versions generated via spaCy (none, ner, content)
│   │   ├── none/                   # Original unmasked text with unified split structure
│   │   ├── ner/                    # Named entities replaced with semantic tags ([PERSON], [LOC], ...)
│   │   └── content/                # Content words replaced with POS tags ([NOUN], [VERB], [ADJ], ...)
│   └── scripts/                    # Dataset construction and spaCy masking pipeline
│       ├── common.py               # Shared text cleaning and split utilities
│       ├── create_original_dataset.py
│       └── make_masked_dataset.py
│
├── docs/                           # Documentation notes and reference papers
│
├── encoder_bert_embedding/         # Neural representations (Frozen BERT & LoRA-adapted BertAA)
│   ├── frozen_cache/               # Cached layer-wise [CLS] and mean-pooled embeddings (.npz)
│   ├── frozen_outputs/              # Outputs from frozen-bert pipeline
│   ├── lora_outputs/                # Outputs from BertAA pipeline
│   └── src/
│       ├── common/                 # Tokenization, 510-token chunking, data loaders, and reporting
│       ├── bert_frozen/            # Frozen bert-base-cased extraction and LinearSVC evaluation
│       ├── bert_lora/              # LoRA fine-tuning (BertAA) and embedding extraction
│       └── run.py                  # Main entry point for neural experiments
│
├── encoder_stylometry_feature/     # Classical stylometric feature extractors and SVM baselines
│   ├── src/
│   │   ├── stylo_common.py         # Shared chunking, per-genre normalization, and LinearSVC grid search
│   │   ├── char_ngram.py           # Character n-grams (2-, 3-, 4-, and 5-grams; placeholders = 1 symbol)
│   │   ├── word_ngram.py           # Word bigrams
│   │   ├── function_words.py       # Domain-independent function word frequencies
│   │   ├── punctuation.py          # Punctuation and orthographic habit features
│   │   ├── lexical_stats.py        # Vocabulary richness and word/sentence length distributions
│   │   └── basic_stats.py          # Surface structural statistics
│   └── outputs/                    # Grid-search logs (*_results.csv), test metrics (*_test.csv), and predictions
│
├── .gitignore                      # Accurately ignoring every heavy file from the dataset or from results
├── requirements.txt                # Python dependencies
└── LICENSE
```
---
## Documentation

Detailed documentation for each pipeline is available in [`docs/`](docs/):

- [`docs/README_neural.md`](docs/README_neural.md): neural encoders (Frozen BERT and BertAA/LoRA): data and chunking layer, embedding cache, model selection, evaluation, CLI and outputs.
- [`docs/README_stylometry.md`](docs/README_stylometry.md): classical stylometric models: shared pipeline, feature families, CLI and outputs.

---

## Environment Setup

Create and activate an isolated Python virtual environment (`venv`) in the repository root:

```bash
# 1. Create the virtual environment
python3 -m venv .venv

# 2. Activate it (Linux / macOS / WSL2)
source .venv/bin/activate
# On Windows (PowerShell): .venv\Scripts\Activate.ps1

# 3. Upgrade pip and install project dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Download the English spaCy model 
python -m spacy download en_core_web_sm
```

---

## Quick Start

### 1. Dataset Preparation & Masking
If starting from raw Gutenberg files, generate the split dataset and the three masking conditions (`none`, `ner`, `content`):

```bash
python dataset/scripts/create_original_dataset.py   # download all needed books ~ 1 hour
python dataset/scripts/make_masked_dataset.py       # SpaCY masking ~ 5 hours
```

### 2. Classical Stylometric Baselines
Each stylometric extractor runs across all masking modes (`none`, `ner`, `content`), evaluates both raw counts and TF-IDF weighting with and without per-genre normalization, and saves results under `encoder_stylometry_feature/outputs/`:

```bash
# Character n-grams (capped at 768 features for parity with BERT)
python encoder_stylometry_feature/src/char_ngram.py --max-features 768 --max-dense-gb 2.0 --n-jobs 4

# Word bigrams
python encoder_stylometry_feature/src/word_ngram.py --max-features 768 --max-dense-gb 2.0 --n-jobs 4

# Function words, punctuation, and lexical/structural statistics
python encoder_stylometry_feature/src/function_words.py --n-jobs 4
python encoder_stylometry_feature/src/punctuation.py --n-jobs 4
python encoder_stylometry_feature/src/lexical_stats.py --n-jobs 4
python encoder_stylometry_feature/src/basic_stats.py --n-jobs 4
```

### 3. Neural Representations (Frozen BERT & BertAA LoRA)
Run the neural pipeline from `encoder_bert_embedding/src/` to extract/load cached embeddings or run LoRA fine-tuning:

```bash
# Frozen Part
python encoder_bert_embedding/src/run.py --model frozen --cache-only 
python encoder_bert_embedding/src/run.py --model frozen --selection
python encoder_bert_embedding/src/run.py --model frozen --assessment

# Un-Frozen Part
python encoder_bert_embedding/src/run.py --model lora --svm-ratio 0.3 --seed 41 42 43 --selection 
python encoder_bert_embedding/src/run.py --model lora --svm-ratio 0.3 --seed 41 42 43 --assessment 
```
### 4. Main Results 

| Model | Family | Best Val Config | Val F1 | Test Acc | Test F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Frozen100** | Neural | `ner, middle, center` | **0.758** | **97.2%** | 0.951 |
| **char_3gram** | Stylo | `none, tfidf, norm` | 0.722 | 87.5% | 0.830 |
| **char_4gram** | Stylo | `none, tfidf, no-norm` | 0.710 | **97.2%** | **0.968** |
| **char_5gram** | Stylo | `ner, tfidf, no-norm` | 0.621 | 90.3% | 0.849 |
| **BertAA (LoRA)** | Neural | `ner, last, center+scale` | 0.608 | 69.4% | 0.501 |
| **function_words** | Stylo | `ner, tfidf, norm` | 0.593 | 86.1% | 0.833 |
| **Frozen30** | Neural | `ner, last, no-norm` | 0.564 | 79.2% | 0.707 |
| *Coarse baselines (3)\** | *Stylo* | *best val per family* | *0.146–0.318* | *11.1%–51.4%* | *0.058–0.421* |

*\*Coarse baselines: `punctuation` (51.4%), `basic_stats` (27.8%), and `lexical_stats` (11.1% test acc). Ranked by Validation Macro-F1.*
