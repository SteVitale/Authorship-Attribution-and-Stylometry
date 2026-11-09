# Authorship Attribution with Frozen BERT: First Results & New Protocol

## 1. Overview of the First Experiment

* **Dataset:** 335 Project Gutenberg documents across **12 authors** and **3 macro-genres** (`drama`, `fiction`, `nonfiction`).

* **Pipeline:** Text cleaning (Gutenberg headers/footers + author's name removal) $\rightarrow$ **Document-level split** $\rightarrow$ Non-overlapping chunking (`128`, `256`, `510` tokens) $\rightarrow$ Frozen `bert-base-cased` (mean pooling over layers `6–9`, genre-centered) $\rightarrow$ MLP Classifier $\rightarrow$ Document-level probability aggregation.

* **Goal:** Evaluate how well frozen BERT representations capture **authorial style** across genres versus **domain/topic shortcuts** within the same genre.

### Why Intermediate BERT Layers (6–9) Instead of the Final Layer (12)?

In our pipeline, rather than extracting representations from BERT’s final hidden layer (`layer 12`), we set the default encoder configuration to average the hidden states of intermediate layers `(6, 7, 8, 9)` before applying token-level mean pooling (excluding `[CLS]`, `[SEP]`, and padding tokens) and genre centering (`center_by_genre`).

This design choice is grounded in interpretability studies on Transformer representations—most notably **Jawahar et al. (2019)** (*"What does BERT learn about the structure of language?"*, ACL) and **Tenney et al. (2019)** (*"BERT Rediscovers the Classical NLP Pipeline"*, ACL). These works demonstrate that BERT organizes linguistic information hierarchically across its 12 layers:

* **Lower layers (1–4):** Capture surface-level lexical and morphological features (word boundaries, basic POS tags).
* **Middle-to-upper layers (6–9):** Best encode **syntactic structure** (e.g., dependency trees, clause structure, and phrasing rhythm).
* **Top layers (10–12):** Become heavily specialized for domain-specific lexical semantics, topic, and the Masked Language Modeling pre-training objective.

Because cross-genre authorship attribution requires capturing an author's structural idiolect while remaining invariant to topic shifts (`fiction` $\leftrightarrow$ `nonfiction`), intermediate layers provide a more syntax-driven, genre-robust 768-dimensional representation. In our first prototype, `(6, 7, 8, 9)` was used by default across all runs; in the new **Lab phase (`Early Victorian`)**, we directly validate this theoretical choice through an ablation study comparing `layers=(6, 7, 8, 9)` against `layers=(12,)`.

## 2. Understanding the Metrics (How to Read the Numbers)

Because a single book is tens of thousands of words long while BERT accepts at most 512 tokens, our pipeline operates at two levels: **Chunks** and **Documents**.

| Metric | What It Is & How It Is Computed | How to Interpret It | 
| ----- | ----- | ----- | 
| **Chunk Macro-F1** | The unweighted average of the $F_1$ scores across all 12 authors, where **every single 510-token chunk** is evaluated independently. | Measures how well the MLP recognizes the author from a **single isolated page** (\~350–400 words). It is naturally lower and noisier because individual paragraphs may contain generic dialogue or descriptions. | 
| **Doc Macro-F1** *(Primary Metric)* | For a given book, we average the softmax probability vectors of **all its chunks** ($\bar{p}_{\text{doc}} = \frac{1}{K}\sum_{k=1}^K p_{\text{chunk}, k}$) and pick the highest-scoring author. We then compute the Macro-F1 across books. | Measures book-level attribution. Averaging across dozens of chunks cancels out local noise (a "wisdom of the crowds" effect across pages), boosting $F_1$ by **+0.15 to +0.23** over Chunk F1. | 
| **Val-Loss** | **Sample-weighted Cross-Entropy Loss** computed at the **chunk level** on the validation set. Every author is weighted equally, and each genre within an author is weighted equally. | Measures the **confidence and calibration** of the MLP on individual chunks (random guessing across 12 authors yields $-\ln(1/12) \approx 2.48$). It is used for Early Stopping and hyperparameter selection. | 

## 3. Experimental Setup: `LOGO` vs. `Stratified` CV

In all runs, one genre was locked away as an untouched Test Set (`run_test=False`), leaving **2 genres** in the development pool. We compared two validation strategies on those 2 remaining genres:

1. **`LOGO` (Leave-One-Genre-Out CV — 2 Folds):**

   * **How it works:** Fold 1 trains on Genre A and validates on Genre B; Fold 2 trains on Genre B and validates on Genre A.

   * **What it measures:** True **cross-genre generalization** (out-of-domain). The model must recognize the author in a genre it has *never* seen during training.

2. **`Stratified` (5-Fold Stratified CV):**

   * **How it works:** Books from both training genres are mixed together and split 80% Train / 20% Val, stratified by author.

   * **What it measures:** **In-genre generalization** (in-domain). The validation books are unseen, but the model has already seen other books of the *same genres* during training.

## 4. Validation Results & How to Interpret Them

*Random baseline for 12 classes: Accuracy* $= 1/12 \approx 0.083$*, Val-Loss* $= \ln(12) \approx 2.485$*.*

| Locked Test Genre | Validation Genres (Pool) | CV Mode | Val-Loss | Doc Macro-F1 ($\pm$ std) | Doc Accuracy | Chunk Macro-F1 | Optimal Epochs | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **drama** | `fiction` $\leftrightarrow$ `nonfiction` | **LOGO** | 1.440 | **0.711** $\pm 0.181$ | 0.771 | 0.475 | **17** | 
| **fiction** | `drama` $\leftrightarrow$ `nonfiction` | **LOGO** | 1.950 | **0.509** $\pm 0.089$ | 0.514 | 0.294 | **8** | 
| **nonfiction** | `drama` $\leftrightarrow$ `fiction` | **LOGO** | 1.809 | **0.535** $\pm 0.127$ | 0.560 | 0.320 | **10** | 
| **drama** | `fiction` + `nonfiction` | **Stratified** | 0.551 | **0.971** $\pm 0.015$ | 0.978 | 0.816 | **39** | 
| **fiction** | `drama` + `nonfiction` | **Stratified** | 0.742 | **0.979** $\pm 0.025$ | 0.981 | 0.753 | **41** | 
| **nonfiction** | `drama` + `fiction` | **Stratified** | 0.571 | **0.964** $\pm 0.034$ | 0.972 | 0.816 | **40** | 

### Key Takeaways from the Numbers:

1. **The Domain Shift Gap (`0.97` vs. `0.51–0.71`):**
   In `Stratified` CV, the model achieves near-perfect book attribution (`0.96–0.98` Doc F1). However, when forced to transfer across genres in `LOGO`, performance drops to `0.51–0.71`. This proves that frozen BERT embeddings contain strong **topic, register, and character-name cues** that help within the same genre but fail when the genre changes.

2. **The Early Stopping Clue (`40 epochs` vs. `8–17 epochs`):**
   In `Stratified` CV, validation loss keeps improving for **\~40 epochs** because memorizing genre-specific content helps on same-genre validation books. In `LOGO`, validation loss starts degrading after just **8–17 epochs** (and at epoch 1–2 with higher learning rates): the longer the MLP trains on a single genre, the more it overfits to that genre's register and topic.

3. **`Drama` is the Outliers' Genre:**
   When `drama` is excluded (`test_drama`), `LOGO` transfers between prose genres (`fiction` $\leftrightarrow$ `nonfiction`) and reaches a respectable **0.711 Doc F1**. Whenever `drama` is part of the `LOGO` transfer (`test_fiction` and `test_nonfiction`), Doc F1 drops to **\~0.51–0.53** due to the extreme structural formatting of theatre plays (stage directions, uppercase character cues, pure dialogue).

## 5. What Went Well vs. What Went Wrong

### What Worked Well

* **End-to-End Pipeline Stability:** Document-level splitting (zero chunk leakage), embedding caching, and coarse-to-fine search worked smoothly.

* **Longer Context Always Wins:** `chunk_size = 510` consistently beat `128` and `256` across all 6 experiments, confirming that stylistic footprint requires longer syntactic spans.

* **Document Aggregation Boost:** Averaging chunk probabilities across a full book reliably adds **\~20 F1 points** over single-chunk predictions.

### What Went Wrong (and Why We Are Updating the Setup)

1. **Severe Dataset Noise Discovered in the Old 12 Authors:**

   * **Duplicate/Multi-volume Leakage:** The 335 files actually contained only 322 distinct works (e.g., Galsworthy's *Forsyte Saga* was split across 4 separate files, and *Plays* across 5 files). In `Stratified` CV, Volume 1 ended up in Train and Volume 2 in Val, artificially inflating the `0.97` score.

   * **Translated Authors:** Authors like Strindberg (translated from Swedish) and Tagore (from Bengali) meant the model was partially classifying the *translator's* English style.

   * **Small & Unbalanced Nonfiction Pool:** Only 48 `nonfiction` documents (\~4 per author), making macro-F1 highly volatile.

2. **Hyperparameter Hitting the Boundary:**
   The best configurations always hit the regularizer boundary (`dropout = 0.5`, `lr = 1e-4`), showing the MLP needed stronger regularization to avoid memorizing content.

3. **Chunk Val-Loss vs. Doc F1 Mismatch in `LOGO`:**
   With few documents per genre, lower chunk-level cross-entropy did not always correspond to the highest document-level Macro-F1.