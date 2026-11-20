# Authorship Attribution & Stylometry: Features, Techniques & Experimental Reference Guide

This document serves as the complete technical and theoretical reference manual for our **Frozen BERT + MLP Cross-Genre Authorship Attribution** pipeline. Every preprocessing step, latent-space transformation, training mechanism, metric, and experimental protocol implemented in the codebase is documented below with its mathematical formulation, theoretical justification, and ablation flags.

---

## 1. Corpus Curation & Text Preprocessing

### 1.1 Disjoint Era Splitting: Lab (`Early`) vs. Exam (`Late`)
To prevent any form of hyperparameter or epoch overfitting on the test authors, the benchmark is divided into two chronologically and authorially disjoint corpora of native English prose writers:
* **Lab Corpus (`Early Victorian`, active ca. 1830--1880):** 13 authors (after removing the noisy periodical/travelogue outlier Maturin Murray Ballou). Used exclusively for development, hyperparameter tuning, optimal epoch estimation, and ablation studies.
* **Exam Corpus (`Late Victorian`, active ca. 1880--1930):** 10 completely different authors. Used **once** as a blind hold-out test set with frozen configurations transferred from the Lab.

**What we filter out (Zero-Noise Rules):**
1. **No Translated Authors:** Writers translated into English (e.g., Strindberg, Tagore in the first prototype) are excluded so the classifier models the author's idiolect rather than the translator's style.
2. **No Anthologists / Multi-Author Compilations:** Editors of fairy-tale collections or historical compilations (e.g., Andrew Lang) and collaborative works are excluded.
3. **Strict 1 Work = 1 File Deduplication:** Multi-volume splits of the same novel (which caused train/validation leakage in the first prototype's `Stratified` CV) are deduplicated, keeping a single complete edition per work.
4. **Prose-Only Focus (`fiction` $\leftrightarrow$ `nonfiction`):** Theatre scripts (`drama`) are excluded because their structural formatting (uppercase character cues, stage directions, short dialogue lines) introduces an extreme formatting shift rather than a prose stylistic shift.

---

### 1.2 Deterministic Per-Genre Document Cap (`max_docs_per_genre = 12`)
In Project Gutenberg, author prolificacy varies wildly (e.g., W.H.G. Kingston has over 100 adventure novels, while other authors have 5--8 works per genre). In `loading.py`, we cap every $(\text{author}, \text{genre})$ pair at a maximum of $M = 12$ documents, prioritizing the editions with the highest download counts in `clean_docs_<era>_victorian.csv`.

* **How it works:** For each author $a$ and genre $g \in \{\text{fiction}, \text{nonfiction}\}$, documents are sorted deterministically by $(\text{downloads descending}, \text{doc\_id ascending})$ and truncated to the top $M = 12$ files (yielding $\sim 5\text{--}12$ documents per author and genre).
* **Why we use it:**
  1. **Centroid Balance:** Prevents hyper-prolific authors from dominating the unsupervised genre mean vector $\boldsymbol{\mu}_g$ during `center_by_genre`.
  2. **Epoch Scale Alignment:** Keeps the total number of chunks (and therefore gradient updates per epoch) comparable between the Lab (`Early`, 252 docs across 13 authors) and the Exam (`Late`, 171 docs across 10 authors), ensuring that the optimal epoch count found in the Lab transfers accurately to the Exam.

---

### 1.3 Gutenberg Boilerplate Stripping (`clean_text = True`)
Project Gutenberg files contain legal licenses, transcriber notes, and catalog headers that can leak file-vintage metadata.
* **How it works (`strip_gutenberg` in `cleaning.py`):**
  1. Slices the text after the `*** START OF THIS PROJECT GUTENBERG EBOOK ...` (or legacy `*END* THE SMALL PRINT`) marker.
  2. Slices the text before the `*** END OF THIS PROJECT GUTENBERG EBOOK ...` or `End of the Project Gutenberg` footer.
  3. Strips transcriber credit paragraphs (`Produced by...`, `Transcribed by...`) if they appear within the first $2000$ characters of the book body.

---

### 1.4 Self-Reference & Author Name Removal (`remove_author_name = True`)
Books frequently contain the author's name in title pages, prefaces, headers, or introductions (e.g., *"By Charles Dickens"* or *"Preface to the Dickens Edition"*).
* **How it works (`remove_author_name` in `cleaning.py`):** Parses the author folder name (e.g., `05_Bennett, Arnold` $\rightarrow$ surname `Bennett`, forename `Arnold`) and builds a case-insensitive regular expression matching the surname optionally preceded by any combination of initials (`A.`, `G. B.`) or forenames, plus optional possessive suffixes (`'s`). All matches inside that author's own documents are deleted before chunking or masking.
* **Why we use it:** Eliminates trivial lexical leakage where the network recognizes an author simply because their name appears in the front matter.

---

### 1.5 Linguistic Content Masking via `spaCy` (`mask_content`, `--mask-content`)
When transferring across genres (`fiction` $\leftrightarrow$ `nonfiction`), a classifier trained on raw text can memorize **topic and content shortcuts**—such as character names (*Utterson*, *Hyde*), geographical settings (*London*, *Paris*), organizations, or historical dates (*1885*)—which helps within the same genre (`Stratified` CV) but fails on a new genre.

To isolate syntax and structural style from lexical topic, we implement **Linguistic Content Masking** (`mask_corpus_spacy` in `cleaning.py`):
* **How it works:**
  1. Each document is split at paragraph/sentence boundaries into safe blocks of at most $100{,}000$ characters (`_split_text`) to prevent RAM Out-Of-Memory spikes, then processed in batch via `spaCy` (`en_core_web_sm` with `parser` and `lemmatizer` disabled for CPU efficiency).
  2. Every character span matching either a **content-bearing Named Entity** (`PERSON`, `GPE`, `LOC`, `ORG`, `NORP`, `FAC`, `EVENT`, `WORK_OF_ART`, `LAW`, `PRODUCT`, `DATE`, `TIME`, `CARDINAL`, `ORDINAL`, `QUANTITY`, `MONEY`, `PERCENT`) or a **Proper Noun / Number POS tag** (`PROPN`, `NUM`, explicitly excluding the first-person pronoun `"I"`) is replaced with the token `[MASK]`.
  3. Adjacent or overlapping spans are merged, and consecutive `[MASK] [MASK]` sequences are collapsed into a single `[MASK]`.
  4. The resulting masked DataFrame is serialized to disk (`cache/spacy_masked_<era>_cap12_<hash>.pkl`) so `spaCy` runs only once per corpus.
* **Why `spaCy` instead of handcrafted Regex:** Unlike regexes, statistical POS+NER tagging detects proper nouns at the beginning of sentences (distinguishing *"Utterson sighed."* from *"Suddenly he sighed."*) while preserving 19th-century emphatic capitalization of common abstract nouns (*Nature*, *Truth*, *Society*).
* **What remains for BERT:** Punctuation habits, function words, verb tenses, clause subordination, adjectives, adverbs, and common nouns—the core building blocks of stylometry.

---

## 2. Document Splitting & Token Chunking

### 2.1 Strict Document-Level Splitting
A foundational rule of our pipeline (`splits.py`) is that **all train/validation/test splits occur at the document (book) level prior to chunking**.
* **Why it matters:** Chunks from the same book share identical characters, plot, vocabulary, and local editing. Splitting random chunks across Train and Validation/Test would cause severe data leakage and artificially inflate accuracy near $1.00$. In our setup, all chunks of a book belong strictly to `train_docs` or strictly to `eval_docs`.

---

### 2.2 Non-Overlapping Token Chunking (`chunk_size = 510`, `chunk_overlap = 0`)
Because `bert-base-cased` has a maximum positional embedding limit of $512$ tokens (including `[CLS]` and `[SEP]`), each book's tokenized ID sequence is partitioned into contiguous windows (`chunk_ids` in `chunking.py`).
* **How it works:** Given token sequence $(t_1, t_2, \dots, t_L)$ and chunk size $S \in \{256, 510\}$ with overlap $O = 0$, the book is sliced into windows of length $S$.
* **Short-Tail Dropping Rule:** If the final remainder chunk at the end of a book has length $< \lfloor S / 2 \rfloor$ (and the book already has at least one full chunk), that short tail is discarded. This prevents noisy, high-variance embeddings generated from a few trailing words at the end of a chapter.
* **Empirical Finding:** Across all experiments in our first prototype, `chunk_size = 510` (~350--400 words, roughly one printed page) consistently achieved lower validation loss and higher Macro-F1 than `128` or `256`, proving that stylistic syntax requires longer context windows.

---

## 3. Frozen BERT Encoder & Latent Space Transformations

### 3.1 Frozen Transformer Backbone (`bert-base-cased`) & Disk Caching
We use pretrained `bert-base-cased` (`models/encoder.py`) with all Transformer weights frozen ($\nabla_{\theta_{\text{BERT}}} \mathcal{L} = \mathbf{0}$).
* **Why `cased` instead of `uncased`:** Capitalization carries vital stylistic information (sentence length, dialogue tags, proper vs. common noun usage, exclamation/question casing).
* **Why Frozen:** Fine-tuning $110\text{M}$ parameters on only 5--12 books per author in a single genre leads to immediate catastrophic overfitting on genre content. Freezing BERT turns it into a deterministic linguistic feature extractor and allows us to pre-compute and cache all chunk embeddings once (`cache/*.pt`), indexed by an MD5 `corpus_fingerprint` that hashes the exact text, document order, `mask_content` flag, and `max_docs_per_genre` cap.

---

### 3.2 Intermediate Layer Averaging (`layers = (6, 7, 8, 9)` vs. `(12,)`)
Instead of taking only the final Transformer block (`layer 12`), our default configuration averages the hidden representations across intermediate layers $\mathcal{L} = \{6, 7, 8, 9\}$ and applies **token-level Mean Pooling** over all valid content tokens (excluding `[CLS]`, `[SEP]`, and `[PAD]`).

$$\mathbf{x}_i = \frac{1}{|T_i|} \sum_{t \in T_i} \left( \frac{1}{|\mathcal{L}|} \sum_{\ell \in \mathcal{L}} \mathbf{h}_{i, t}^{(\ell)} \right) \in \mathbb{R}^{768}$$

where $T_i$ is the set of non-special tokens in chunk $i$, and $\mathbf{h}_{i,t}^{(\ell)} \in \mathbb{R}^{768}$ is the hidden state of token $t$ at layer $\ell$.

* **Theoretical Grounding (BERTology):** Interpretability studies by **Jawahar et al. (2019)** (*"What does BERT learn about the structure of language?"*, ACL) and **Tenney et al. (2019)** (*"BERT Rediscovers the Classical NLP Pipeline"*, ACL) show that BERT stratifies linguistic knowledge across its 12 layers:
  * **Layers 1--4:** Surface lexical and morphological features (word boundaries, basic POS).
  * **Layers 6--9:** Peak encoding of **syntactic structure** (dependency parse trees, clause subordination, phrasing rhythm).
  * **Layers 10--12:** Domain-specific lexical semantics, topic, and adaptation to the Masked Language Modeling pre-training head.
* **Ablation Flag (`--layers 12` vs. `--layers 6 7 8 9`):** Tested in the Lab to verify whether syntax-heavy middle layers transfer across genres better than the semantic final layer.

---

### 3.3 Unsupervised Genre Alignment (`center_by_genre`, `--no-center`, `--scale-genre`)
When encoding texts with frozen BERT, the resulting $768$-dimensional embeddings capture not only authorial style, but also a strong macroscopic **genre shift**: `fiction` chunks (narrative past tense, dialogue) and `nonfiction` chunks (expository present tense, argumentative connectors) naturally cluster in different regions of the latent space. If an MLP classifier is trained exclusively on `fiction` coordinates and evaluated directly on `nonfiction` coordinates, this geometric shift degrades classification performance.

To mitigate this without leaking author labels, we apply **Unsupervised Genre Mean Centering** (`center_by_genre = True`), a first-order *Unsupervised Domain Adaptation (UDA)* technique:

$$\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}_{g(i)}, \quad \text{where} \quad \boldsymbol{\mu}_g = \frac{1}{|C_g|} \sum_{j \in C_g} \mathbf{x}_j$$

Optionally, with `--scale-genre` (`scale_by_genre = True`), we also normalize the per-dimension variance of each genre (per-genre Z-score alignment):

$$\tilde{\mathbf{x}}_i = \frac{\mathbf{x}_i - \boldsymbol{\mu}_{g(i)}}{\max(\boldsymbol{\sigma}_{g(i)}, 10^{-6})}$$

* **How it works:** For each genre $g \in \{\text{fiction}, \text{nonfiction}\}$, we compute the centroid $\boldsymbol{\mu}_g$ across all chunks belonging to that genre (representing the "average generic novel" or "average generic essay") and subtract it from every chunk of that genre.
* **Why it is valid on the Test Set (Zero Label Leakage):** Computing $\boldsymbol{\mu}_g$ only requires knowing the macroscopic genre of the evaluation corpus (which is known by design in a cross-genre benchmark) and **never accesses author labels**.
* **Complementarity with Content Masking:** While `spaCy` Content Masking operates at the **discrete token level** (removing topic-specific proper nouns and entities before BERT), `center_by_genre` operates in the **continuous latent space** (aligning the global distribution of the two genres onto the origin $\mathbf{0}$ so that the MLP only evaluates how a specific author deviates from the average of that genre).
* **Ablation Flags:** `--no-center` disables genre alignment completely; `--scale-genre` adds standard deviation scaling.

---

## 4. Classifier Architecture, Weighting & Hyperparameter Search

### 4.1 Standardized Linear / MLP Classifier Head
On top of the $768$-dimensional chunk embeddings, we train a lightweight feedforward network (`models/mlp.py` & `training/fit.py`):
1. **Input Standardization:** Each feature dimension $d \in \{1, \dots, 768\}$ is standardized using the mean and standard deviation computed **strictly on the training chunks** of the current fold/split.
2. **Configurable Depth (`n_hidden_layers` $\in \{0, 1, 2\}$):**
   * `0`: Pure **Linear Classifier** (Logistic Regression head: $\mathbb{R}^{768} \rightarrow \mathbb{R}^{N_{\text{authors}}}$), included in the search space to prevent non-linear overfitting to the source genre.
   * `1` or `2`: Multi-Layer Perceptron with hidden dimension `hidden_dim` $\in \{64, 128, 256, 512\}$, non-linear activation, and heavy `dropout` $\in \{0.3, 0.5, 0.7\}$.

---

### 4.2 Author- & Genre-Balanced Sample Weighting (`use_sample_weights = True`)
Even with a document cap of 12 books per genre, longer novels produce many more 510-token chunks than shorter essays. Without correction, authors with longer books would dominate the Cross-Entropy gradient.
* **How it works:** In `fit.py`, each training chunk $i$ belonging to author $a(i)$ and genre $g(i)$ receives an inverse-frequency weight $w_i$ such that:
  1. Every author has equal total weight in the training loss: $\sum_{i : a(i) = a} w_i = \text{const}$ for all authors $a$.
  2. Within any given author $a$, every training genre has equal weight.
* **Why we use it:** Directly aligns the training objective with our primary evaluation metric (**Macro-F1**), which weights all authors equally regardless of book length.

---

### 4.3 Coarse-to-Fine Hyperparameter Search (`search.py`)
In the Lab phase (`Early Victorian`), hyperparameters are tuned across the 2 cross-genre folds (`fiction` $\rightarrow$ `nonfiction` and `nonfiction` $\rightarrow$ `fiction`) in two stages:
1. **Stage 1 — Coarse Random Search (`n_trials = 20`):** Samples 20 random configurations from the full search space (`chunk_size`, `hidden_dim`, `n_hidden_layers`, `dropout`, `lr` $\in \{3\times 10^{-5}, 10^{-4}, 3\times 10^{-4}\}$, `weight_decay` $\in \{10^{-4}, 10^{-2}, 10^{-1}\}$). Each trial trains with AdamW and **Early Stopping** (`patience = 6` epochs on the chunk validation loss) and records the mean optimal stopping epoch across the two directions (`best_epochs_mean`).
2. **Stage 2 — Fine Grid Search (`top_k_fine = 3`, `max_fine_trials = 30`):** Locks `chunk_size` to the #1 coarse trial and builds a focused Cartesian grid using only the parameter values present in the top 3 coarse trials (evaluating up to 30 unseen combinations).

---

### 4.4 Model Selection Metric: Book-Level Log-Loss (`doc_nll`)
In our first prototype, selecting hyperparameters via chunk-level cross-entropy (`val_loss`) sometimes disagreed with document-level Macro-F1 (`doc_macro_f1`). In the updated pipeline (`metrics.py` & `config.py`), the default selection criterion is **Book-Level Negative Log-Likelihood (`doc_nll`)**:

$$\text{doc\_nll} = -\frac{1}{|D_{\text{val}}|} \sum_{d \in D_{\text{val}}} \ln \left( \max\left(\bar{p}_{d, y_d}, \, 10^{-9}\right) \right)$$

where $\bar{p}_{d, y_d}$ is the document-averaged predicted probability assigned to the true author $y_d$ of book $d$.
* **Why `doc_nll` is the ideal selector:**
  * Unlike `val_loss` (which scores isolated chunks), `doc_nll` evaluates the **aggregated book prediction**—matching how the model is actually used at test time.
  * Unlike `doc_macro_f1` (which is a discrete step function based on $\arg\max$ that changes in jumps of $\sim 1/80$ when a single book flips), `doc_nll` is **smooth, continuous, and sensitive to probability calibration**, making hyperparameter ranking much more stable on small validation sets.

---

### 4.5 Deep Ensemble Retraining (`n_ensemble = 5`)
Once the Lab search identifies the winning hyperparameters and the mean optimal stopping epoch $E^* = \text{best\_epochs\_mean}$, final evaluation (both in Lab VL reporting and in Exam TS reporting) trains an **Ensemble of $M = 5$ independent models** (`training/ensemble.py`):
* **How it works:** 5 models are initialized with different random seeds ($\text{seed} + 0, \dots, \text{seed} + 4$) and trained on $100\%$ of the source genre documents for **exactly $E^*$ epochs** (without touching the target genre for early stopping). At inference, their softmax probability distributions are averaged across all 5 models before aggregating by document.
* **Why we use it:** Reduces variance from random weight initialization and random mini-batch shuffling, yielding cleaner probabilities and a consistent $+1\text{--}2\%$ boost in document Macro-F1.

---

## 5. Inference, Aggregation & Evaluation Metrics

### 5.1 Document-Level Probability Pooling (`aggregate_by_doc`)
A single 510-token chunk (~1 page) may consist purely of generic dialogue or a brief description, making chunk-level attribution noisy. To classify an entire book $d$ composed of chunks $C_d = \{1, \dots, K_d\}$, we average the predicted probability vectors across all its chunks:

$$\bar{\mathbf{p}}_d = \frac{1}{K_d} \sum_{k \in C_d} \mathbf{p}_k \in \Delta^{N_{\text{authors}}-1}, \quad \hat{y}_d = \arg\max_{c \in \{1, \dots, N\}} \bar{p}_{d, c}$$

* **Why Soft Probability Averaging works:** By averaging softmax probabilities across dozens of chunks per book, transient noise on uncharacteristic pages cancels out while consistent syntactic signals accumulate—boosting Macro-F1 by **$+0.15$ to $+0.23$** over individual chunk predictions (`chunk_macro_f1`).

---

### 5.2 Precision, Recall, Macro-F1 & Bootstrap Confidence Intervals
All primary metrics reported in `summary_lab.csv` and `summary_exam.csv` are computed **at the document (book) level** over the set of authors present in the evaluation split:

* **Per-Author Precision ($\text{P}_a$) and Recall ($\text{R}_a$):**
  $$\text{Precision}_a = \frac{\text{Books of author } a \text{ correctly predicted as } a}{\text{Total books predicted as author } a}, \quad \text{Recall}_a = \frac{\text{Books of author } a \text{ correctly predicted as } a}{\text{Total true books of author } a \text{ in eval set}}$$
* **Document Macro-F1 (`doc_macro_f1` — Primary Metric):**
  $$\text{Macro-F1} = \frac{1}{N_{\text{authors}}} \sum_{a=1}^{N_{\text{authors}}} \frac{2 \cdot \text{Precision}_a \cdot \text{Recall}_a}{\text{Precision}_a + \text{Recall}_a}$$
  Treats every author equally regardless of whether they have 5 or 12 books in the test genre. Random guessing baseline is $1 / N_{\text{authors}}$ ($\approx 0.077$ for 13 Lab authors; $0.100$ for 10 Exam authors).
* **95% Bootstrap Confidence Intervals (`bootstrap_ci`, `n_bootstrap = 1000`):**
  Because each evaluation direction contains $\sim 80\text{--}150$ books in total, we resample the evaluated books with replacement $1000$ times and report the $2.5\text{th}$ and $97.5\text{th}$ percentiles of `doc_macro_f1` and `doc_accuracy`. This quantifies the statistical uncertainty of every result.

---

## 6. Experimental Protocols: Evolution & Design

### 6.1 Why We Replaced the First Prototype (`LOGO` vs. `Stratified` on 3 Genres)
In our initial experiment (12 authors, 3 genres: `drama`, `fiction`, `nonfiction`), we compared two inner CV strategies:
* **`Stratified` 5-Fold CV (In-Genre):** Mixed the two training genres and held out $20\%$ of books from those *same genres*. Achieved **0.96--0.98 Doc Macro-F1** after training for **~40 epochs**, because the MLP memorized genre-specific content, character names, and multi-volume duplicates.
* **`LOGO` 2-Fold CV (Leave-One-Genre-Out):** Trained on one genre and validated on a completely unseen genre. Reached **0.711 Doc Macro-F1** between prose genres (`fiction` $\leftrightarrow$ `nonfiction`), but dropped to **0.51--0.53** whenever `drama` was involved, and required early stopping at **8--17 epochs** (training longer caused severe genre overfitting).

**Why we upgraded to the new protocol:** The first prototype had multi-volume book duplicates, translated authors (Strindberg, Tagore), only 48 `nonfiction` files, and hyperparameter optima stuck on the regularization boundary (`dropout = 0.5`, `lr = 1e-4`).

---

### 6.2 The New Lab $\rightarrow$ Exam Protocol & The `70/30` In-Genre Reference
Our final architecture evaluates three splits in the Lab (`Early`, role `VL`) and three corresponding splits in the Exam (`Late`, role `TS`):

| Split Name | Source (Train) | Target (Eval) | What It Measures |
| :--- | :--- | :--- | :--- |
| `<phase>_fiction_to_nonfiction` | $100\%$ `fiction` books | $100\%$ `nonfiction` books | **Cross-genre transfer** from novels/stories to essays/histories (richer training set $\rightarrow$ smaller eval set). |
| `<phase>_nonfiction_to_fiction` | $100\%$ `nonfiction` books | $100\%$ `fiction` books | **Cross-genre transfer** from essays/histories to novels/stories (smaller training set $\rightarrow$ richer eval set). |
| `<phase>_ingenre_fiction_70_30` | $70\%$ `fiction` books (stratified by author) | $30\%$ `fiction` books (same authors, unseen books) | **In-Genre Reference & Health Check:** Measures same-genre attribution on the exact same authors using the frozen Lab hyperparameters. |

* **Why the `70/30` In-Genre Reference is crucial:**
  1. **Domain-Shift Thermometer:** The difference between `ingenre_fiction_70_30` (expected $\sim 0.90\text{--}0.97$) and the two cross-genre directions (expected $\sim 0.55\text{--}0.75$) provides a direct, quantitative measure of the cross-genre domain shift on the exact same authors.
  2. **Content Masking Proof:** Comparing `baseline` vs. `masked` on the `70/30` in-genre split reveals how much of the in-genre performance relied on character names and proper nouns versus pure syntax.

---

## 7. Summary of Core Assumptions & Methodological Limitations

When presenting or writing the final report, the following assumptions and limitations are explicitly acknowledged:

1. **Transductive Genre Knowledge Assumption (`center_by_genre`):** We assume we know which macro-genre (`fiction` or `nonfiction`) a test book belongs to so we can center the evaluation genre distribution. No author labels are ever used.
2. **Epoch Transfer Assumption (Lab $\rightarrow$ Exam):** Because the Exam forbids touching the test set for early stopping, we assume that the mean optimal epoch count $E^*$ found on the 13 Early Victorian authors transfers well to the 10 Late Victorian authors (supported by the `max_docs_per_genre = 12` cap and sample weighting).
3. **Lab Optimism vs. Exam Unbiasedness:** Metrics reported in the Lab (`summary_lab.csv`) are slightly optimistic because hyperparameter selection (`doc_nll`) and evaluation use the same two cross-genre directions. Only the Exam metrics (`summary_exam.csv`, run once) are unbiased estimates of cross-genre generalization.
4. **Asymmetry Between Directions:** In both eras, authors generally have slightly more `fiction` books (or longer novels) than `nonfiction` books. Consequently, `fiction` $\rightarrow$ `nonfiction` trains on more chunks than `nonfiction` $\rightarrow$ `fiction`. Both directions are always reported together.
5. **Imperfect NER/POS Masking:** While `spaCy` (`en_core_web_sm`) masks the vast majority of character names, places, and dates, rare 19th-century proper nouns or domain-specific common nouns (e.g., *ship*, *parliament*, *parish*) remain unmasked. Conversely, masking replaces tokens with `[MASK]`, slightly altering BERT's attention distribution compared to natural unmasked text.