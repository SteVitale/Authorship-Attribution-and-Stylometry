# Experimental protocol — frozen encoder + MLP, cross-genre authorship attribution

## 1. Task

Closed-set authorship attribution: given a whole book, predict which of *N* known authors wrote it.
Every experiment has the same shape: **train on all books of genre A, evaluate on all books of genre B**,
with the same authors in both genres (A→B and B→A, genres = fiction, nonfiction).
The encoder (BERT) is frozen; only a small MLP head is trained.

## 2. Data

| Set | Role | Authors | Era (birth year + 40) |
| :-- | :-- | :-- | :-- |
| **Early** | **Lab** (development: look at results, tune, compare) | 13 | 1830–1880 |
| **Late** | **Exam** (final evaluation, run once) | 10 | 1880–1930 |

- The two author sets are **disjoint**: nothing tuned on Early is tuned on the Exam authors.
- Only works with at least 5 distinct works in **both** genres (after removing duplicates and volumes of the same work).
- At most **12 works per author and genre** (`max_docs_per_genre`, most downloaded first, deterministic).
- Folders: `<dir>/<NN_Surname, Forename>/<genre>_<PGid>.txt`.

Cleaning (applied to every book): Gutenberg header/footer, credit line and closing line removed; the author's own
name removed from his/her books. Optional **content masking** (spaCy): named entities, proper nouns and numbers → `[MASK]`.

## 3. Pipeline

1. **Chunks**: books are cut into non-overlapping token chunks (256 or 510 tokens).
2. **Embeddings** (cached): frozen `bert-base-cased`, mean pooling over the chosen hidden layers (`layers`);
   optional per-genre centering (subtracts the mean embedding of each genre; no author labels used).
3. **Head**: standardization + classifier with 0 (linear), 1 or 2 hidden layers; loss weighted so that every author counts the same.
4. **Prediction**: probabilities of the chunks of a book are averaged → one prediction per book.

## 4. Phases

### Lab (Early authors) — `python train.py --phase lab`

| Direction | Train | Validation (VL) |
| :-- | :-- | :-- |
| fiction → nonfiction | 100% fiction | 100% nonfiction |
| nonfiction → fiction | 100% nonfiction | 100% fiction |

1. Coarse-to-fine hyperparameter search on these 2 folds (early stopping on the VL loss). Configurations are ranked by the
   **book-level log-loss** (`doc_nll`) averaged over the 2 directions; accuracy and macro-F1 are printed but not used to choose.
2. Saved: best hyperparameters + **mean optimal number of epochs** (`lab_search/best_params.json`) and the Lab config.
3. An ensemble is trained on each direction for that fixed number of epochs and evaluated on the VL (reported with 95% bootstrap CI).

Lab results are **optimistic** (selection and evaluation use the same books); they are for comparing configurations.

### Exam (Late authors) — `python train.py --phase exam`

| Direction | Train (TR) | Test (TS) |
| :-- | :-- | :-- |
| fiction → nonfiction | 100% Late fiction | 100% Late nonfiction |
| nonfiction → fiction | 100% Late nonfiction | 100% Late fiction |

- Hyperparameters, chunk size and **number of epochs are read from the Lab**; there is no search and no early stopping.
- **In-genre reference** (`include_ingenre_ref`, also run in the Lab): 70% / 30% of the fiction books of the same authors,
  to measure the gap between "new books, same genre" and "new genre". It is also a health check: in-genre scores
  must be high (earlier runs: ~0.97); if not, something is broken.
- Reported: document accuracy and macro-F1 with 95% bootstrap CI, per-author report, confusion matrix.

## 5. Experimental factors (decided in the Lab)

| Factor | Levels |
| :-- | :-- |
| Layers | last layer `(12,)` vs intermediate `(6, 7, 8, 9)` |
| Content masking | off (`baseline`) vs on (`masked`) |
| Genre normalization | centering (default) / centering + scaling (`--scale-genre`) / none (`--no-center`) |

Each combination has its own output folder (`outputs/<encoder>_<condition>_L<layers>/`), its own Lab search and its own embeddings cache.
To compare only the effect of masking, give the masked run the same hyperparameters as the baseline run
(otherwise masking and re-tuning are confounded; declare which was done).

### Unsupervised Genre Alignment (`center_by_genre`)
When encoding texts with frozen BERT, the resulting 768-dimensional embeddings capture not only authorial style, but also a strong macroscopic **genre shift**: `fiction` chunks (narrative past tense, dialogue) and `nonfiction` chunks (expository present tense, argumentative connectors) naturally cluster in different regions of the latent space. If an MLP classifier is trained exclusively on `fiction` coordinates and evaluated directly on `nonfiction` coordinates, this geometric shift degrades classification performance.

To mitigate this without leaking author labels, we apply **Unsupervised Genre Mean Centering** (`center_by_genre=True`), a first-order *Unsupervised Domain Adaptation* technique:
$$\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}_{g(i)}, \quad \text{where} \quad \boldsymbol{\mu}_g = \frac{1}{|C_g|} \sum_{j \in C_g} \mathbf{x}_j$$

* **How it works:** For each genre $g \in \{\text{fiction}, \text{nonfiction}\}$, we compute the centroid $\boldsymbol{\mu}_g$ across all chunks belonging to that genre (representing the "average generic novel" or "average generic essay") and subtract it from every chunk of that genre.
* **Why it is valid on the Test Set (Zero Label Leakage):** Computing $\boldsymbol{\mu}_g$ only requires knowing the macroscopic genre of the evaluation corpus (which is known by design in a cross-genre benchmark) and **never accesses author labels**.
* **Complementarity with Content Masking:** While `spaCy` Content Masking operates at the **token level** (removing topic-specific proper nouns and entities before BERT), `center_by_genre` operates in the **latent space** (aligning the global distribution of the two genres onto the origin $\mathbf{0}$ so that the MLP only evaluates how a specific author deviates from the average of that genre). Its exact impact is quantified in our Lab phase via the `--no-center` and `--scale-genre` ablations.

## 6. Rules

1. **The Exam is run once**, after the configuration is frozen. No result of the Exam may change a choice.
2. The Exam must use the same configuration as the Lab (encoder, layers, centering, masking, cap, cleaning).
3. If the Exam is repeated (e.g., after a crash), say so in the report.
4. The factors to be run in the Exam (e.g., the 2×2 of layers × masking) are declared **before** running it,
   and all are reported, including the bad ones.
5. Report both directions; never only the better one.

## 7. Metrics

- **Document level** (main): accuracy and macro-F1 over the authors present in the evaluated set; chance = 1/N.
- Chunk level (secondary): shows how much the aggregation over the book helps.
- 95% bootstrap confidence intervals (resampling books): with ~80–90 books per direction they are wide.

## 8. Run order

```bash
python train.py --phase lab  --generate-cache            # embeddings of the Early authors
python train.py --phase lab                              # search + Lab results
python train.py --phase lab  --layers 6 7 8 9            # ablation: intermediate layers
python train.py --phase lab  --mask-content              # ablation: content masking
python train.py --phase lab  --no-center                 # ablation: no genre centering
python train.py --phase lab  --scale-genre               # ablation: centering + scaling
# ... choose the final configuration, write it down ...
python train.py --phase exam                             # ONCE
```

## 9. Limitations to state in the report

- Few books per author and genre (5–12): metrics are noisy; the nonfiction → fiction direction trains on very little data.
- Lab numbers are optimistic; only the Exam numbers estimate generalization.
- Authors of Lab and Exam are similar (English, 19th–early 20th century).
- Genre labels come from library subject headings (heuristics) and some books are borderline.
- The number of epochs found in the Lab is transferred to the Exam as an approximation.
- Translations, prefaces, character names and stage directions are not removed (character names are partly removed by masking).