# Neural Encoders: Frozen BERT and BertAA (LoRA)

Code in `encoder_bert_embedding/src/`. Two models share one data/chunking/reporting layer and one SVM protocol, so their outputs are directly comparable:

- **Frozen BERT** (`bert_frozen/`): `bert-base-cased` is never tuned. Chunk embeddings are cached once, then a `LinearSVC` is fitted on top.
- **BertAA** (`bert_lora/`): `bert-base-cased` is fine-tuned with LoRA, then a `LinearSVC` is fitted on the resulting embeddings.

```text
encoder_bert_embedding/
├── frozen_cache/               # embedding .npz files (frozen model)
├── frozen_outputs/             # frozen results
├── lora_outputs/               # BertAA results
└── src/
    ├── run.py                  # entry point
    ├── common/                 # data, tokenization, chunking, splits, reporting, interface
    ├── bert_frozen/            # frozen_bert.py, frozen_config.py, frozen_svm.py
    └── bert_lora/              # bertAA.py, config.py, encoder.py, features.py, svm_head.py
```

---

## 1. Pipeline overview

```text
masked dataset (none | ner | content)
        │  common/data.py          read manifests + texts
        ▼
documents ──► common/tokenization.py   placeholders -> 1 token each
        │
        ▼  common/chunking.py          non-overlapping token chunks
chunks (doc_id, split, author, genre, input_ids)
        │
        ├────────────── FROZEN ──────────────┐   ├────────────── LORA ───────────────┐
        │ frozen BERT -> embeddings (.npz)   │   │ split train BOOKS: encoder | SVM  │
        │ genre centering / scaling          │   │ LoRA fine-tuning on encoder books │
        │ LinearSVC grid on TR -> VL         │   │ embed SVM books + VL              │
        │                                    │   │ genre centering / scaling         │
        │                                    │   │ LinearSVC grid on SVM books -> VL │
        └────────────────┬───────────────────┘   └───────────────┬───────────────────┘
                         ▼                                       ▼
          best setting per condition on VL  ->  final models  ->  evaluation on TEST
                         ▼
     results CSV, confusion matrices, predictions, McNemar vs baseline
```

Both models predict at **document level**: the SVM decision scores of all chunks of a document are averaged, then `argmax`.

---

## 2. `common/`

| File | Role |
|---|---|
| `data.py` | Reads `<masked_root>/<mask_mode>/dataset_manifest.csv` and `<split>/<author>/<id>.txt`. `check_consistency` verifies that `none`, `ner`, `content` contain exactly the same documents/splits/authors/genres. `check_split_design` prints the split × genre table. |
| `tokenization.py` | `PlaceholderTokenizer`: every placeholder (`[MASK]`, `[NOUN]`, `[PROPN]`, `[VERB]`, `[ADJ]`, `[ADV]`, `[NUM]`) becomes exactly **one** token (default words: `mask`, `noun`, `name`, `verb`, `quality`, `manner`, `number`). Raises if a word is split by the tokenizer. |
| `chunking.py` | `chunk_documents`: cuts each tokenized document into non-overlapping windows of `chunk_size` tokens (max 510). A tail shorter than half a chunk is dropped unless it is the only chunk. Checks that the placeholders found match the `mask_mode`. |
| `splits.py` | `split_books`: per author, picks `round(n_books * ratio)` training books for the SVM (min 1, max n-1). Used by BertAA and by the frozen control. |
| `reporting.py` | `write_reports`: result CSVs, confusion matrices, predictions, exact McNemar test vs baseline. Also `condition_name`. |
| `settings.py` | `DataConfig`: `masked_root`, `model_name`, `placeholder_words`, `seed`. |
| `bert_interface.py` | `BertModel` abstract class: `fit`, `predict`, `evaluate`, `save`, `load`. Implemented by `FrozenBert` and `BertAA`. |

---

## 3. `bert_frozen/`

| File | Role |
|---|---|
| `frozen_config.py` | `Config`: **single source of truth** for the grid, layer groups, condition axes, baseline and SVM solver settings (also read by the LoRA config). |
| `frozen_bert.py` | `FrozenBert`: embedding extraction + cache, grid search, final fits, evaluation, save/load. |
| `frozen_svm.py` | Light worker-side helpers (`build_features`, `build_classifier`, `evaluate_svm`, `run_task`). Imports only numpy/sklearn. |

### 3.1 Embedding extraction and cache

`FrozenBert.build_cache()` (CLI: `--cache-only`) runs BERT once per `(mask_mode, chunk_size)`:

1. Each chunk becomes `[CLS] + ids + [SEP]`, batched (`embed_batch_size=64`, fp16 autocast on GPU, pooling in fp32).
2. For every layer group, the hidden states of its layers are averaged:
   `middle = layers 6–9`, `last = layers 10–12`.
3. Two poolings are stored: `mean` (over text tokens, `[CLS]`/`[SEP]` excluded) and `cls`.
4. Files are written atomically (`.tmp.npz` then `os.replace`) in `frozen_cache/`:

```text
bert-base-cased__<mask_mode>__cs<chunk_size>__<pooling>.npz   # keys: middle, last, __meta__
bert-base-cased__<mask_mode>__cs<chunk_size>__meta.npz        # keys: chunk_doc, genre, __meta__
```

`__meta__` is a JSON header (model, mask mode, chunk size, pooling, layer groups, placeholder words, document ids). A cache whose header differs from the current config is considered **stale** and regenerated.

Verify the cache with:

```bash
python check_cache.py [--masked-root PATH] [--cache-dir PATH]
```

It reports `OK / MISSING / STALE / INVALID / CORRUPT` for every expected file (shape, dtype, NaN/Inf, all-zero rows) and exits with code 1 if anything is wrong.

### 3.2 Features and classifier

- `build_features`: loads one layer group from the `.npz`; with `center=True` subtracts the per-genre mean, with `scale_by_genre=True` also divides by the per-genre std.
- `build_classifier`: `StandardScaler → [Normalizer(l2)] → LinearSVC(class_weight="balanced", dual="auto", tol=1e-4, max_iter=5000)`.

### 3.3 Model selection (`fit`)

1. Make sure caches exist.
2. Grid search: fit on `train`, score on `validation`. One task per feature setting (X built once, reused by all its `C` values); tasks run in parallel with `spawn` worker processes. `n_jobs=0` picks the worker count from CPUs and free RAM.
3. Rank by `(doc_macro_f1, doc_acc, chunk_acc)`.
4. Keep the best setting for every **condition** (`condition_axes = mask_mode × center × layer_group`).
5. Refit one final SVM per condition on `final_train_splits` (default `("train",)`).

### 3.4 Default grid (`frozen_config.py`)

| Parameter | Values |
|---|---|
| `mask_mode` | `none`, `ner`, `content` |
| `chunk_size` | `510` |
| `pooling` | `mean` |
| `layer_group` | `middle`, `last` |
| `center` / `scale_by_genre` | `False/False`, `True/False`, `True/True` (`scale_by_genre` requires `center`) |
| `l2_normalize` | `False` |
| `C` | `1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10` |

→ 198 combinations, 12 conditions. Baseline condition: `none / mean / last / center=False / scale_by_genre=False / l2_normalize=False`.

### 3.5 Frozen control with the BertAA book split

`--frozen-svm-ratio R` fits the frozen SVM **only on the training books** that BertAA would give to its SVM head with `svm_ratio=R` (same `split_books`, same seed). Any remaining difference with BertAA is then due to LoRA, not to the amount of data. Outputs go to `frozen_outputs_books<NN>/` (e.g. `frozen_outputs_books30/`), with `svm_books_report.csv`.

---

## 4. `bert_lora/`

| File | Role |
|---|---|
| `config.py` | `LoraConfig(DataConfig)`: grid, layer groups, condition axes, baseline and SVM settings are **copied from the frozen `Config`**; adds LoRA/training hyperparameters. |
| `encoder.py` | `Encoder`: `bert-base-cased` truncated at the last layer of the group, wrapped with PEFT LoRA, plus a temporary linear classification head. |
| `bertAA.py` | `BertAA`: LoRA runs, head grid, selection, evaluation, save/load. |
| `features.py` | `genre_normalize`: same per-genre centering/scaling as the frozen `build_features`. |
| `svm_head.py` | Standalone `SVMHead` helper (own C-grid, joblib save/load). Not used by the `BertAA` pipeline, which uses `frozen_svm.build_classifier`. |

### 4.1 Encoder

- LoRA on `query` and `value` (`r=8`, `alpha=16`, `dropout=0.2`).
- `embed()`: mean of the hidden states of the layers in the group, then pooling (`mean` excludes `[CLS]`/`[SEP]`, exactly as in the frozen extractor).
- `forward()`: `embed()` + `Dropout(0.1)` + `Linear(768, n_authors)`. The linear head exists only to train LoRA and is discarded afterwards.
- Only `lora_*` weights and `classifier.*` are saved (`trainable_state`).

### 4.2 One encoder run

One LoRA fine-tuning for every `(mask_mode, chunk_size, pooling, layer_group)` of the grid (default: 3 × 1 × 1 × 2 = **6 runs**). For each run (`BertAA._train_run`):

1. Split the training **books** with `split_books(train_docs, svm_ratio, seed)`: `svm_ratio` of the books of each author go to the SVM head, the rest train LoRA.
2. Train LoRA + linear head on the encoder books: AdamW (`lr_lora=5e-5`, `lr_head=1e-3`, `weight_decay=0.05`), linear warmup/decay, batch size 8, max 2 epochs, fp16 on GPU, gradient clipping 1.0.
3. Early stopping on **validation chunk macro-F1** (`patience=2`); the best state is restored.
4. Embed the SVM-book chunks and the validation chunks with the tuned encoder.
5. For every head setting (`center`, `scale_by_genre`, `l2_normalize`, `C`; 33 by default), fit the SVM on the SVM books and score on `validation`.
6. Save to `runs/<run_key>/`: `encoder_lora.pt`, `heads.joblib`, `rows.json`, `done.json`.

`run_key = <mask_mode>__cs<chunk_size>__<pooling>__<layer_group>`. The per-run seed is derived from `config.seed` and a hash of `run_key`, so it does not depend on grid order.

### 4.3 Resume

`done.json` stores a fingerprint (hash of run params, LoRA/training hyperparameters, SVM settings, book split, document ids and text hash). If it matches, the run is reloaded from disk instead of retrained. Disable with `--no-resume`.

### 4.4 Selection and evaluation

- `fit()`: same ranking `(doc_macro_f1, doc_acc, chunk_acc)` and same per-condition selection as the frozen model. Each condition keeps its `(encoder_lora.pt, SVM head)` pair.
- `evaluate()`: re-embeds the split with the stored LoRA encoder (conditions sharing a run share the embeddings), applies the stored head, writes the same reports as the frozen model.
- Validation drives LoRA's early stopping, so VL scores are optimistic: **compare models on TEST**.

### 4.5 Smoke test

`--smoke` runs a tiny version (3 authors, 2 docs per split/author, first 600 characters, chunk size 128, 1 epoch, 4 head settings). Outputs go to `<output_dir>/smoke/`.

---

## 5. Running

Run from the repository root.

```bash
# Frozen
python encoder_bert_embedding/src/run.py --model frozen --cache-only     # build embedding cache
python encoder_bert_embedding/src/run.py --model frozen --selection      # grid search TR -> VL, save checkpoint
python encoder_bert_embedding/src/run.py --model frozen --assessment     # evaluate checkpoint on TEST
python encoder_bert_embedding/src/run.py --model frozen --refit-on-val   # final models on TR + VL

# Frozen control (SVM only on BertAA's SVM books)
python encoder_bert_embedding/src/run.py --model frozen --frozen-svm-ratio 0.3

# BertAA (LoRA)
python encoder_bert_embedding/src/run.py --model lora --svm-ratio 0.3 --seeds 41 42 43 --selection
python encoder_bert_embedding/src/run.py --model lora --svm-ratio 0.3 --seeds 41 42 43 --assessment
python encoder_bert_embedding/src/run.py --model lora --smoke            # quick sanity check
```

With neither `--selection` nor `--assessment`, both are run in sequence.

| Flag | Model | Meaning |
|---|---|---|
| `--model {frozen,lora}` | both | Model to run (default `frozen`). |
| `--cache-only` | frozen | Only build the embedding cache, then exit. |
| `--selection` | both | Model selection (TR → VL) and checkpoint save. |
| `--assessment` | both | Load checkpoint and evaluate on TEST. |
| `--refit-on-val` | frozen | Final models fitted on `train` + `validation`. |
| `--frozen-svm-ratio R` | frozen | Book-split control (see 3.5). Cannot be combined with `--refit-on-val`. |
| `--svm-ratio R` | lora | Share of training books used for the SVM head (default 0.3). |
| `--seeds S [S ...]` | both | Run everything once per seed in `seed_<s>/`, then aggregate mean/std. |
| `--no-resume` | lora | Ignore encoder runs already on disk. |
| `--smoke` | lora | Tiny test run. |

Notes:
- `--selection` always writes `<output_dir>/checkpoint/`; `--assessment` alone requires it.
- The seed changes the LoRA initialization/shuffling and the book split. The frozen model is deterministic.
- `peft` is required only for `--model lora`.

---

## 6. Outputs

`frozen_outputs/` (frozen), `lora_outputs/` (BertAA). With `--seeds`, each seed writes into `seed_<s>/`.

| File | Content |
|---|---|
| `search_partial.csv` | Grid results, updated while the search runs. |
| `search_results.csv` | Full grid results on VL, ranked. |
| `checkpoint/` | Frozen: `svm_models.joblib`, `best_params.csv`, `search_results.csv`, `meta.json`. LoRA: `models/<condition>/{encoder_lora.pt, svm.joblib}`, `bertaa_meta.json`, `best_params.csv`. |
| `test_results.csv` | One row per condition: parameters + `chunk_acc`, `doc_acc`, `doc_macro_f1`. |
| `test_confusion_<condition>.csv` | Document-level confusion matrix. |
| `test_predictions_<condition>.csv` | `doc_id, true_author, pred_author`. |
| `test_mcnemar.csv` | Exact McNemar (document level) of every condition vs the baseline. |
| `books_split_<mask_mode>.csv` | LoRA only: books per author given to encoder vs SVM head. |
| `runs/<run_key>/` | LoRA only: per-run artifacts (see 4.2). |
| `test_results_by_seed.csv`, `test_results_mean_std.csv` | Written in the parent folder when more than one seed is run. |

Condition names follow `condition_axes`, e.g. `mask_mode-none__center-0__layer_group-last`.

---

## 7. Python API

```python
from encoder_bert_embedding.src.bert_frozen.frozen_bert import FrozenBert, load_config, load_data

config = load_config()                 # optional overrides: masked_root, cache_dir, output_dir, seed, ...
data = load_data(config)               # {mask_mode: DataFrame(doc_id, split, author, genre, text)}

model = FrozenBert(data, config).fit()
model.save("frozen_outputs/checkpoint")
summary = model.evaluate("test")       # writes reports, returns the results DataFrame
preds = model.predict("test")          # {condition: DataFrame(doc_id, true_author, pred_author)}

model = FrozenBert.load("frozen_outputs/checkpoint", data=data, config=config)
```

`BertAA` follows the same interface (`fit`, `predict`, `evaluate`, `save`, `load`), with `LoraConfig` from `bert_lora.config.load_config`.

---

## 8. Configuration

| What | Where |
|---|---|
| Grid, layer groups, condition axes, baseline, SVM solver (`svm_tol`, `svm_max_iter`), `n_jobs`, paths | `bert_frozen/frozen_config.py` (`Config`) |
| Placeholder words, `model_name`, `masked_root`, `seed` | `common/settings.py` (`DataConfig`) and `Config` |
| LoRA (`lora_r`, `lora_alpha`, `lora_dropout`, `lora_target_modules`), training (`train_batch_size`, `epochs`, `patience`, `lr_lora`, `lr_head`, `weight_decay`, `warmup_ratio`), `svm_ratio`, `resume` | `bert_lora/config.py` (`LoraConfig`) |

Edit the grid only in `frozen_config.py`: `LoraConfig` reads it from there, so the two models cannot drift apart.