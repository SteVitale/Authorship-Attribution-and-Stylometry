# BertAA: fine-tuned encoder + SVM for authorship attribution

BertAA is a two-stage model. A transformer encoder is fine-tuned with LoRA to separate authors, then its embeddings are used to train an SVM that makes the final prediction.

## Structure

```
src/models/
├── base.py              # AuthorshipModel interface: fit / predict_scores / save / load
└── bertaa/
    ├── encoder.py       # LoRA-adapted transformer + pooling + linear head
    ├── svm_head.py      # scaler + SVM, C selected on validation
    └── pipeline.py      # BertAAPipeline: the black box used by the scripts
```

## How it works

**Stage 1: encoder fine-tuning** (`encoder.py`, `pipeline.py`)
- A pretrained encoder (`roberta-base` by default) is truncated after `output_layer` (default 9) and only that layer's output is used.
- Pretrained weights are frozen. LoRA adapters (rank 8, on query and value) and a linear head are trained with cross-entropy.
- Chunk embeddings are the mean over non-padding tokens (`cls` pooling is also available).
- Early stopping on the validation macro-F1. The best LoRA and head weights are restored.

**Stage 2: SVM** (`svm_head.py`)
- The linear head is discarded. Embeddings are extracted with the fine-tuned encoder in `eval()` mode.
- A `StandardScaler` is fitted on the SVM training embeddings only, then a (linear by default) SVM is trained.
- `C` is chosen on the validation set by macro-F1.

The SVM is not differentiable, so it cannot be trained jointly with the encoder. This is why the two stages are separate.

## Leakage control

- Splits are made by book and by genre (train: fiction, validation: nonfiction, test: verse and drama). All chunks of a book stay in the same split.
- A `subsplit` column separates the fiction books used to fine-tune the encoder (`encoder`) from those used to train the SVM (`svm`). This avoids training the SVM on embeddings of text the encoder has already memorised.
- The scaler is fitted on training data only.

## Interface

```python
model = BertAAPipeline(cfg)
model.fit(train_df, val_df)            # train_df: book_id, author, text, subsplit
scores = model.predict_scores(df)      # [n_chunks, n_authors], same row order as df
model.save("outputs/bertaa/run1")
model = BertAAPipeline.load("outputs/bertaa/run1")
```

The model works at chunk level and returns scores. Aggregation to book level and metrics live outside the model, so they are identical for all models.

## Configuration

```yaml
max_length: 256
encoder:
  model_name: roberta-base
  pooling: mean            # mean | cls
  output_layer: 9          # 1..12, 12 = full model
  lora_r: 8
  lora_alpha: 16
  lora_dropout: 0.1
train:
  batch_size: 16
  epochs: 5
  patience: 2
  lr_lora: 2.0e-4
  lr_head: 1.0e-3
  weight_decay: 0.01
svm:
  kernel: linear
  C_grid: [0.01, 0.1, 1, 10, 100]
```

## Saved artifacts

`encoder.pt` (LoRA and head weights), `svm.joblib` (scaler and SVM), `meta.json` (config and author-to-id map). Loading rebuilds the encoder from the config and restores the trained weights.