"""Smoke test per BertAAPipeline tramite l'interfaccia BertModel[cite: 47, 55, 61]."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.bertaa.bert_interface import BertModel #[cite: 47]
from src.models.bertaa.berta_config import BertAAConfig #[cite: 60]
from src.models.bertaa.pipeline import BertAAPipeline #[cite: 61]


def _make_dummy_df(n_rows: int, seed: int = 42, subsplit: str = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    _ = rng.random(1)
    authors = [101, 202, 303]
    genres = ["fiction", "history"]
    rows = []
    for i in range(n_rows):
        author = authors[i % len(authors)]
        doc_id = f"doc_{author}_{i // 2}"
        genre = genres[i % len(genres)]
        row = {
            "text": f"Sample text chunk {i} written by author {author} about {genre}.",
            "target": author,
            "doc_id": doc_id,
            "genre": genre,
        }
        if subsplit is not None:
            row["subsplit"] = subsplit
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cfg = BertAAConfig(
        chunk_size=32,
        train_batch_size=2,
        embed_batch_size=4,
        epochs=1,
        patience=1,
        grid={
            "mask_mode": ["none"],
            "chunk_size": [32],
            "pooling": ["mean"],
            "layer_group": ["last"],
            "center": [False, True],
            "scale_by_genre": [False],
            "l2_normalize": [False, True],
            "C": [0.1, 1.0],
        },
        seed=42,
    )

    model: BertModel = BertAAPipeline(cfg)
    assert isinstance(model, BertModel), "BertAAPipeline deve implementare BertModel"

    train_enc = _make_dummy_df(6, seed=1, subsplit="encoder")
    train_svm = _make_dummy_df(6, seed=2, subsplit="svm")
    train_df = pd.concat([train_enc, train_svm], ignore_index=True)
    val_df = _make_dummy_df(6, seed=3)
    test_df = _make_dummy_df(6, seed=4)

    print("[SMOKE] 1/4 fit(train_df, val_df)...")
    model.fit(train_df, val_df)

    print("[SMOKE] 2/4 predict(test_df)...")
    preds, scores = model.predict(test_df)
    assert len(preds) == len(test_df), f"Attese {len(test_df)} predizioni, ottenute {len(preds)}"
    assert scores.shape[0] == len(test_df), f"Attese {len(test_df)} righe di score, ottenuto {scores.shape}"

    print("[SMOKE] 3/4 evaluate(test_df)...")
    metrics = model.evaluate(test_df)
    for key in ("chunk_accuracy", "doc_accuracy", "macro_f1"):
        assert key in metrics, f"Chiave mancante in evaluate(): {key}"
    assert metrics["doc_accuracy"] is not None, "doc_accuracy dovrebbe essere calcolata quando doc_id e' presente"

    save_dir = REPO_ROOT / "outputs" / "smoke_bertaa_model"
    print(f"[SMOKE] 4/4 save({save_dir}) & BertModel.load(...)...")
    model.save(save_dir)
    loaded = BertAAPipeline.load(save_dir)
    loaded_preds, loaded_scores = loaded.predict(test_df)
    np.testing.assert_array_equal(preds, loaded_preds)
    np.testing.assert_allclose(scores, loaded_scores, rtol=1e-4, atol=1e-4)

    print("[SMOKE] OK! Tutti i controlli dell'interfaccia BertModel sono passati.")
    print("Metrics:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items() if k != "classification_report"})


if __name__ == "__main__":
    main()