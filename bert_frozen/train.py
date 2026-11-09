"""Entry point of the Lab (Early Victorian VL) & Exam (Late Victorian TS) pipeline."""
import argparse
import json
import os

import pandas as pd
import torch

from common.config import Config
from common.utils import get_device, set_seed
from preprocessing.labels import AuthorLabels
from preprocessing.loading import DocInfo, center_by_genre, read_documents, select_chunks
from preprocessing.splits import make_lab_folds, make_phase_experiments
from training.ensemble import predict_ensemble, train_ensemble
from training.extract import build_embeddings, corpus_fingerprint, load_embeddings
from training.metrics import (aggregate_by_doc, bootstrap_ci, confusion,
                              evaluate_predictions, full_report)
from training.search import run_search


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def parse_args():
    parser = argparse.ArgumentParser(description="Frozen BERT + MLP (Lab Early -> Exam Late)")
    parser.add_argument(
        "--phase",
        choices=["lab", "exam"],
        default=None,
        help="Override cfg.phase: 'lab' (Early Victorian VL) or 'exam' (Late Victorian TS).",
    )
    parser.add_argument(
        "--mask-content",
        action="store_true",
        help="Enable content masking (proper nouns & digits -> [MASK]).",
    )
    parser.add_argument(
        "--force-search",
        action="store_true",
        help="In 'lab' phase, re-run hyperparameter search even if best_params.json exists.",
    )
    parser.add_argument("--layers", type=int, nargs="+", help="hidden layers to average, e.g. --layers 6 7 8 9")
    parser.add_argument("--no-center", action="store_true", help="ablation: no per-genre centering")
    parser.add_argument("--scale-genre", action="store_true", help="ablation: per-genre centering AND scaling (z-score)")
    parser.add_argument("--force-exam", action="store_true",
                        help="re-run the exam even if results already exist (declare it in the report)")
    parser.add_argument(
        "--generate-cache",
        action="store_true",
        help="Only extract and cache BERT embeddings for the active phase, then exit.",
    )
    return parser.parse_args()


def evaluate_direction(cfg, name, role, train_docs, eval_docs, best, docs,
                       embeddings, info, labels, device, base_out_dir):
    """Train ensemble on 100% source genre for fixed `best['epochs']` and evaluate on target genre."""
    print(f"\n================ [{role}] {name} (epochs={best['epochs']}) ================")
    out_dir = os.path.join(base_out_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    ids = docs[cfg.doc_col].astype(str)
    save_json(
        {
            "role": role,
            "train_docs": ids.iloc[train_docs].tolist(),
            "eval_docs": ids.iloc[eval_docs].tolist(),
        },
        os.path.join(out_dir, "splits.json"),
    )
    save_json(cfg.to_dict(), os.path.join(out_dir, "config.json"))

    x, chunk_doc = embeddings[best["chunk_size"]]
    x_tr, y_tr, g_tr, _ = select_chunks(x, chunk_doc, info, train_docs)
    models = train_ensemble(best, cfg, x_tr, y_tr, g_tr, info, device)

    x_ev, _, _, d_ev = select_chunks(x, chunk_doc, info, eval_docs)
    probs = predict_ensemble(models, x_ev)
    metrics = evaluate_predictions(probs, d_ev, info.labels)
    doc_true, doc_pred = aggregate_by_doc(probs, d_ev, info.labels)
    ci = bootstrap_ci(doc_true, doc_pred, cfg.n_bootstrap)

    print(f"{role} RESULT | doc_macro_f1: {metrics['doc_macro_f1']:.4f} "
          f"(95% CI: [{ci['doc_macro_f1']['low']:.4f}, {ci['doc_macro_f1']['high']:.4f}]) | "
          f"doc_accuracy: {metrics['doc_accuracy']:.4f}")

    result = {
        "phase": cfg.phase,
        "role": role,
        "condition": cfg.condition_tag,
        "best_params_used": best,
        "metrics": metrics,
        "bootstrap_ci": ci,
        "per_author": full_report(doc_true, doc_pred, labels.names),
        "confusion_matrix": {
            "authors": labels.names,
            "rows_true_cols_pred": confusion(doc_true, doc_pred, labels.num_classes),
        },
    }
    fname = "val_metrics.json" if role.startswith("VL") else "test_metrics.json"
    save_json(result, os.path.join(out_dir, fname))
    torch.save([m.model.state_dict() for m in models], os.path.join(out_dir, "ensemble.pt"))
    return {
        "experiment": name,
        "role": role,
        "condition": cfg.condition_tag,
        "epochs": best["epochs"],
        "doc_accuracy": metrics["doc_accuracy"],
        "doc_macro_f1": metrics["doc_macro_f1"],
        "f1_ci_low": ci["doc_macro_f1"]["low"],
        "f1_ci_high": ci["doc_macro_f1"]["high"],
    }


def main():
    args = parse_args()
    cfg = Config()
    if args.phase is not None:
        cfg.phase = args.phase
    if args.mask_content:
        cfg.mask_content = True
    if args.layers:
        cfg.layers = tuple(args.layers)
    if args.no_center:
        cfg.center_by_genre = False
    if args.scale_genre:
        cfg.scale_by_genre = True

    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Phase : {cfg.phase.upper()} | Corpus: {cfg.data_dir} | Condition: {cfg.condition_tag.upper()} | Output: {cfg.output_dir}/{cfg.run_tag}")

    cond_out_dir = os.path.join(cfg.output_dir, cfg.run_tag)
    os.makedirs(cond_out_dir, exist_ok=True)

    docs = read_documents(cfg)
    labels = AuthorLabels(docs[cfg.label_col])
    labels.save(os.path.join(cond_out_dir, f"labels_{cfg.phase}.json"))

    genre_ids = {g: i for i, g in enumerate(sorted(docs[cfg.genre_col].unique()))}
    info = DocInfo(
        labels=torch.tensor(labels.encode(docs[cfg.label_col])),
        genres=torch.tensor([genre_ids[g] for g in docs[cfg.genre_col]]),
        num_classes=labels.num_classes,
        n_genres=len(genre_ids),
    )
    print(f"\n{len(docs)} documents, {labels.num_classes} authors, genres: {list(genre_ids)}")
    print("\nDocuments per author x genre:")
    print(pd.crosstab(docs[cfg.label_col], docs[cfg.genre_col]))

    fp = corpus_fingerprint(cfg, docs)

    # Path where the Lab saves (and the Exam reads) the chosen hyperparameters & optimal epochs
    lab_search_dir = os.path.join(cond_out_dir, "lab_search")
    best_params_path = os.path.join(lab_search_dir, "best_params.json")

    if cfg.phase == "lab":
        # In Lab we need all candidate chunk sizes in the search space
        build_embeddings(cfg, docs, device, fp, chunk_sizes=cfg.search_space["chunk_size"])
        if args.generate_cache:
            print("\n[--generate-cache] Lab embeddings generated and cached. Exiting.")
            return

        embeddings = {}
        for cs in cfg.search_space["chunk_size"]:
            x, chunk_doc = load_embeddings(cfg, cs, fp)
            if cfg.center_by_genre:
                x = center_by_genre(x, chunk_doc, info.genres, cfg.scale_by_genre)
            embeddings[cs] = (x, chunk_doc)

        os.makedirs(lab_search_dir, exist_ok=True)
        save_json(cfg.to_dict(), os.path.join(lab_search_dir, "config.json"))

        if os.path.exists(best_params_path) and not args.force_search:
            with open(best_params_path) as f:
                best = json.load(f)
            print(f"\n[LAB] Loaded existing best_params from {best_params_path}: {best}")
        else:
            lab_folds = make_lab_folds(docs, cfg.genre_col, info.labels.numpy())
            print("\n[LAB] Running Coarse-to-Fine search on Early Victorian (2 directions: F->NF and NF->F)...")
            best, _ = run_search(cfg, embeddings, info, lab_folds, device, lab_search_dir)
            print(f"\n[LAB] Best configuration (with mean optimal epochs across directions): {best}")
            save_json(best, best_params_path)

    elif cfg.phase == "exam":
        if not args.generate_cache and not os.path.exists(best_params_path):
            raise FileNotFoundError(
                f"Cannot run Exam ('late') before Lab ('early')! "
                f"Missing {best_params_path}. Run `python train.py --phase lab` first."
            )
        if args.generate_cache:
            build_embeddings(cfg, docs, device, fp, chunk_sizes=cfg.search_space["chunk_size"])
            print("\n[--generate-cache] Exam embeddings generated and cached. Exiting.")
            return

        with open(os.path.join(lab_search_dir, "config.json")) as f:
            lab_cfg = json.load(f)
        now = json.loads(json.dumps(cfg.to_dict()))
        for key in ("model_name", "pooling", "layers", "center_by_genre", "scale_by_genre", "mask_content", "max_docs_per_genre",
                    "clean_text", "remove_author_name", "use_sample_weights"):
            if lab_cfg.get(key) != now[key]:
                raise ValueError(f"Exam config differs from the Lab one: {key} = {now[key]} (lab: {lab_cfg.get(key)})")

        with open(best_params_path) as f:
            best = json.load(f)
        print(f"\n[EXAM] Using frozen hyperparameters & epochs from Lab ({best_params_path}):\n  {best}")

        # In Exam we only need to embed/load the single winning chunk_size!
        winning_cs = int(best["chunk_size"])
        build_embeddings(cfg, docs, device, fp, chunk_sizes=[winning_cs])
        x, chunk_doc = load_embeddings(cfg, winning_cs, fp)
        if cfg.center_by_genre:
            x = center_by_genre(x, chunk_doc, info.genres, cfg.scale_by_genre)
        embeddings = {winning_cs: (x, chunk_doc)}
    else:
        raise ValueError("cfg.phase must be 'lab' or 'exam'")

    # Evaluate each direction for the active phase
    experiments = make_phase_experiments(cfg, docs, info.labels)
    if cfg.phase == "exam" and not args.force_exam:
        done = [n for n, _, _, _ in experiments
                if os.path.exists(os.path.join(cond_out_dir, n, "test_metrics.json"))]
        if done:
            raise SystemExit(f"Exam already run: {done}. The exam is run ONCE (--force-exam to override).")
    summary_rows = []
    for name, role, train_docs, eval_docs in experiments:
        row = evaluate_direction(
            cfg, name, role, train_docs, eval_docs, best, docs,
            embeddings, info, labels, device, cond_out_dir,
        )
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 88)
    print(f" SUMMARY — PHASE: {cfg.phase.upper()} | CONDITION: {cfg.condition_tag.upper()}")
    print("=" * 88)
    print(summary_df.to_string(index=False))
    print("=" * 88)
    summary_df.to_csv(os.path.join(cond_out_dir, f"summary_{cfg.phase}.csv"), index=False)


if __name__ == "__main__":
    main()