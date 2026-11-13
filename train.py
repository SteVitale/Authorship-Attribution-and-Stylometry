import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from models import MODEL_REGISTRY, BaseStylometricSVM, build_model

DATASET_PATH = Path("data/processed/dataset_chunks.csv")
RESULTS_DIR = Path("results")


def split_in_genre_dataset(
    genre_df: pd.DataFrame,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    rng = np.random.RandomState(random_state)
    train_parts, val_parts, test_parts = [], [], []
    warnings = []

    for author_id, author_df in genre_df.groupby("target"):
        books = author_df["doc_id"].unique()
        n_books = len(books)

        if n_books >= 3:
            shuffled_books = rng.permutation(books)
            n_test = max(1, round(n_books * test_ratio))
            n_val = max(1, round(n_books * val_ratio))

            if n_test + n_val >= n_books:
                n_test, n_val = 1, 1

            test_books = set(shuffled_books[:n_test])
            val_books = set(shuffled_books[n_test : n_test + n_val])
            train_books = set(shuffled_books[n_test + n_val :])

            train_parts.append(author_df[author_df["doc_id"].isin(train_books)])
            val_parts.append(author_df[author_df["doc_id"].isin(val_books)])
            test_parts.append(author_df[author_df["doc_id"].isin(test_books)])
        else:
            warnings.append(
                f"Autore {author_id}: solo {n_books} libri disponibili -> fallback split su chunk."
            )
            tr, tmp = train_test_split(
                author_df,
                test_size=(val_ratio + test_ratio),
                random_state=random_state,
            )
            va, te = train_test_split(
                tmp,
                test_size=test_ratio / (val_ratio + test_ratio),
                random_state=random_state,
            )
            train_parts.append(tr)
            val_parts.append(va)
            test_parts.append(te)

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        warnings,
    )


def select_best_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    refit_on_train_val: bool = False,
) -> tuple[BaseStylometricSVM, dict, dict, list[tuple[dict, float]]]:
    """
    Esplora la griglia degli iperparametri del modello, seleziona la configurazione
    con la Macro Accuracy più alta sul validation set e restituisce il modello migliore.
    """
    param_grid = MODEL_REGISTRY[model_name].get_param_grid()

    best_score = -1.0
    best_params: dict = {}
    best_model: BaseStylometricSVM | None = None
    best_val_metrics: dict = {}
    history: list[tuple[dict, float]] = []

    for params in param_grid:
        candidate = build_model(model_name, **params)
        candidate.fit(train_df["text"], train_df["target"])
        val_metrics = candidate.evaluate(val_df["text"], val_df["target"])

        score = val_metrics["macro_accuracy"]
        history.append((params, score))

        if score > best_score:
            best_score = score
            best_params = params
            best_model = candidate
            best_val_metrics = val_metrics

    if refit_on_train_val:
        full_train_df = pd.concat([train_df, val_df], ignore_index=True)
        best_model = build_model(model_name, **best_params)
        best_model.fit(full_train_df["text"], full_train_df["target"])

    return best_model, best_params, best_val_metrics, history


def format_eval_block(split_label: str, metrics: dict) -> str:
    return (
        f"--- {split_label} (campioni: {metrics['n_samples']}) ---\n"
        f"MACRO ACCURACY: {metrics['macro_accuracy']:.4f}\n\n"
        f"{metrics['classification_report']}\n"
    )


def format_tuning_history(history: list[tuple[dict, float]], best_params: dict) -> str:
    lines = ["Ricerca iperparametri su Validation (Macro Accuracy):"]
    for params, score in history:
        marker = " <-- BEST" if params == best_params else ""
        lines.append(f"  {params} -> {score:.4f}{marker}")
    return "\n".join(lines) + "\n\n"


def run_cross_genre(df: pd.DataFrame, model_name: str, output_dir: Path) -> None:
    train_df = df[df["genre"] == "fiction"]
    val_df = df[df["genre"] == "nonfiction"]
    test_df = df[df["genre"] == "drama"]

    # refit_on_train_val=False per mantenere il training puro su fiction
    best_model, best_params, val_metrics, history = select_best_model(
        model_name, train_df, val_df, refit_on_train_val=False
    )
    test_metrics = best_model.evaluate(test_df["text"], test_df["target"])

    out_file = output_dir / f"results_{model_name}_cross_genre.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"=== ESPERIMENTO CROSS-GENRE [{model_name.upper()}] ===\n")
        f.write(f"Train: Fiction ({len(train_df)} chunk)\n")
        f.write(f"Migliori iperparametri: {best_params}\n")
        f.write(f"Numero feature estratte: {best_model.get_num_features()}\n\n")
        f.write(format_tuning_history(history, best_params))
        f.write(format_eval_block("Validation (Nonfiction - Best)", val_metrics))
        f.write("=" * 55 + "\n\n")
        f.write(format_eval_block("Test (Drama)", test_metrics))

    print(
        f"[{model_name} | Cross-Genre] Best Params: {best_params} | "
        f"Val Macro Acc: {val_metrics['macro_accuracy']:.4f} | "
        f"Test Macro Acc: {test_metrics['macro_accuracy']:.4f}"
    )


def run_in_genre(df: pd.DataFrame, model_name: str, output_dir: Path) -> None:
    out_file = output_dir / f"results_{model_name}_in_genre.txt"

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(
            f"=== ESPERIMENTO IN-GENRE [{model_name.upper()}] (Split Train / Val / Test per Genere) ===\n\n"
        )

        for genre in ["fiction", "nonfiction", "drama"]:
            genre_df = df[df["genre"] == genre]
            train_df, val_df, test_df, warnings = split_in_genre_dataset(genre_df)

            # refit_on_train_val=True per sfruttare anche il val set prima del test in-genre
            best_model, best_params, val_metrics, history = select_best_model(
                model_name, train_df, val_df, refit_on_train_val=True
            )
            test_metrics = best_model.evaluate(test_df["text"], test_df["target"])

            f.write(f"==================== GENERE: {genre.upper()} ====================\n")
            f.write(
                f"Split chunk -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}\n"
            )
            f.write(f"Migliori iperparametri: {best_params}\n")
            f.write(f"Numero feature estratte: {best_model.get_num_features()}\n")
            if warnings:
                f.write("Note split:\n" + "\n".join(f"  - {w}" for w in warnings) + "\n")
            f.write("\n")
            f.write(format_tuning_history(history, best_params))
            f.write(format_eval_block(f"{genre.capitalize()} - Validation (Best)", val_metrics))
            f.write(format_eval_block(f"{genre.capitalize()} - Test (Refit Train+Val)", test_metrics))
            f.write("\n")

            print(
                f"[{model_name} | In-Genre | {genre.upper()}] Best Params: {best_params} | "
                f"Val Macro Acc: {val_metrics['macro_accuracy']:.4f} | "
                f"Test Macro Acc: {test_metrics['macro_accuracy']:.4f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Training & Tuning Stylometric SVMs")
    parser.add_argument(
        "--model",
        choices=[*MODEL_REGISTRY.keys(), "all"],
        default="all",
        help="Modello stilometrico da addestrare.",
    )
    parser.add_argument(
        "--mode",
        choices=["in_genre", "cross_genre", "all"],
        default="all",
        help="Modalità di esecuzione sperimentale.",
    )
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset non trovato in {DATASET_PATH}. Esegui prima `python dataset.py`."
        )

    df = pd.read_csv(DATASET_PATH).dropna(subset=["text"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models_to_run = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    for model_name in models_to_run:
        print(f"\n>>> Tuning & Training modello: {model_name} <<<")
        if args.mode in ("in_genre", "all"):
            run_in_genre(df, model_name, RESULTS_DIR)
        if args.mode in ("cross_genre", "all"):
            run_cross_genre(df, model_name, RESULTS_DIR)


if __name__ == "__main__":
    main()