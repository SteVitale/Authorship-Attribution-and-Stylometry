import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report
from models import FunctionWordsSVM

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
GENRES = ["fiction", "nonfiction", "drama"]


def load_test_split(csv_path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(csv_path).dropna(subset=["text", "target"])
    return df["text"], df["target"].astype(int)


def test_cross_genre() -> None:
    """Path 1: Valutazione Cross-Genre (modello addestrato su Fiction, testato su Drama)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "cross_genre_fw_svm.joblib"
    test_csv = PROCESSED_DIR / "cross_genre" / "test.csv"
    out_file = RESULTS_DIR / "results_cross_genre.txt"

    model = FunctionWordsSVM.load(model_path)
    X_test, y_test = load_test_split(test_csv)

    y_pred = model.predict(X_test)
    macro_acc = balanced_accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== TEST PATH: CROSS-GENRE (Train: Fiction -> Test: Drama) ===\n\n")
        f.write(f"Campioni di test (Drama): {len(X_test)}\n")
        f.write(f"MACRO ACCURACY (Balanced Accuracy): {macro_acc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n")

    print(f"[CROSS-GENRE] Test Macro Accuracy: {macro_acc:.4f} -> salvato in {out_file}")


def test_in_genre() -> None:
    """Path 2: Valutazione In-Genre (modello train/val/test sul medesimo genere)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "results_in_genre.txt"
    genre_accuracies = []

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("=== TEST PATH: IN-GENRE (Train/Val/Test sullo stesso genere) ===\n\n")

        for genre in GENRES:
            model_path = MODELS_DIR / f"in_genre_{genre}_fw_svm.joblib"
            test_csv = PROCESSED_DIR / "in_genre" / genre / "test.csv"

            if not model_path.exists() or not test_csv.exists():
                f.write(f"--- Genere: {genre.upper()} ---\nModello o test set non trovati.\n\n")
                continue

            model = FunctionWordsSVM.load(model_path)
            X_test, y_test = load_test_split(test_csv)

            if len(X_test) == 0:
                f.write(f"--- Genere: {genre.upper()} ---\nNessun campione di test.\n\n")
                continue

            y_pred = model.predict(X_test)
            macro_acc = balanced_accuracy_score(y_test, y_pred)
            genre_accuracies.append(macro_acc)
            report = classification_report(y_test, y_pred, zero_division=0)

            f.write(f"--- Genere: {genre.upper()} ---\n")
            f.write(f"Campioni di test: {len(X_test)}\n")
            f.write(f"MACRO ACCURACY (Balanced Accuracy): {macro_acc:.4f}\n\n")
            f.write("Classification Report:\n")
            f.write(report)
            f.write("\n" + "=" * 55 + "\n\n")

            print(f"[IN-GENRE | {genre:10s}] Test Macro Accuracy: {macro_acc:.4f}")

        if genre_accuracies:
            mean_acc = float(np.mean(genre_accuracies))
            f.write(f"MEDIA MACRO ACCURACY IN-GENRE (su {len(genre_accuracies)} generi): {mean_acc:.4f}\n")
            print(f"[IN-GENRE | MEDIA     ] Test Macro Accuracy: {mean_acc:.4f} -> salvato in {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Testing FunctionWordsSVM")
    parser.add_argument(
        "--mode",
        choices=["cross_genre", "in_genre", "all"],
        default="all",
        help="Path di testing da eseguire: 'cross_genre', 'in_genre' oppure 'all'.",
    )
    args = parser.parse_args()

    if args.mode in ("cross_genre", "all"):
        test_cross_genre()
    if args.mode in ("in_genre", "all"):
        test_in_genre()