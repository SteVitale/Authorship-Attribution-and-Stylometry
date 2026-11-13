from __future__ import annotations
from pathlib import Path
import joblib
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC


class BaseStylometricSVM:
    """Classe base per i classificatori stilometrici lineari."""

    name: str = "base_svm"

    def __init__(self):
        self.pipeline: Pipeline | None = None

    @classmethod
    def get_param_grid(cls) -> list[dict]:
        return [{}]

    def fit(self, X, y) -> "BaseStylometricSVM":
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def evaluate(self, X, y_true) -> dict:
        y_pred = self.predict(X)
        macro_acc = balanced_accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, zero_division=0)
        return {
            "macro_accuracy": macro_acc,
            "classification_report": report,
            "n_samples": len(X),
        }

    def get_num_features(self) -> int:
        vectorizer = self.pipeline.named_steps["vectorizer"]
        if hasattr(vectorizer, "vocabulary_"):
            return len(vectorizer.vocabulary_)
        return len(vectorizer.get_feature_names_out())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BaseStylometricSVM":
        return joblib.load(path)


class FunctionWordsSVM(BaseStylometricSVM):
    """SVM lineare su frequenze relative (norma L1) delle function words di spaCy."""

    name: str = "function_words"

    def __init__(
        self,
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        random_state: int = 42,
    ):
        super().__init__()
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state

        nlp = spacy.blank("en")
        self.function_words = sorted(nlp.Defaults.stop_words)

        self.pipeline = Pipeline(
            [
                (
                    "vectorizer",
                    CountVectorizer(vocabulary=self.function_words, lowercase=True),
                ),
                ("normalizer", Normalizer(norm="l1")),
                (
                    "svm",
                    LinearSVC(
                        C=self.C,
                        class_weight=self.class_weight,
                        random_state=self.random_state,
                        max_iter=5000,
                        dual="auto",
                    ),
                ),
            ]
        )

    @classmethod
    def get_param_grid(cls) -> list[dict]:
        return [
            {"C": c, "class_weight": cw}
            for c in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
            for cw in ["balanced", None]
        ]


class CharNgramSVM(BaseStylometricSVM):
    """SVM lineare su TF-IDF (sublinear + L2) di character 3-gram."""

    name: str = "char_3gram"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (3, 3),
        lowercase: bool = False,
        min_df: int = 5,
        sublinear_tf: bool = True,
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        random_state: int = 42,
    ):
        super().__init__()
        self.ngram_range = ngram_range
        self.lowercase = lowercase
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state

        self.pipeline = Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=self.ngram_range,
                        lowercase=self.lowercase,
                        min_df=self.min_df,
                        sublinear_tf=self.sublinear_tf,
                    ),
                ),
                (
                    "svm",
                    LinearSVC(
                        C=self.C,
                        class_weight=self.class_weight,
                        random_state=self.random_state,
                        max_iter=5000,
                        dual="auto",
                    ),
                ),
            ]
        )

    @classmethod
    def get_param_grid(cls) -> list[dict]:
        return [
            {"C": c, "min_df": min_df}
            for c in [0.1, 0.5, 1.0, 5.0]
            for min_df in [3, 5, 10]
        ]


MODEL_REGISTRY: dict[str, type[BaseStylometricSVM]] = {
    "function_words": FunctionWordsSVM,
    "char_3gram": CharNgramSVM,
}


def build_model(model_name: str, **kwargs) -> BaseStylometricSVM:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Modello '{model_name}' non supportato. Scelte valide: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name](**kwargs)