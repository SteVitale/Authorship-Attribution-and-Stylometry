"""SVM classification head on top of LoRA-adapted encoder embeddings."""
import joblib
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


class SVMHead:
    def __init__(
        self,
        kernel: str = "linear",
        C_grid=(0.01, 0.1, 1.0),
        class_weight="balanced",
        standardize: bool = False,
        max_iter: int = 2000,
        tol: float = 1e-3,
        seed: int = 42,
    ):
        self.kernel = kernel
        self.C_grid = list(C_grid)
        self.class_weight = class_weight
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.scaler = None
        self.clf = None
        self.best_C = None
        self.val_score = None
        self.history = []

    def _make(self, C: float):
        if self.kernel == "linear":
            return LinearSVC(
                C=C,
                class_weight=self.class_weight,
                dual="auto",
                tol=self.tol,
                max_iter=self.max_iter,
                random_state=self.seed,
            )
        return SVC(
            C=C,
            kernel=self.kernel,
            gamma="scale",
            tol=self.tol,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            decision_function_shape="ovr",
        )

    def _prep(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X

    def fit(self, X, y, X_val=None, y_val=None):
        self.scaler = StandardScaler().fit(X) if self.standardize else None
        X_train = self._prep(X)
        self.history = []

        if X_val is None or y_val is None or len(y_val) == 0:
            self.best_C = self.C_grid[len(self.C_grid) // 2]
            self.clf = self._make(self.best_C).fit(X_train, y)
            self.val_score = None
            return self

        X_valid = self._prep(X_val)
        best = (-1.0, None, None)
        for C in self.C_grid:
            clf = self._make(C).fit(X_train, y)
            score = float(balanced_accuracy_score(y_val, clf.predict(X_valid)))
            self.history.append((C, score))
            if score > best[0]:
                best = (score, C, clf)
        self.val_score, self.best_C, self.clf = best
        return self

    def decision_function(self, X):
        return self.clf.decision_function(self._prep(X))

    def predict(self, X):
        return self.clf.predict(self._prep(X))

    def save(self, path) -> None:
        joblib.dump(
            {
                "scaler": self.scaler,
                "clf": self.clf,
                "best_C": self.best_C,
                "val_score": self.val_score,
                "history": self.history,
                "standardize": self.standardize,
                "kernel": self.kernel,
                "C_grid": self.C_grid,
                "tol": self.tol,
                "max_iter": self.max_iter,
                "seed": self.seed,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        obj = cls(
            kernel=d["kernel"],
            C_grid=d.get("C_grid", (0.01, 0.1, 1.0)),
            class_weight=d.get("class_weight", "balanced"),
            standardize=d["standardize"],
            max_iter=d.get("max_iter", 2000),
            tol=d.get("tol", 1e-3),
            seed=d.get("seed", 42),
        )
        obj.scaler = d["scaler"]
        obj.clf = d["clf"]
        obj.best_C = d["best_C"]
        obj.val_score = d["val_score"]
        obj.history = d["history"]
        return obj
