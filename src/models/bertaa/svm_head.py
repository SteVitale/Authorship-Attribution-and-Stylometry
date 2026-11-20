import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score # [CHANGED] was f1_score: C is now selected by macro accuracy (balanced accuracy), like train.py of the stylometric models
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler

class SVMHead:
    # [CHANGED] new 'standardize' flag (default False): the research space has no StandardScaler, and with l2_normalize a scaler would partially undo the unit norm. Before, the scaler was always applied.
    # [CHANGED] default C_grid aligned with the research space: [0.01, 0.1, 1]
    def __init__(self, kernel="linear", C_grid=(0.01, 0.1, 1), class_weight="balanced", standardize=False, max_iter=2000, tol=1e-3, seed=42): # [GEMINI] Added tol and aligned max_iter with Config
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
        self.val_score = None # [CHANGED] renamed from val_f1: it now stores the validation macro accuracy
        self.history = []     # [NEW] list of (C, validation macro accuracy), used to build the head-grid table

    def _make(self, C):
        """
        Function to create the classifier. LinearSVC for linear kernels, SVC standard for non linear kernels.
        """
        if self.kernel == "linear":
            return LinearSVC(C=C, class_weight=self.class_weight, dual="auto", # chooses automatically to solve the primal or dual problem
                             tol=self.tol, max_iter=self.max_iter, random_state=self.seed) # [GEMINI] Forwarded tol to LinearSVC
        return SVC(C=C, kernel=self.kernel, gamma="scale", tol=self.tol, max_iter=self.max_iter, class_weight=self.class_weight, decision_function_shape="ovr") # one vs rest formulation

    def _prep(self, X):
        """
        [NEW] Applies the scaler only when standardize=True, otherwise returns X untouched.
        """
        return self.scaler.transform(X) if self.scaler is not None else X

    def fit(self, X, y, X_val=None, y_val=None):
        """
        Function to train the SVM.
        """
        self.scaler = StandardScaler().fit(X) if self.standardize else None # [CHANGED] scaler is optional now
        X_scaled = self._prep(X)
        self.history = []
        if X_val is None:
            self.best_C = self.C_grid[len(self.C_grid) // 2] # in case no validation set is present, use the C in the middle of the grid
            self.clf = self._make(self.best_C).fit(X_scaled, y)
            return self
        X_valid_scaled = self._prep(X_val)
        best = (-1.0, None, None) # (macro accuracy, C value, classifier) triple
        for C in self.C_grid:
            clf = self._make(C).fit(X_scaled, y)
            score = balanced_accuracy_score(y_val, clf.predict(X_valid_scaled)) # [CHANGED] macro accuracy instead of macro-F1
            self.history.append((C, score)) # [NEW]
            print(f"[VALIDATION] [SVM] C={C:<8} val macro-acc = {score:.4f}")
            if score > best[0]:
                best = (score, C, clf) # in case of better macro accuracy, update the best triple
        self.val_score, self.best_C, self.clf = best
        return self

    def decision_function(self, X):
        return self.clf.decision_function(self._prep(X)) # [CHANGED] uses _prep

    def predict(self, X):
        return self.clf.predict(self._prep(X)) # [CHANGED] uses _prep

    def save(self, path):
        joblib.dump({
            "scaler": self.scaler,
            "clf": self.clf,
            "best_C": self.best_C,
            "val_score": self.val_score, # [CHANGED] was val_f1
            "history": self.history,     # [NEW]
            "standardize": self.standardize, # [NEW]
            "kernel": self.kernel,
            "C_grid": self.C_grid,
            "tol": self.tol,
            "max_iter": self.max_iter,
            "seed": self.seed,
        }, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        obj = cls(
            kernel=d["kernel"],
            C_grid=d.get("C_grid", (0.01, 0.1, 1)),
            standardize=d["standardize"], # [CHANGED] restores the standardize flag
            max_iter=d.get("max_iter", 2000),
            tol=d.get("tol", 1e-3),
            seed=d.get("seed", 42),
        )
        obj.scaler, obj.clf = d["scaler"], d["clf"]
        obj.best_C, obj.val_score = d["best_C"], d["val_score"] # [CHANGED] val_f1 -> val_score
        obj.history = d["history"] # [NEW]
        return obj