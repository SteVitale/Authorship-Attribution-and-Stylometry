import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler

class SVMHead:
    def __init__(self, kernel="linear", C_grid=(0.01, 0.1, 1, 10, 100), class_weight="balanced", max_iter=10000, seed=42):
        self.kernel = kernel
        self.C_grid = list(C_grid)
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.seed = seed
        self.scaler = None
        self.clf = None
        self.best_C = None
        self.val_f1 = None

    def _make(self, C):
        """
        Function to create the classifier. LinearSVC for linear kernels, SVC standard for non linear kernels.
        """
        if self.kernel == "linear":
            return LinearSVC(C=C, class_weight=self.class_weight, dual="auto", max_iter=self.max_iter, random_state=self.seed)
        return SVC(C=C, kernel=self.kernel, gamma="scale", class_weight=self.class_weight, decision_function_shape="ovr")

    def fit(self, X, y, X_val=None, y_val=None):
        """
        Function to train the SVM.
        """
        self.scaler = StandardScaler().fit(X)
        X_scaled = self.scaler.transform(X)
        if X_val is None:
            self.best_C = self.C_grid[len(self.C_grid) // 2] # in case no validation set is present, use the C in the middle of the grid
            self.clf = self._make(self.best_C).fit(X_scaled, y)
            return self
        X_valid_scaled = self.scaler.transform(X_val)
        best = (-1.0, None, None) # (macro-f1, C value, classifier) triple
        for C in self.C_grid:
            clf = self._make(C).fit(X_scaled, y)
            f1 = f1_score(y_val, clf.predict(X_valid_scaled), average="macro")
            print(f"[VALIDATION] [SVM] C={C:<8} val macro-F1 = {f1:.4f}")
            if f1 > best[0]:
                best = (f1, C, clf) # in case of better macro-f1, update the best triple
        self.val_f1, self.best_C, self.clf = best
        return self

    def decision_function(self, X):
        return self.clf.decision_function(self.scaler.transform(X))

    def predict(self, X):
        return self.clf.predict(self.scaler.transform(X))

    def save(self, path):
        joblib.dump({
            "scaler": self.scaler,
            "clf": self.clf,
            "best_C": self.best_C,
            "val_f1": self.val_f1,
            "kernel": self.kernel
        }, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        obj = cls(kernel=d["kernel"])
        obj.scaler, obj.clf = d["scaler"], d["clf"]
        obj.best_C, obj.val_f1 = d["best_C"], d["val_f1"]
        return obj