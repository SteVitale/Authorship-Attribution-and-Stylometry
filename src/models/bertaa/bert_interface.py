import numpy as np

class BertModel:
    # to check: tokenizer is useful?
    def __init__(self, config):
        pass

    def fit(self, train_df, val_df) -> None:
        pass

    def predict(self, test_df) -> tuple:
        pass

    def evaluate(self, test_df) -> dict:
        # chunk_accuracy, doc_accuracy, macro_f1
        pass

    def save(self, path) -> None:
        pass

    @classmethod
    def load(self, path) -> None:
        pass