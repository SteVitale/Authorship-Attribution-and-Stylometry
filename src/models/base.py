from abc import ABC, abstractmethod

class AuthorshipModel(ABC):
    """
    Common interface for authorship attribution models.
    """

    @abstractmethod
    def fit(self, train_df, val_df): ...

    @abstractmethod
    def predict_scores(self, df): ...

    @abstractmethod
    def save(self, path): ...
    
    @classmethod
    @abstractmethod
    def load(cls, path): ...