"""Author name <-> integer id mapping."""
import json


class AuthorLabels:
    """Maps author names to integer ids and back."""

    def __init__(self, authors=None):
        self.author2id = {}
        if authors is not None:
            # Sorted, so ids are always the same
            self.author2id = {a: i for i, a in enumerate(sorted(set(authors)))}

    @property
    def num_classes(self) -> int:
        return len(self.author2id)

    @property
    def names(self) -> list:
        return [a for a, _ in sorted(self.author2id.items(), key=lambda x: x[1])]

    def encode(self, authors) -> list:
        return [self.author2id[a] for a in authors]

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.author2id, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AuthorLabels":
        obj = cls()
        with open(path) as f:
            obj.author2id = json.load(f)
        return obj
