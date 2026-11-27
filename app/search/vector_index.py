"""USearch cosine ANN with real post IDs as keys."""

import numpy as np
from usearch.index import Index


class VectorIndex:
    def __init__(self, vectors: dict[int, np.ndarray], dimension: int):
        self.index = Index(ndim=dimension, metric="cos")
        self.size = len(vectors)
        if vectors:
            keys = sorted(vectors)
            matrix = np.stack([vectors[key] for key in keys]).astype(np.float32)
            self.index.add(np.asarray(keys, dtype=np.uint64), matrix)

    def search(self, query_vector: np.ndarray, count: int) -> list[int]:
        if self.size == 0 or count <= 0:
            return []
        matches = self.index.search(query_vector, count=min(count, self.size))
        return [int(match.key) for match in matches]
