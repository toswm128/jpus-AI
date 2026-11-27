"""SentenceTransformer embedding model; initialized once at server startup."""

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        dimension = self.model.get_sentence_embedding_dimension()
        if not dimension:
            raise RuntimeError("Embedding model dimension is unavailable")
        self.dimension = int(dimension)

    def embed_document(self, text: str) -> np.ndarray:
        return self.model.encode(
            "passage: " + text, normalize_embeddings=True
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            "query: " + text, normalize_embeddings=True
        ).astype(np.float32)
