"""CrossEncoder final ranking of already selected candidate documents."""

from sentence_transformers import CrossEncoder


class RerankerService:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[tuple[int, str]], top_k: int) -> list[dict]:
        if not candidates:
            return []
        pairs = [[query, content] for _, content in candidates]
        scores = self.model.predict(pairs)
        results = sorted(
            zip(candidates, scores), key=lambda entry: float(entry[1]), reverse=True
        )
        return [
            {"id": doc_id, "content": content, "score": float(score)}
            for (doc_id, content), score in results[:top_k]
        ]
