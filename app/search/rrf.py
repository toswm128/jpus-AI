"""Reciprocal Rank Fusion: merge rank lists without comparing raw scores."""


def rrf_merge(*ranked_lists: list[int], rank_constant: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ids in ranked_lists:
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank_constant + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
