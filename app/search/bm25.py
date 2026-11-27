"""BM25 index over original document text. Position maps back to real post IDs."""

import numpy as np
from rank_bm25 import BM25Okapi

from app.search.tokenizer import KoreanTokenizer


class BM25Index:
    def __init__(self, documents: dict[int, str], tokenizer: KoreanTokenizer):
        self.tokenizer = tokenizer
        self.doc_ids = sorted(documents)
        self.tokens = [tokenizer.tokenize(documents[doc_id]) for doc_id in self.doc_ids]
        # BM25Okapi fails when given an empty corpus or only empty token lists.
        self.index = BM25Okapi(self.tokens) if any(self.tokens) else None

    def search(self, query: str, count: int) -> list[int]:
        if self.index is None or count <= 0:
            return []
        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []
        scores = self.index.get_scores(query_tokens)  # numpy.ndarray, one score per row
        terms = set(query_tokens)
        # For very small corpora, BM25 can produce non-positive scores even on matches.
        # Exclude unrelated documents using lexical overlap, not a score > 0 check.
        rows = [i for i, tokens in enumerate(self.tokens) if terms.intersection(tokens)]
        rows.sort(key=lambda i: float(scores[i]), reverse=True)
        return [self.doc_ids[i] for i in rows[:count]]
