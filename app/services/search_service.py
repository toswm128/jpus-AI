"""Hybrid search orchestration: rewrite -> ANN/BM25 -> RRF -> reranker."""

from app.search.rrf import rrf_merge
from app.services.embedding import EmbeddingService
from app.services.indexing_service import IndexingService
from app.services.query_rewriter import QueryRewriter
from app.services.reranker import RerankerService


class SearchService:
    def __init__(
        self,
        indexing: IndexingService,
        embedding: EmbeddingService,
        rewriter: QueryRewriter,
        reranker: RerankerService,
    ):
        self.indexing = indexing
        self.embedding = embedding
        self.rewriter = rewriter
        self.reranker = reranker

    def search(self, query: str, top_k: int = 5, candidate_k: int = 10) -> list[dict]:
        query = query.strip()
        if not query:
            raise ValueError("Search query must not be blank")
        if top_k < 1 or candidate_k < 1:
            raise ValueError("top_k and candidate_k must be positive")
        candidate_k = max(top_k, candidate_k)

        if self.indexing.count() == 0:
            return []

        # Ollama can be unavailable; the rewriter returns the original query then.
        rewritten = self.rewriter.rewrite(query)
        query_vector = self.embedding.embed_query(rewritten)

        with self.indexing.lock:
            # This state is never mutated; writes publish a new state after commit.
            state = self.indexing.state
            ann_ids = state.ann.search(query_vector, candidate_k)
            bm25_ids = state.bm25.search(query, candidate_k)
            fused = rrf_merge(ann_ids, bm25_ids)
            selected_ids = [doc_id for doc_id, _ in fused[:candidate_k]]
            # Snapshot the actual content for the reranker before releasing the lock.
            candidates = [(doc_id, state.documents[doc_id]) for doc_id in selected_ids]

        return self.reranker.rerank(query, candidates, top_k)
