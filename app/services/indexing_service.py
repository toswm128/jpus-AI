"""Dynamic document indexing with atomic, immutable search-state replacement."""

from dataclasses import dataclass
from threading import RLock

import numpy as np

from app.core.errors import DuplicateDocument, MissingDocument
from app.repositories.document import DocumentRepository
from app.search.bm25 import BM25Index
from app.search.tokenizer import KoreanTokenizer
from app.search.vector_index import VectorIndex
from app.services.embedding import EmbeddingService


@dataclass(frozen=True)
class SearchState:
    # The dictionaries and indexes in a published state must never be mutated.
    documents: dict[int, str]
    vectors: dict[int, np.ndarray]
    bm25: BM25Index
    ann: VectorIndex


class IndexingService:
    """SQLite is durable; BM25 and USearch are rebuilt on every write.

    Lock protects the SQLite connection, index rebuilds, and state replacement.
    This is a single-process prototype, not a distributed indexing service.
    """

    def __init__(
        self,
        repository: DocumentRepository,
        embedding: EmbeddingService,
        tokenizer: KoreanTokenizer,
    ):
        self.repository = repository
        self.embedding = embedding
        self.tokenizer = tokenizer
        self.lock = RLock()
        records = repository.load_all()
        documents = {record.id: record.content for record in records}
        vectors = {record.id: record.vector for record in records}
        self._state = self._build_state(documents, vectors)

    def _build_state(
        self, documents: dict[int, str], vectors: dict[int, np.ndarray]
    ) -> SearchState:
        return SearchState(
            documents=documents,
            vectors=vectors,
            bm25=BM25Index(documents, self.tokenizer),
            ann=VectorIndex(vectors, self.embedding.dimension),
        )

    @property
    def state(self) -> SearchState:
        # Read this under self.lock when using it with a concurrent write.
        return self._state

    def count(self) -> int:
        with self.lock:
            return len(self._state.documents)

    def list_documents(self) -> list[dict]:
        with self.lock:
            return [
                {"id": doc_id, "content": self._state.documents[doc_id]}
                for doc_id in sorted(self._state.documents)
            ]

    def create(self, doc_id: int, content: str) -> None:
        with self.lock:
            if doc_id in self._state.documents:
                raise DuplicateDocument(f"Document {doc_id} already exists")
            self._save_locked(doc_id, content)

    def update(self, doc_id: int, content: str) -> None:
        with self.lock:
            if doc_id not in self._state.documents:
                raise MissingDocument(f"Document {doc_id} not found")
            self._save_locked(doc_id, content)

    def _save_locked(self, doc_id: int, content: str) -> None:
        content = content.strip()
        if doc_id < 1 or not content:
            raise ValueError("Invalid document ID or empty content")

        vector = self.embedding.embed_document(content)
        documents = {**self._state.documents, doc_id: content}
        vectors = {**self._state.vectors, doc_id: vector}
        new_state = self._build_state(documents, vectors)
        # Publish only after SQLite commit succeeds.
        self.repository.upsert(doc_id, content, vector)
        self._state = new_state

    def delete(self, doc_id: int) -> None:
        with self.lock:
            if doc_id not in self._state.documents:
                raise MissingDocument(f"Document {doc_id} not found")
            documents = {key: text for key, text in self._state.documents.items() if key != doc_id}
            vectors = {key: vec for key, vec in self._state.vectors.items() if key != doc_id}
            new_state = self._build_state(documents, vectors)
            self.repository.delete(doc_id)
            self._state = new_state
