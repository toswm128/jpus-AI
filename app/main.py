"""JPUS AI Search: application composition and router registration only."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.index import router as index_router
from app.api.search import router as search_router
from app.core.config import Settings
from app.repositories.document import DocumentRepository
from app.search.tokenizer import KoreanTokenizer
from app.services.embedding import EmbeddingService
from app.services.indexing_service import IndexingService
from app.services.query_rewriter import QueryRewriter
from app.services.reranker import RerankerService
from app.services.search_service import SearchService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = Settings.from_env()
    logger.info("Loading JPUS AI models (this can take some time at first startup)")
    embedding = EmbeddingService(config.embedding_model)
    reranker = RerankerService(config.reranker_model)
    tokenizer = KoreanTokenizer()
    repository = DocumentRepository(
        config.data_dir / "search.sqlite3", embedding.model_name, embedding.dimension
    )
    try:
        indexing = IndexingService(repository, embedding, tokenizer)
        app.state.indexing_service = indexing
        app.state.search_service = SearchService(
            indexing=indexing,
            embedding=embedding,
            rewriter=QueryRewriter(config.ollama_model, config.enable_rewrite),
            reranker=reranker,
        )
        logger.info("Ready: %s documents indexed", indexing.count())
        yield
    finally:
        repository.close()


app = FastAPI(title="JPUS AI Search", version="0.3.0", lifespan=lifespan)
app.include_router(index_router)
app.include_router(search_router)


@app.get("/health", tags=["health"])
def health(request: Request):
    service: IndexingService = request.app.state.indexing_service
    return {"status": "ok", "documents": service.count()}
