"""FastAPI dependencies for initialized application services."""

from fastapi import Request

from app.services.indexing_service import IndexingService
from app.services.search_service import SearchService


def get_indexing_service(request: Request) -> IndexingService:
    return request.app.state.indexing_service


def get_search_service(request: Request) -> SearchService:
    return request.app.state.search_service
