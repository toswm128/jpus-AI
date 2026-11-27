"""HTTP endpoint for hybrid search."""

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_search_service
from app.schemas.search import SearchRequest, SearchResult
from app.services.search_service import SearchService

router = APIRouter(tags=["search"])


@router.post("/search", response_model=list[SearchResult])
def search(body: SearchRequest, service: SearchService = Depends(get_search_service)):
    if not body.query.strip():
        raise HTTPException(status_code=422, detail="query must not be blank")
    return service.search(body.query, top_k=body.top_k, candidate_k=body.candidate_k)
