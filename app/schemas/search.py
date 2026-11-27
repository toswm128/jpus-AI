"""HTTP request and response DTOs for search."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=10, ge=1, le=100)


class SearchResult(BaseModel):
    id: int
    content: str
    score: float
