"""HTTP request and response DTOs for indexing."""

from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    id: int = Field(ge=1, le=9223372036854775807)
    content: str = Field(min_length=1, max_length=20000)


class UpdateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


class DocumentResponse(BaseModel):
    id: int
    content: str
