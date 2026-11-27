"""HTTP endpoints for document creation, update, deletion and listing."""

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.core.errors import DuplicateDocument, MissingDocument
from app.dependencies import get_indexing_service
from app.schemas.index import DocumentResponse, IndexRequest, UpdateRequest
from app.services.indexing_service import IndexingService

router = APIRouter(prefix="/index", tags=["index"])


@router.get("", response_model=list[DocumentResponse])
def list_documents(service: IndexingService = Depends(get_indexing_service)):
    return service.list_documents()


@router.post("", status_code=status.HTTP_201_CREATED, response_model=DocumentResponse)
def create_document(body: IndexRequest, service: IndexingService = Depends(get_indexing_service)):
    if not body.content.strip():
        raise HTTPException(status_code=422, detail="content must not be blank")
    try:
        service.create(body.id, body.content)
    except DuplicateDocument as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"id": body.id, "content": body.content.strip()}


@router.put("/{post_id}", response_model=DocumentResponse)
def update_document(
    post_id: int, body: UpdateRequest, service: IndexingService = Depends(get_indexing_service)
):
    if not (1 <= post_id <= 9223372036854775807) or not body.content.strip():
        raise HTTPException(status_code=422, detail="invalid post id or empty content")
    try:
        service.update(post_id, body.content)
    except MissingDocument as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"id": post_id, "content": body.content.strip()}


@router.delete("/{post_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(post_id: int, service: IndexingService = Depends(get_indexing_service)):
    if post_id < 1:
        raise HTTPException(status_code=422, detail="invalid post id")
    try:
        service.delete(post_id)
    except MissingDocument as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
