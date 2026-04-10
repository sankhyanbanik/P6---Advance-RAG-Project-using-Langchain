# app/api/routes.py

from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.services.rag_service import RAGService

from app.models.request_models import (
    QueryRequest,
    ChatRequest,
    ClearChatRequest
)

from app.models.response_models import (
    QueryResponse,
    ChatResponse,
    ClearChatResponse
)

from app.core.logging import logger


router = APIRouter()


# =========================
# Query Endpoint
# =========================
@router.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    service: RAGService = Depends(get_rag_service)
):
    """
    Single-turn RAG query
    """

    logger.info("API /query called")

    result = service.query(request.question)

    return QueryResponse(**result)


# =========================
# Chat Endpoint
# =========================
@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    service: RAGService = Depends(get_rag_service)
):
    """
    Conversational RAG
    """

    logger.info("API /chat called")

    result = service.chat(request.question)

    return ChatResponse(**result)


# =========================
# Clear Chat Endpoint
# =========================
@router.post("/clear-chat", response_model=ClearChatResponse)
def clear_chat(
    request: ClearChatRequest,
    service: RAGService = Depends(get_rag_service)
):
    """
    Clear chat memory
    """

    logger.info("API /clear-chat called")

    if request.clear:
        service.clear_chat()

    return ClearChatResponse()