# app/models/request_models.py

from pydantic import BaseModel, Field

from app.core.config import settings


class QueryRequest(BaseModel):
    """
    Request model for single RAG query
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_INPUT_LENGTH,
        description="User question"
    )


class ChatRequest(BaseModel):
    """
    Request model for conversational RAG
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=settings.MAX_INPUT_LENGTH,
        description="User message"
    )


class ClearChatRequest(BaseModel):
    """
    Request model to clear chat memory
    """

    clear: bool = Field(
        default=True,
        description="Flag to clear chat memory"
    )