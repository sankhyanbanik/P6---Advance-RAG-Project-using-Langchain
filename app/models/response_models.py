# app/models/response_models.py

from pydantic import BaseModel, Field
from typing import List


class GuardrailStatus(BaseModel):
    """
    Guardrail metadata returned with each answer.
    """

    blocked: bool = Field(default=False, description="Whether a guardrail blocked or rewrote the request/response")
    stage: str = Field(default="none", description="The stage where the guardrail was applied: input, output, or none")
    category: str = Field(default="allowed", description="Guardrail classification category")
    reason: str = Field(default="Request passed all guardrails.", description="Human-readable guardrail reason")
    action: str = Field(default="allow", description="Guardrail action taken")


class QueryResponse(BaseModel):
    """
    Response model for single RAG query
    """

    answer: str = Field(
        ...,
        description="Generated answer from RAG system"
    )

    sources: List[str] = Field(
        default_factory=list,
        description="List of source citations"
    )

    guardrail: GuardrailStatus = Field(
        default_factory=GuardrailStatus,
        description="Guardrail status for this response"
    )


class ChatResponse(BaseModel):
    """
    Response model for conversational RAG
    """

    answer: str = Field(
        ...,
        description="Generated response from chat"
    )

    sources: List[str] = Field(
        default_factory=list,
        description="List of source citations"
    )

    guardrail: GuardrailStatus = Field(
        default_factory=GuardrailStatus,
        description="Guardrail status for this response"
    )


class ClearChatResponse(BaseModel):
    """
    Response model for clearing chat
    """

    message: str = Field(
        default="Chat history cleared",
        description="Status message"
    )