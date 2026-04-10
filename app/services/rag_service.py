# app/services/rag_service.py

from app.chains.rag_langchain import LangChainRAG
from app.chains.conversational_chain import ConversationalRAG

from app.services.citation_service import extract_citations, format_citations
from app.services.guardrails import GuardrailService

from app.core.config import settings
from app.core.logging import logger


class RAGService:
    """
    Service layer for RAG operations
    """

    def __init__(self):
        self.rag_chain = LangChainRAG()
        self.chat_chain = ConversationalRAG()
        self.guardrails = GuardrailService()

    def _build_guardrail_payload(self, decision: dict | None = None) -> dict:
        if not decision:
            return {
                "blocked": False,
                "stage": "none",
                "category": "allowed",
                "reason": "Request passed all guardrails.",
                "action": "allow"
            }

        return {
            "blocked": decision.get("blocked", False),
            "stage": decision.get("stage", "none"),
            "category": decision.get("category", "allowed"),
            "reason": decision.get("reason", "Request passed all guardrails."),
            "action": decision.get("action", "allow")
        }

    def _run_with_guardrails(self, question: str, runner) -> dict:
        if not settings.ENABLE_GUARDRAILS:
            result = runner(question)
            citations = extract_citations(result.get("sources", []))
            formatted_sources = format_citations(citations)
            return {
                "answer": result.get("answer", "I don't know"),
                "sources": formatted_sources,
                "guardrail": self._build_guardrail_payload()
            }

        input_decision = self.guardrails.validate_input(question)

        if input_decision["blocked"]:
            return {
                "answer": input_decision.get("answer", "Request blocked by guardrails."),
                "sources": [],
                "guardrail": self._build_guardrail_payload(input_decision)
            }

        result = runner(input_decision.get("sanitized_text") or question)
        raw_sources = result.get("sources", [])

        output_decision = self.guardrails.validate_output(
            question=question,
            answer=result.get("answer", ""),
            sources=raw_sources
        )

        citations = extract_citations(raw_sources)
        formatted_sources = format_citations(citations)

        return {
            "answer": output_decision.get("answer", result.get("answer", "I don't know")),
            "sources": formatted_sources,
            "guardrail": self._build_guardrail_payload(output_decision)
        }

    def query(self, question: str) -> dict:
        """
        Single-turn RAG query
        """

        logger.info(f"Processing query: {question}")

        try:
            return self._run_with_guardrails(question, self.rag_chain.run)

        except Exception as e:
            logger.error(f"Error in query: {e}")
            return {
                "answer": "Something went wrong.",
                "sources": [],
                "guardrail": self._build_guardrail_payload({
                    "blocked": True,
                    "stage": "system",
                    "category": "processing_error",
                    "reason": str(e),
                    "action": "fallback"
                })
            }

    def chat(self, question: str) -> dict:
        """
        Conversational RAG query
        """

        logger.info(f"Processing chat query: {question}")

        try:
            return self._run_with_guardrails(question, self.chat_chain.run)

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            return {
                "answer": "Something went wrong.",
                "sources": [],
                "guardrail": self._build_guardrail_payload({
                    "blocked": True,
                    "stage": "system",
                    "category": "processing_error",
                    "reason": str(e),
                    "action": "fallback"
                })
            }

    def clear_chat(self):
        """
        Clear conversation memory
        """

        logger.info("Clearing chat memory...")

        self.chat_chain.clear_memory()