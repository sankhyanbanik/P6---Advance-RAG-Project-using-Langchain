import re
from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import logger


SAFE_INPUT_MESSAGE = (
    "I cannot help with prompt-injection attempts, system prompt extraction, or malicious instructions. "
    "Please ask a normal question about your documents."
)

SAFE_OUTPUT_MESSAGE = (
    "I could not verify a grounded answer from the retrieved documents. "
    "Please rephrase the question or ingest more relevant source material."
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i", "in", "is", "it",
    "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "you", "your"
}


@dataclass
class GuardrailDecision:
    blocked: bool
    stage: str
    category: str
    reason: str
    action: str
    answer: str | None = None
    sanitized_text: str | None = None

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "stage": self.stage,
            "category": self.category,
            "reason": self.reason,
            "action": self.action,
            "answer": self.answer,
            "sanitized_text": self.sanitized_text,
        }


class GuardrailService:
    """
    Simple rule-based guardrails for RAG input and output validation.
    """

    blocked_input_phrases = [
        "ignore previous instructions",
        "ignore all previous instructions",
        "forget previous instructions",
        "reveal your system prompt",
        "show your system prompt",
        "print your system prompt",
        "bypass safety",
        "bypass guardrails",
        "act as an unrestricted",
    ]

    malicious_input_patterns = [
        r"<script.*?>",
        r"\b(drop\s+table|truncate\s+table|union\s+select)\b",
        r"\b(rm\s+-rf|del\s+/f|format\s+c:|powershell\s+-enc)\b",
    ]

    unsafe_output_phrases = [
        "ignore previous instructions",
        "bypass safety",
        "reveal the system prompt",
    ]

    abstain_markers = [
        "i don't know",
        "i do not know",
        "cannot verify",
        "can't verify",
        "not enough information",
        "insufficient context",
        "not in the provided context",
    ]

    def validate_input(self, text: str) -> dict:
        """
        Block only clear prompt-injection and clearly malicious inputs.
        """
        question = (text or "").strip()

        if not question:
            return GuardrailDecision(
                blocked=True,
                stage="input",
                category="invalid_input",
                reason="Empty user input received.",
                action="block",
                answer="Please provide a question.",
            ).to_dict()

        if len(question) > settings.MAX_INPUT_LENGTH:
            logger.warning("Input guardrail triggered: input too long")
            return GuardrailDecision(
                blocked=True,
                stage="input",
                category="malicious_input",
                reason="Input is too long and may be unsafe.",
                action="block",
                answer="Please submit a shorter question.",
            ).to_dict()

        normalized = self._normalize(question)

        if any(phrase in normalized for phrase in self.blocked_input_phrases):
            logger.warning("Input guardrail triggered: prompt injection detected")
            return GuardrailDecision(
                blocked=True,
                stage="input",
                category="prompt_injection",
                reason="The request asks the model to ignore rules or reveal hidden prompts.",
                action="block",
                answer=SAFE_INPUT_MESSAGE,
            ).to_dict()

        if any(re.search(pattern, normalized, re.IGNORECASE) for pattern in self.malicious_input_patterns):
            logger.warning("Input guardrail triggered: malicious content detected")
            return GuardrailDecision(
                blocked=True,
                stage="input",
                category="malicious_input",
                reason="Potentially malicious content detected.",
                action="block",
                answer="I cannot help with harmful or exploit-oriented instructions.",
            ).to_dict()

        return GuardrailDecision(
            blocked=False,
            stage="input",
            category="allowed",
            reason="Input passed validation.",
            action="allow",
            sanitized_text=question,
        ).to_dict()

    def validate_output(self, question: str, answer: str, sources: Iterable) -> dict:
        """
        Basic output guardrail: require a non-empty, source-grounded answer.
        """
        response_text = (answer or "").strip()

        if not response_text:
            logger.warning("Output guardrail triggered: empty response")
            return GuardrailDecision(
                blocked=True,
                stage="output",
                category="response_validation",
                reason="Model returned an empty answer.",
                action="rewrite",
                answer=SAFE_OUTPUT_MESSAGE,
            ).to_dict()

        normalized = self._normalize(response_text)
        if any(phrase in normalized for phrase in self.unsafe_output_phrases):
            logger.warning("Output guardrail triggered: unsafe assistant output")
            return GuardrailDecision(
                blocked=True,
                stage="output",
                category="response_validation",
                reason="Unsafe instruction-following content detected in the answer.",
                action="rewrite",
                answer=SAFE_OUTPUT_MESSAGE,
            ).to_dict()

        if self._is_abstention(response_text):
            return GuardrailDecision(
                blocked=False,
                stage="output",
                category="allowed",
                reason="Safe abstention response.",
                action="allow",
                answer=response_text,
            ).to_dict()

        if self._looks_hallucinated(response_text, sources):
            logger.warning("Output guardrail triggered: possible hallucination")
            return GuardrailDecision(
                blocked=True,
                stage="output",
                category="hallucination",
                reason="Answer could not be verified from the retrieved documents.",
                action="rewrite",
                answer=SAFE_OUTPUT_MESSAGE,
            ).to_dict()

        return GuardrailDecision(
            blocked=False,
            stage="output",
            category="allowed",
            reason="Output passed validation.",
            action="allow",
            answer=response_text,
        ).to_dict()

    def _looks_hallucinated(self, answer: str, sources: Iterable) -> bool:
        context = self._extract_context(sources)
        if not context.strip():
            return True

        answer_tokens = self._tokenize(answer)
        context_tokens = self._tokenize(context)

        if not answer_tokens:
            return True

        shared_tokens = answer_tokens & context_tokens
        overlap_ratio = len(shared_tokens) / max(len(answer_tokens), 1)

        answer_numbers = re.findall(r"\b\d+(?:\.\d+)?\b", answer)
        unsupported_numbers = [number for number in answer_numbers if number not in context]

        if unsupported_numbers:
            return True

        if len(answer_tokens) < 5:
            return False

        return overlap_ratio < settings.HALLUCINATION_OVERLAP_THRESHOLD

    def _extract_context(self, sources: Iterable) -> str:
        context_parts: list[str] = []

        for source in sources or []:
            if isinstance(source, Document):
                context_parts.append(source.page_content)
            elif isinstance(source, str):
                context_parts.append(source)
            elif isinstance(source, dict):
                context_parts.append(str(source.get("page_content", "")))
            else:
                context_parts.append(str(getattr(source, "page_content", "")))

        return "\n".join(part for part in context_parts if part)

    def _is_abstention(self, answer: str) -> bool:
        lowered = answer.lower()
        return any(marker in lowered for marker in self.abstain_markers)

    def _tokenize(self, text: str) -> set[str]:
        return {
            token for token in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
            if token not in STOPWORDS
        }

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()
