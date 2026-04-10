# app/chains/conversational_chain.py

from typing import List, Tuple

# from app.chains.rag_chain import RAGChain
from app.chains.rag_langchain import LangChainRAG
from app.core.logging import logger


class ConversationalRAG:
    """
    RAG with conversational memory
    """

    def __init__(self):
        self.rag = LangChainRAG()
        self.chat_history: List[Tuple[str, str]] = []  # (user, assistant)

    def _format_history(self) -> str:
        """
        Convert chat history into string format
        """

        history_text = ""

        for user_msg, bot_msg in self.chat_history:
            history_text += f"User: {user_msg}\n"
            history_text += f"Assistant: {bot_msg}\n"

        return history_text

    def run(self, query: str) -> dict:
        """
        Run conversational RAG
        """

        logger.info("Running conversational RAG...")

        # =========================
        # Step 1: Add history context
        # =========================
        history_context = self._format_history()

        if history_context:
            enhanced_query = f"""
Conversation History:
{history_context}

Current Question:
{query}
"""
        else:
            enhanced_query = query

        # =========================
        # Step 2: Run RAG
        # =========================
        result = self.rag.run(enhanced_query)

        answer = result["answer"]

        # =========================
        # Step 3: Update memory
        # =========================
        self.chat_history.append((query, answer))

        logger.info("Conversational RAG completed.")

        return result

    def clear_memory(self):
        """
        Reset conversation history
        """

        logger.info("Clearing chat history...")
        self.chat_history = []