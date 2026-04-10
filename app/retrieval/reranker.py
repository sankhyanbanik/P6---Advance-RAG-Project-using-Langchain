# app/retrieval/reranker.py

from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.core.logging import logger


class Reranker:
    """
    Cross-encoder based reranker
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: List[Document], top_n: int = 3) -> List[Document]:
        """
        Re-rank documents based on relevance to query
        """

        if not documents:
            logger.warning("No documents to rerank.")
            return []

        logger.info("Reranking documents...")

        # Create query-doc pairs
        pairs = [(query, doc.page_content) for doc in documents]

        # Get scores
        scores = self.model.predict(pairs)

        # Attach scores to docs
        doc_scores = list(zip(documents, scores))

        # Sort by score (descending)
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        # Select top_n
        reranked_docs = [doc for doc, _ in doc_scores[:top_n]]

        logger.info(f"Returning top {len(reranked_docs)} reranked documents")

        return reranked_docs