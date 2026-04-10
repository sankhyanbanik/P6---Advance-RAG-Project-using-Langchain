# app/chains/rag_chain.py

from app.retrieval.retriever import retrieve_documents
from app.retrieval.reranker import Reranker
from app.retrieval.query_transform import transform_query

from app.llm.llm_client import get_llm
from app.llm.prompts import get_rag_prompt

from app.core.logging import logger


class RAGChain:
    """
    Custom RAG pipeline
    """

    def __init__(self):
        self.llm = get_llm()
        self.prompt = get_rag_prompt()
        self.reranker = Reranker()

    def run(self, query: str) -> dict:
        """
        Execute full RAG pipeline
        """

        logger.info("Running RAG pipeline...")

        # =========================
        # Step 1: Transform Query
        # =========================
        transformed_query = transform_query(query)

        # =========================
        # Step 2: Retrieve Documents
        # =========================
        docs = retrieve_documents(transformed_query)

        if not docs:
            logger.warning("No documents retrieved.")
            return {"answer": "I don't know", "sources": []}

        # =========================
        # Step 3: Rerank Documents
        # =========================
        reranked_docs = self.reranker.rerank(transformed_query, docs)

        # =========================
        # Step 4: Prepare Context
        # =========================
        context = "\n\n".join([doc.page_content for doc in reranked_docs])

        # =========================
        # Step 5: Format Prompt
        # =========================
        formatted_prompt = self.prompt.format(
            context=context,
            question=query
        )

        # =========================
        # Step 6: Call LLM
        # =========================
        response = self.llm.invoke(formatted_prompt)

        answer = response.content

        logger.info("RAG pipeline completed.")

        return {
            "answer": answer,
            "sources": reranked_docs
        }