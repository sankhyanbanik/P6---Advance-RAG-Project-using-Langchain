# app/chains/rag_langchain.py

from langchain_classic.chains import RetrievalQA

from app.retrieval.retriever import get_retriever
from app.llm.llm_client import get_llm
from app.llm.prompts import get_rag_prompt

from app.core.logging import logger


class LangChainRAG:
    """
    RetrievalQA-based RAG (for comparison & learning)
    """

    def __init__(self):
        logger.info("Initializing LangChain RetrievalQA pipeline...")

        self.llm = get_llm()
        self.retriever = get_retriever()
        self.prompt = get_rag_prompt()

        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.retriever,
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": self.prompt
            }
        )

    def run(self, query: str) -> dict:
        """
        Execute RetrievalQA pipeline
        """

        logger.info(f"Running LangChain RAG for query: {query}")

        try:
            self.retriever = get_retriever()
            self.chain.retriever = self.retriever

            response = self.chain.invoke({"query": query})

            answer = response.get("result", "")
            sources = response.get("source_documents", [])

            return {
                "answer": answer,
                "sources": sources
            }

        except Exception as e:
            logger.error(f"LangChain RAG failed: {e}")

            return {
                "answer": "Error occurred while processing the query.",
                "sources": []
            }