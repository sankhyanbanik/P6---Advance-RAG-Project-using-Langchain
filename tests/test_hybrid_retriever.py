import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever

from app.retrieval import retriever as retriever_module


class StaticRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        return self.docs


class FakeVectorStore:
    def __init__(self, documents):
        self._documents = documents
        self.vector_retriever = StaticRetriever(
            docs=[Document(page_content=item["page_content"], metadata=item["metadata"]) for item in documents]
        )
        self.search_kwargs = None

    def as_retriever(self, search_kwargs=None):
        self.search_kwargs = search_kwargs
        return self.vector_retriever

    def get(self, include=None):
        return {
            "documents": [item["page_content"] for item in self._documents],
            "metadatas": [item["metadata"] for item in self._documents],
        }


class HybridRetrieverTests(unittest.TestCase):
    def tearDown(self):
        if hasattr(retriever_module.get_retriever, "cache_clear"):
            retriever_module.get_retriever.cache_clear()

    def test_hybrid_mode_builds_ensemble_retriever(self):
        fake_store = FakeVectorStore(
            [
                {"page_content": "Hybrid search combines BM25 and embeddings.", "metadata": {"source": "notes.txt"}},
                {"page_content": "Keyword matching helps exact term recall.", "metadata": {"source": "guide.txt"}},
            ]
        )

        with patch.object(retriever_module.settings, "RETRIEVAL_MODE", "hybrid", create=True), \
             patch.object(retriever_module.settings, "TOP_K", 2), \
             patch.object(retriever_module.settings, "BM25_K", 2, create=True), \
             patch.object(retriever_module.settings, "VECTOR_WEIGHT", 0.6, create=True), \
             patch.object(retriever_module.settings, "BM25_WEIGHT", 0.4, create=True), \
             patch("app.retrieval.retriever.get_vectorstore", return_value=fake_store):
            retriever = retriever_module.get_retriever()

        self.assertIsInstance(retriever, EnsembleRetriever)
        self.assertEqual(len(retriever.retrievers), 2)


if __name__ == "__main__":
    unittest.main()
