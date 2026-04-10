# app/retrieval/retriever.py

from functools import lru_cache

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from app.vectorstore.vectordb import get_vectorstore
from app.core.config import settings
from app.core.logging import logger


def _get_vector_retriever(vectordb):
    """
    Create the dense/vector retriever backed by Chroma.
    """
    return vectordb.as_retriever(search_kwargs={"k": settings.TOP_K})


def _load_indexed_documents(vectordb) -> list[Document]:
    """
    Reconstruct indexed chunks from Chroma so BM25 can keyword-rank them.
    """
    stored_data = vectordb.get(include=["documents", "metadatas"])

    raw_documents = stored_data.get("documents") or []
    raw_metadatas = stored_data.get("metadatas") or [{} for _ in raw_documents]

    documents: list[Document] = []

    for page_content, metadata in zip(raw_documents, raw_metadatas):
        if not page_content:
            continue
        documents.append(Document(page_content=page_content, metadata=metadata or {}))

    return documents


def _get_bm25_retriever(vectordb):
    """
    Create the sparse BM25 retriever from the already indexed chunks.
    """
    documents = _load_indexed_documents(vectordb)

    if not documents:
        logger.warning("No indexed documents found for BM25 retrieval.")
        return None

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = settings.BM25_K

    return bm25_retriever


@lru_cache(maxsize=1)
def get_retriever():
    """
    Build the configured retriever.
    Supports pure vector search and hybrid BM25 + vector search.
    """

    logger.info("Initializing retriever...")

    vectordb = get_vectorstore()
    vector_retriever = _get_vector_retriever(vectordb)

    retrieval_mode = settings.RETRIEVAL_MODE.strip().lower()

    if retrieval_mode != "hybrid":
        logger.info("Retrieval mode set to vector search.")
        return vector_retriever

    try:
        bm25_retriever = _get_bm25_retriever(vectordb)
    except ImportError as exc:
        logger.warning(f"BM25 dependency missing, falling back to vector search: {exc}")
        return vector_retriever
    except Exception as exc:
        logger.warning(f"Unable to initialize BM25 retriever, falling back to vector search: {exc}")
        return vector_retriever

    if bm25_retriever is None:
        logger.info("Hybrid retrieval requested, but BM25 corpus is empty. Using vector search only.")
        return vector_retriever

    logger.info(
        "Hybrid retrieval enabled with weights: vector={}, bm25={}",
        settings.VECTOR_WEIGHT,
        settings.BM25_WEIGHT,
    )

    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[settings.VECTOR_WEIGHT, settings.BM25_WEIGHT],
    )


def refresh_retriever_cache():
    """
    Clear any cached retriever so ingestion changes are picked up immediately.
    """
    get_retriever.cache_clear()


def retrieve_documents(query: str):
    """
    Retrieve relevant documents for a query
    """

    if not query:
        logger.warning("Empty query received.")
        return []

    retriever = get_retriever()

    logger.info(f"Retrieving documents for query with {settings.RETRIEVAL_MODE} search: {query}")

    docs = retriever.invoke(query)

    logger.info(f"Retrieved {len(docs)} documents")

    return docs