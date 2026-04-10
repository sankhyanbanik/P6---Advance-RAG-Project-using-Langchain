# app/vectorstore/index_manager.py

from app.vectorstore.vectordb import get_vectorstore
from app.retrieval.retriever import refresh_retriever_cache
from app.core.logging import logger


def add_documents(documents):
    """
    Add documents to vector database
    """

    if not documents:
        logger.warning("No documents provided for indexing.")
        return

    logger.info(f"Adding {len(documents)} documents to vector DB...")

    vectordb = get_vectorstore()

    vectordb.add_documents(documents)
    refresh_retriever_cache()

    logger.info("Documents successfully added.")


def clear_index():
    """
    Delete all documents from vector database
    """

    logger.warning("Clearing entire vector database...")

    vectordb = get_vectorstore()

    vectordb.delete_collection()
    refresh_retriever_cache()

    logger.info("Vector database cleared.")


def rebuild_index(documents):
    """
    Rebuild vector database from scratch
    """

    logger.info("Rebuilding vector database...")

    clear_index()

    add_documents(documents)

    logger.info("Vector database rebuilt successfully.")