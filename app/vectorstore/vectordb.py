from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings
from app.core.logging import logger


def get_embedding_model():
    """
    Load embedding model from HuggingFace
    """
    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL
    )

    logger.info("Embedding model loaded successfully")
    return embeddings


def get_vectorstore():
    """
    Initialize or load Chroma vector database
    """
    logger.info("Initializing Chroma vector store...")

    embeddings = get_embedding_model()

    vectordb = Chroma(
        persist_directory=settings.VECTOR_DB_PATH,
        embedding_function=embeddings,
        collection_name=settings.COLLECTION_NAME
    )

    logger.info(f"Vector store initialized at {settings.VECTOR_DB_PATH}")
    return vectordb
