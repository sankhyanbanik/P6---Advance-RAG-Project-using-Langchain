# app/ingestion/splitters.py

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.logging import logger


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for embedding
    """

    if not documents:
        logger.warning("No documents to split.")
        return []

    logger.info("Splitting documents into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    logger.info(f"Created {len(chunks)} chunks")

    return chunks