import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)

from app.core.logging import logger


SUPPORTED_EXTENSIONS = [".pdf", ".txt", ".docx"]


def load_documents(data_path: str) -> List[Document]:
    """
    Load all supported documents from a directory
    """

    if not os.path.exists(data_path):
        logger.error(f"Data path does not exist: {data_path}")
        return []

    documents: List[Document] = []

    logger.info(f"Loading documents from: {data_path}")

    for filename in os.listdir(data_path):
        file_path = os.path.join(data_path, filename)

        try:
            # =========================
            # PDF
            # =========================
            if filename.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
                docs = loader.load()

            # =========================
            # TEXT
            # =========================
            elif filename.endswith(".txt"):
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()

            # =========================
            # DOCX
            # =========================
            elif filename.endswith(".docx"):
                loader = Docx2txtLoader(file_path)
                docs = loader.load()

            else:
                logger.warning(f"Unsupported file type: {filename}")
                continue

            # Add metadata
            for doc in docs:
                doc.metadata["source"] = filename

            documents.extend(docs)

        except Exception as e:
            logger.exception(f"Error loading {filename}: {e}")

    logger.info(f"Loaded {len(documents)} documents")

    return documents