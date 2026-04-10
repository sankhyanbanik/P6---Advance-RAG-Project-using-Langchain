# app/ingestion/pipeline.py

from app.ingestion.loaders import load_documents
from app.ingestion.splitters import split_documents
from app.vectorstore.index_manager import add_documents

from app.core.logging import logger


def run_ingestion(data_path: str):
    """
    Full ingestion pipeline:
    Load → Split → Store in Vector DB
    """

    logger.info("Starting ingestion pipeline...")

    # =========================
    # Step 1: Load documents
    # =========================
    documents = load_documents(data_path)

    if not documents:
        logger.warning("No documents loaded. Exiting pipeline.")
        return

    # =========================
    # Step 2: Split documents
    # =========================
    chunks = split_documents(documents)

    if not chunks:
        logger.warning("No chunks created. Exiting pipeline.")
        return

    # =========================
    # Step 3: Store in Vector DB
    # =========================
    add_documents(chunks)

    logger.info("Ingestion pipeline completed successfully.")