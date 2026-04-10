# app/services/citation_service.py

from typing import List, Dict

from langchain_core.documents import Document
from app.core.logging import logger


def extract_citations(documents: List[Document]) -> List[Dict]:
    """
    Extract metadata from documents for citations
    """

    if not documents:
        logger.warning("No documents provided for citation extraction.")
        return []

    citations = []

    for doc in documents:
        metadata = doc.metadata or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", None)

        citation = {
            "source": source,
            "page": page
        }

        citations.append(citation)

    logger.info(f"Extracted {len(citations)} citations")

    return citations


def format_citations(citations: List[Dict]) -> List[str]:
    """
    Convert citations into readable format
    """

    formatted = []

    for c in citations:
        if c["page"] is not None:
            formatted.append(f"{c['source']} (Page {c['page']})")
        else:
            formatted.append(f"{c['source']}")

    return formatted