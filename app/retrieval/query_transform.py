# app/retrieval/query_transform.py

from app.llm.llm_client import get_llm
from app.core.logging import logger


def transform_query(query: str) -> str:
    """
    Rewrite user query to improve retrieval quality
    """

    if not query:
        logger.warning("Empty query received for transformation.")
        return query

    logger.info("Transforming query...")

    llm = get_llm()

    prompt = f"""
Rewrite the following user query to make it more clear, specific, and suitable for document retrieval.

Original Query:
{query}

Rewritten Query:
"""

    try:
        response = llm.invoke(prompt)

        rewritten_query = response.content.strip()

        logger.info(f"Original Query: {query}")
        logger.info(f"Rewritten Query: {rewritten_query}")

        return rewritten_query

    except Exception as e:
        logger.error(f"Query transformation failed: {e}")
        return query  # fallback