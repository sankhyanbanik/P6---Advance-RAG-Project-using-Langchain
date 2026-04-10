# app/llm/llm_client.py

from langchain_ollama import ChatOllama
# (Optional future support)
# from langchain_openai import ChatOpenAI

from app.core.config import settings
from app.core.logging import logger


def get_llm():
    """
    Returns LLM based on provider
    """

    logger.info(f"Initializing LLM: {settings.LLM_PROVIDER}")

    # =========================
    # OLLAMA
    # =========================
    if settings.LLM_PROVIDER.lower() == "ollama":
        return ChatOllama(
            model=settings.LLM_MODEL,
            temperature=0.0
        )

    # =========================
    # OPENAI (optional future)
    # =========================
    elif settings.LLM_PROVIDER.lower() == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.0
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {settings.LLM_PROVIDER}")