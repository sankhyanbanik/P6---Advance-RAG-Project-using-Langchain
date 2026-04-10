# app/main.py

from fastapi import FastAPI

from app.api.routes import router
from app.core.logging import logger


def create_app() -> FastAPI:
    """
    Create and configure FastAPI app
    """

    app = FastAPI(
        title="LangChain Document RAG API",
        description="Production-ready RAG system with retrieval, reranking, and conversational memory",
        version="1.0.0"
    )

    # Include routes
    app.include_router(router)

    logger.info("FastAPI application created.")

    return app


# Create app instance
app = create_app()