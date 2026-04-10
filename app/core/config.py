from pydantic_settings import BaseSettings, SettingsConfigDict
import os


class Settings(BaseSettings):

    # Embedding
    EMBEDDING_MODEL: str

    # Vector DB
    VECTOR_DB_PATH: str
    COLLECTION_NAME: str = "default"

    # Chunking
    CHUNK_SIZE: int
    CHUNK_OVERLAP: int

    # Retrieval
    TOP_K: int
    RETRIEVAL_MODE: str = "hybrid"
    BM25_K: int = 4
    VECTOR_WEIGHT: float = 0.6
    BM25_WEIGHT: float = 0.4

    # Guardrails
    ENABLE_GUARDRAILS: bool = True
    MAX_INPUT_LENGTH: int = 4000
    HALLUCINATION_OVERLAP_THRESHOLD: float = 0.18

    # LLM
    LLM_MODEL: str
    LLM_PROVIDER: str
    OPENAI_API_KEY: str | None = None  # optional, safe

    model_config = SettingsConfigDict(env_file=os.path.join(os.path.dirname(__file__), "../../.env"))


settings = Settings()