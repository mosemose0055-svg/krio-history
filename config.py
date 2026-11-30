"""Configuration and structured schemas for the AI knowledge retrieval system."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env, overriding any existing values
load_dotenv(override=True)


class RetrievalConfig(BaseModel):
    """Application settings for document ingestion, storage, and retrieval."""

    language_model: str = Field(
        default="huggingface/meta-llama/Llama-3.1-8B-Instruct",
        description="LiteLLM model identifier for Llama 3.1 8B Instruct on Hugging Face.",
    )
    embedding_model: str = Field(
        default="huggingface/BAAI/bge-small-en-v1.5",
        description="Hugging Face embedding model identifier.",
    )
    persistent_db_dir: Path = Field(
        default=Path("preprocessed_db"),
        description="Directory for persistent ChromaDB storage.",
    )
    chroma_collection_name: str = Field(
        default="docs",
        description="ChromaDB collection name for indexed document chunks.",
    )
    knowledge_base_dir: Path = Field(
        default=Path("knowledge-base"),
        description="Root directory containing source knowledge base documents.",
    )
    average_chunk_size: int = Field(
        default=500,
        gt=0,
        description="Target average character/token size per document chunk.",
    )
    huggingface_api_key: str | None = Field(
        default_factory=lambda: os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY"),
        description="Hugging Face API token loaded from the environment.",
    )
    llm_api_base: str | None = Field(
        default_factory=lambda: os.getenv("LLM_API_BASE") or os.getenv("MODAL_API_BASE"),
        description="Optional OpenAI-compatible base URL (e.g., RunPod or Modal endpoint).",
    )
    llm_api_key: str | None = Field(
        default_factory=lambda: (
            os.getenv("LLM_API_KEY")
            or (os.getenv("MODAL_API_KEY") if os.getenv("MODAL_API_BASE") else None)
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACE_API_KEY")
        ),
        description="API key for the configured LLM provider.",
    )


class DocumentChunk(BaseModel):
    """Structured representation of a single chunked document."""

    chunk_id: str
    source_path: Path
    content: str
    metadata: dict[str, str | int] = Field(default_factory=dict)


def load_config() -> RetrievalConfig:
    """Load and validate the retrieval configuration from environment variables."""
    load_dotenv(override=True)

    return RetrievalConfig(
        language_model=os.getenv(
            "LANGUAGE_MODEL", "huggingface/meta-llama/Llama-3.1-8B-Instruct"
        ),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "huggingface/BAAI/bge-small-en-v1.5"
        ),
        persistent_db_dir=Path(os.getenv("PERSISTENT_DB_DIR", "preprocessed_db")),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "docs"),
        knowledge_base_dir=Path(os.getenv("KNOWLEDGE_BASE_DIR", "knowledge-base")),
        average_chunk_size=int(os.getenv("AVERAGE_CHUNK_SIZE", "500")),
    )
