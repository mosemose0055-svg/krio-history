"""Client and vector store initialization for the AI knowledge retrieval system."""

import chromadb
import litellm
from chromadb.api.models.Collection import Collection
from openai import OpenAI

from config import RetrievalConfig

HUGGINGFACE_ROUTER_BASE_URL = "https://router.huggingface.co/v1"


def create_openai_client(config: RetrievalConfig) -> OpenAI:
    """Create an OpenAI-compatible client pointing to the Hugging Face router."""
    if not config.huggingface_api_key:
        raise ValueError(
            "Missing Hugging Face token. Set HF_TOKEN or HUGGINGFACE_API_KEY in .env."
        )

    return OpenAI(
        base_url=HUGGINGFACE_ROUTER_BASE_URL,
        api_key=config.huggingface_api_key,
    )


def configure_litellm(config: RetrievalConfig) -> None:
    """Configure LiteLLM defaults for the selected LLM provider."""
    api_key = config.llm_api_key or config.huggingface_api_key
    if not api_key:
        raise ValueError(
            "Missing LLM API key. Set MODAL_API_KEY or HF_TOKEN in .env."
        )

    litellm.api_key = api_key
    if config.llm_api_base:
        litellm.api_base = config.llm_api_base


def create_vector_collection(config: RetrievalConfig) -> Collection:
    """Initialize persistent ChromaDB storage and return the target collection."""
    config.persistent_db_dir.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=str(config.persistent_db_dir))
    return chroma_client.get_or_create_collection(name=config.chroma_collection_name)
