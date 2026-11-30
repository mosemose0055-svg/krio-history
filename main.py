"""Initial entry point and library setup for the AI knowledge retrieval system."""

from pathlib import Path

import chromadb
import litellm
import numpy as np
import plotly.graph_objects as go
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from sklearn.manifold import TSNE
from tqdm import tqdm

from clients import (
    configure_litellm,
    create_openai_client,
    create_vector_collection,
)
from config import RetrievalConfig, load_config


def initialize_system() -> tuple[RetrievalConfig, OpenAI, chromadb.Collection]:
    """Load configuration, configure LLM clients, and connect to ChromaDB."""
    load_dotenv(override=True)
    config = load_config()

    configure_litellm(config)
    openai_client = create_openai_client(config)
    docs_collection = create_vector_collection(config)

    return config, openai_client, docs_collection


def main() -> None:
    """Verify the initial setup, configuration, and vector store connection."""
    config, _openai_client, docs_collection = initialize_system()

    print("AI Knowledge Retrieval System initialized.")
    print(f"  Language model:      {config.language_model}")
    print(f"  Embedding model:     {config.embedding_model}")
    print(f"  Persistent DB dir:   {config.persistent_db_dir}")
    print(f"  Collection name:     {config.chroma_collection_name}")
    print(f"  Knowledge base dir:  {config.knowledge_base_dir}")
    print(f"  Average chunk size:  {config.average_chunk_size}")
    print(f"  Indexed documents:   {docs_collection.count()}")

    if not config.knowledge_base_dir.exists():
        print(
            f"Note: '{config.knowledge_base_dir}' does not exist yet. "
            "Create it or set KNOWLEDGE_BASE_DIR in .env to point to your documents."
        )


if __name__ == "__main__":
    main()
