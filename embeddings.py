"""Embedding generation and persistent ChromaDB storage utilities."""

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from tqdm import tqdm

from clients import create_openai_client
from config import load_config
from models import Result

_config = load_config()
DB_NAME: str = str(_config.persistent_db_dir)
collection_name: str = _config.chroma_collection_name
embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
openai = create_openai_client(_config)


def create_embeddings(chunks: list[Result], batch_size: int = 100) -> Collection:
    """Generate local all-MiniLM-L6-v2 embeddings and store chunks in ChromaDB."""
    chroma = chromadb.PersistentClient(path=DB_NAME)
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(name=collection_name)

    embedder = DefaultEmbeddingFunction()
    collection = chroma.get_or_create_collection(name=collection_name)

    for start in tqdm(range(0, len(chunks), batch_size), desc="Embedding chunks"):
        batch = chunks[start : start + batch_size]
        texts = [chunk.page_content for chunk in batch]
        vectors = [list(map(float, vec)) for vec in embedder(texts)]
        ids = [str(start + i) for i in range(len(batch))]
        metas = [chunk.metadata for chunk in batch]
        collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)

    print(f"Vectorstore created with {collection.count()} documents")
    return collection


def load_embeddings(
    db_path: str = DB_NAME,
    target_collection: str = collection_name,
) -> tuple[np.ndarray, list[str], list[dict], list[str], list[str]]:
    """Load stored embeddings, texts, metadata, types, and assigned colors from ChromaDB."""
    chroma = chromadb.PersistentClient(path=db_path)
    collection = chroma.get_or_create_collection(name=target_collection)

    result = collection.get(include=["embeddings", "documents", "metadatas"])
    vectors = np.array(result["embeddings"])
    stored_documents = result["documents"]
    metadatas = result["metadatas"]
    doc_types = [metadata["type"] for metadata in metadatas]

    color_map = {
        "Prehistoric Sierra Leone(14,000BC - 1000 BC)": "saddlebrown",
        "Early Settlements and Indigenous Civilisations (1000 BC – 1400 AD)": "darkgoldenrod",
        "Precolonial Kingdoms, Migrations and Political Systems (1400–1600)": "olive",
        "Portuguese Contact and Early European Exploration (1462–1670)": "teal",
        "The Atlantic Slave Trade (1500–1807)": "crimson",
        "The Province of Freedom and the Founding of Freetown (1787–1808)": "royalblue",
        "Colonial Sierra Leone (1808–1895)": "navy",
        "The Protectorate and Indigenous Resistance (1896–1919)": "firebrick",
        "Colonial Development and Political Awakening (1920–1945)": "darkorange",
        "Nationalism and the Road to Independence (1946–1961)": "forestgreen",
        "Post-Independence Sierra Leone (1961–1990)": "mediumseagreen",
        "Sierra Leone Civil War (1991–2002)": "darkred",
        "Postwar Reconstruction and Democratic Development (2002–2014)": "dodgerblue",
        "Ebola Crisis and National Recovery (2014–2016)": "purple",
        "Contemporary Sierra Leone (2017–Present)": "deeppink",
        "Historical Topics Across All Periods": "slategray",
    }
    colors = [color_map.get(t, "gray") for t in doc_types]
    return vectors, stored_documents, metadatas, doc_types, colors
