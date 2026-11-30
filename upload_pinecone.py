"""Upload all indexed ChromaDB chunks and embeddings to a Pinecone serverless index."""

import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from clients import create_vector_collection
from config import load_config


def upload_to_pinecone(batch_size: int = 100) -> None:
    """Export all chunks from ChromaDB and upsert them into Pinecone."""
    load_dotenv(override=True)
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "sierra-leone-history")
    if not api_key:
        raise ValueError("Missing PINECONE_API_KEY in .env.")

    config = load_config()
    collection = create_vector_collection(config)
    data = collection.get(include=["embeddings", "documents", "metadatas"])

    ids = data["ids"]
    embeddings = data["embeddings"]
    documents = data["documents"]
    metadatas = data["metadatas"]
    if not ids:
        raise ValueError("No records found in ChromaDB to upload.")

    dimension = len(embeddings[0])
    pc = Pinecone(api_key=api_key)

    existing_names = {idx.name for idx in pc.list_indexes()}
    if index_name not in existing_names:
        print(f"Creating Pinecone index '{index_name}' (dim={dimension}, cosine)...")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)

    index = pc.Index(index_name)
    total = len(ids)
    print(f"Upserting {total} vectors to '{index_name}' in batches of {batch_size}...")

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        vectors = []
        for idx in range(start, end):
            meta = dict(metadatas[idx] or {})
            meta["text"] = documents[idx] or ""
            vectors.append(
                {
                    "id": str(ids[idx]),
                    "values": [float(x) for x in embeddings[idx]],
                    "metadata": meta,
                }
            )
        index.upsert(vectors=vectors)
        print(f"  Uploaded {end}/{total}")

    time.sleep(2)
    stats = index.describe_index_stats()
    print("Pinecone index stats:", stats)


if __name__ == "__main__":
    upload_to_pinecone()
