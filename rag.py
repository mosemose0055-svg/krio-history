"""End-to-end RAG pipeline: query rewriting, ChromaDB retrieval, LLM reranking, and answer generation."""

import json
import os
import re
import time

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from litellm import completion
from litellm.exceptions import InternalServerError, RateLimitError, ServiceUnavailableError
from pydantic import ValidationError

from clients import configure_litellm, create_vector_collection
from config import load_config
from models import RankOrder, Result

RETRIEVAL_K = 8
ANSWER_TOP_K = 5
RERANK_PREVIEW_CHARS = 300

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant answering questions based on the provided knowledge base.
Use the following context extracts to answer the user's question accurately and concisely.
If the answer is not contained in the context, say that you don't know rather than guessing.

Context:
{context}
"""

config = load_config()
configure_litellm(config)
MODEL = config.language_model
collection = create_vector_collection(config)
_embedder = DefaultEmbeddingFunction()

_pinecone_index = None
if os.getenv("PINECONE_API_KEY"):
    from pinecone import Pinecone

    _pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    _pinecone_index = _pc.Index(os.getenv("PINECONE_INDEX_NAME", "sierra-leone-history"))


def _call_completion(**kwargs):
    """Call LiteLLM completion with exponential backoff on transient 503/429 errors."""
    delays = (1.0, 2.0, 4.0)
    for attempt, delay in enumerate(delays):
        try:
            return completion(**kwargs)
        except (ServiceUnavailableError, RateLimitError, InternalServerError):
            if attempt == len(delays) - 1:
                raise
            time.sleep(delay)
    return completion(**kwargs)


def fetch_context_unranked(question: str, k: int = RETRIEVAL_K) -> list[Result]:
    """Retrieve the top k unranked document chunks from Pinecone (or ChromaDB fallback)."""
    query_embedding = list(map(float, _embedder([question])[0]))
    if _pinecone_index is not None:
        res = _pinecone_index.query(vector=query_embedding, top_k=k, include_metadata=True)
        out: list[Result] = []
        for match in res.get("matches", []):
            meta = dict(match.get("metadata") or {})
            text = str(meta.pop("text", ""))
            out.append(
                Result(
                    page_content=text,
                    metadata={str(key): str(val) for key, val in meta.items()},
                )
            )
        return out

    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    return [Result(page_content=doc, metadata=meta) for doc, meta in zip(documents, metadatas)]


def rerank(question: str, chunks: list[Result]) -> list[Result]:
    """Rerank retrieved document chunks by relevance to the user's question using an LLM."""
    if not chunks:
        return []

    system_prompt = (
        "You are a document reranker.\n"
        "You are provided with a question and a list of relevant chunks of text "
        "from a query of a knowledge base.\n"
        "The chunks are provided in the order they were retrieved; this should be "
        "approximately ordered by relevance, but you may need to reorder them.\n"
        "You must rank order the provided chunks by relevance to the question, "
        "with the most relevant chunk first and the least relevant chunk last. "
        "Include every provided chunk in your ranking."
    )

    user_prompt = (
        f"The user has asked the following question:\n\n{question}\n\n"
        "Order all the chunks of text by relevance to the question, "
        "from most relevant to least relevant. "
        "Reply only with the ranked chunk IDs, nothing else.\n\n"
        "Here are the chunks:\n\n"
    )
    for index, chunk in enumerate(chunks, start=1):
        preview = chunk.page_content[:RERANK_PREVIEW_CHARS].strip()
        if len(chunk.page_content) > RERANK_PREVIEW_CHARS:
            preview += "..."
        user_prompt += f"# CHUNK ID: {index}:\n\n{preview}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = _call_completion(
        model=MODEL,
        messages=messages,
        response_format=RankOrder,
        max_tokens=256,
    )
    reply = (response.choices[0].message.content or "").strip()
    order = _parse_rank_order(reply)
    if not order:
        return chunks
    valid_indices = [i - 1 for i in order if 1 <= i <= len(chunks)]
    seen = set(valid_indices)
    remaining = [idx for idx in range(len(chunks)) if idx not in seen]
    return [chunks[idx] for idx in valid_indices + remaining]


def _parse_rank_order(reply: str) -> list[int]:
    """Parse RankOrder JSON from an LLM reply, falling back to regex extraction or empty list."""
    if not reply:
        return []
    try:
        return RankOrder.model_validate_json(reply).order
    except (ValidationError, ValueError):
        pass

    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return RankOrder.model_validate(data).order
        except (json.JSONDecodeError, ValidationError, ValueError):
            pass

    return [int(num) for num in re.findall(r"\b\d+\b", reply)]


def fetch_context(
    question: str,
    use_rerank: bool = True,
    top_k: int = ANSWER_TOP_K,
) -> list[Result]:
    """Retrieve relevant document chunks and optionally rerank them, returning top_k."""
    if not use_rerank:
        return fetch_context_unranked(question, k=top_k)
    chunks = fetch_context_unranked(question)
    return rerank(question, chunks)[:top_k]


def make_rag_messages(
    question: str, history: list[dict[str, str]], chunks: list[Result]
) -> list[dict[str, str]]:
    """Build chat messages for RAG by injecting retrieved chunk context into SYSTEM_PROMPT."""
    context = "\n\n".join(
        f"Extract from {chunk.metadata.get('source', 'unknown')}:\n{chunk.page_content}"
        for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


def rewrite_query(
    question: str, history: list[dict[str, str]] | None = None
) -> str:
    """Rewrite the user's question into a concise, specific knowledge-base search query."""
    history = history or []
    message = (
        "You are in a conversation with a user, answering questions about the knowledge base.\n"
        "You are about to look up information in a knowledge base to answer the user's question.\n\n"
        f"This is the history of your conversation so far:\n{history}\n\n"
        f"And this is the user's current question:\n{question}\n\n"
        "Respond only with a short, specific search query that resolves any ambiguity or "
        "references to previous messages and is most likely to surface relevant content "
        "from the knowledge base. Return only the refined search query, with no explanations "
        "or additional text."
    )
    response = _call_completion(
        model=MODEL,
        messages=[{"role": "system", "content": message}],
    )
    return (response.choices[0].message.content or question).strip()


def answer_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    use_rerank: bool = True,
    top_k: int = ANSWER_TOP_K,
) -> tuple[str, list[Result]]:
    """Answer a user's question using query rewriting, optional reranking, and LLM generation."""
    history = history or []
    query = rewrite_query(question, history) if history else question
    chunks = fetch_context(query, use_rerank=use_rerank, top_k=top_k)
    messages = make_rag_messages(question, history, chunks)
    response = _call_completion(model=MODEL, messages=messages)
    return response.choices[0].message.content or "", chunks
