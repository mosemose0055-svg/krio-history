"""Prompt generation and LLM chunking utilities for semantic document chunking."""

import json
import time
from pathlib import Path

import litellm
from pydantic import ValidationError
from tqdm import tqdm

from config import load_config
from models import Chunks, Result

_config = load_config()
AVERAGE_CHUNK_SIZE: int = _config.average_chunk_size
MODEL: str = _config.language_model
CHUNKS_CACHE_PATH: Path = _config.persistent_db_dir / "chunks_cache.json"


def make_prompt(document: dict[str, str]) -> str:
    """Generate an LLM prompt to split a document into overlapping semantic chunks."""
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1

    return f"""You take a document and you split the document into overlapping chunks for a Knowledge Base.

The document is from the company's knowledge base and is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company's knowledge base.
You should divide up the document as you see fit, being sure that the entire document is returned across the chunks - don't leave anything out.
This document should probably be split into around {how_many} chunks, but this is just a rough guide, not a strict limit - feel free to split it into more or fewer chunks if it makes sense.
There should be overlap between the chunks as appropriate; typically around 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Your response should include these three fields for every chunk:
- headline
- summary
- original_text

Here is the document:

{document["text"]}

Respond with the chunks."""


def make_messages(document: dict[str, str]) -> list[dict[str, str]]:
    """Build standard chat-completion messages for semantic chunking."""
    return [
        {
            "role": "user",
            "content": make_prompt(document),
        }
    ]


def _split_text_in_half(text: str, overlap: int = 250) -> tuple[str, str]:
    """Split long text into two overlapping halves near a newline boundary."""
    mid = len(text) // 2
    split_at = text.rfind("\n", 0, mid + 200)
    if split_at <= 0:
        split_at = mid
    first_half = text[:split_at]
    second_start = max(0, split_at - overlap)
    second_half = text[second_start:]
    return first_half, second_half


def _complete_with_backoff(completion_kwargs: dict[str, object]) -> object:
    """Call litellm.completion with exponential backoff on transient 503/429 errors."""
    for attempt in range(5):
        try:
            return litellm.completion(**completion_kwargs)
        except Exception as exc:
            err_text = str(exc)
            is_transient = "503" in err_text or "429" in err_text or "UNAVAILABLE" in err_text
            if not is_transient or attempt == 4:
                raise
            delay = 5 * (2 ** attempt)
            time.sleep(delay)


def process_document(document: dict[str, str]) -> list[Result]:
    """Split a document into semantic chunks using LiteLLM and return Result objects."""
    messages = make_messages(document)
    completion_kwargs: dict[str, object] = {
        "model": MODEL,
        "messages": messages,
        "response_format": Chunks,
        "max_tokens": 3072,
    }
    if _config.llm_api_base:
        completion_kwargs["api_base"] = _config.llm_api_base
    if _config.llm_api_key:
        completion_kwargs["api_key"] = _config.llm_api_key

    try:
        response = _complete_with_backoff(completion_kwargs)
        reply = response.choices[0].message.content
        chunks = Chunks.model_validate_json(reply).chunks
        return [chunk.as_result(document) for chunk in chunks]
    except ValidationError:
        text = document["text"]
        if len(text) > 1500:
            first_half, second_half = _split_text_in_half(text)
            part_1 = {**document, "text": first_half}
            part_2 = {**document, "text": second_half}
            return process_document(part_1) + process_document(part_2)
        try:
            retry_kwargs = {**completion_kwargs, "temperature": 0.1, "frequency_penalty": 0.3}
            response = _complete_with_backoff(retry_kwargs)
            reply = response.choices[0].message.content
            chunks = Chunks.model_validate_json(reply).chunks
            return [chunk.as_result(document) for chunk in chunks]
        except ValidationError:
            return [
                Result(
                    page_content=text.strip(),
                    metadata={"source": document["source"], "type": document["type"]},
                )
            ]


def create_chunks(
    documents: list[dict[str, str]],
    cache_path: Path = CHUNKS_CACHE_PATH,
) -> list[Result]:
    """Process all documents, using cached chunks on disk when available."""
    cache: dict[str, list[dict]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    chunks: list[Result] = []
    cache_hits = 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    for document in tqdm(documents):
        source = document["source"]
        if source in cache:
            doc_chunks = [Result.model_validate(item) for item in cache[source]]
            cache_hits += 1
        else:
            doc_chunks = process_document(document)
            cache[source] = [chunk.model_dump() for chunk in doc_chunks]
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

        chunks.extend(doc_chunks)

    print(
        f"Created {len(chunks)} chunks from {len(documents)} documents "
        f"({cache_hits} from cache, {len(documents) - cache_hits} processed)."
    )
    return chunks
