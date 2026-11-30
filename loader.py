"""Custom document directory loader inspired by LangChain's DirectoryLoader."""

from pathlib import Path

from config import load_config

KNOWLEDGE_BASE_PATH: Path = load_config().knowledge_base_dir


def fetch_documents() -> list[dict[str, str]]:
    """Load all Markdown documents from subdirectories of KNOWLEDGE_BASE_PATH.

    Iterates through each immediate subdirectory in the knowledge base,
    recursively searches for `.md` files using UTF-8 encoding, and returns
    a list of dictionaries containing `type`, `source`, and `text`.
    """
    documents: list[dict[str, str]] = []

    if not KNOWLEDGE_BASE_PATH.exists():
        print(f"Knowledge base directory not found: {KNOWLEDGE_BASE_PATH}")
        return documents

    for doc_type_dir in KNOWLEDGE_BASE_PATH.iterdir():
        if not doc_type_dir.is_dir():
            continue

        doc_type = doc_type_dir.name
        for md_file in doc_type_dir.rglob("*.md"):
            with md_file.open("r", encoding="utf-8") as file:
                text = file.read()

            documents.append(
                {
                    "type": doc_type,
                    "source": md_file.as_posix(),
                    "text": text,
                }
            )

    print(f"Total documents loaded: {len(documents)}")
    return documents
