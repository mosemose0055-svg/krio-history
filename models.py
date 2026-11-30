"""Custom Pydantic document data models inspired by LangChain's Document class."""

from pydantic import BaseModel, Field


class Source(BaseModel):
    """Reference source for a historical knowledge base document."""

    title: str
    type: str
    url: str | None = None


class DocumentMetadata(BaseModel):
    """Structured metadata describing a Sierra Leone history document."""

    title: str
    year_start: int
    year_end: int
    period: str
    category: str
    location: list[str] = Field(default_factory=list)
    key_people: list[str] = Field(default_factory=list)
    summary: str
    sources: list[Source] = Field(default_factory=list)
    historical_confidence: str
    status: str


class Document(BaseModel):
    """Custom document model inspired by LangChain's Document class."""

    page_content: str
    metadata: DocumentMetadata


class Result(BaseModel):
    """Processed chunk ready for vector storage and retrieval."""

    page_content: str
    metadata: dict[str, str]


class Chunk(BaseModel):
    """Single semantic chunk returned by the LLM."""

    headline: str = Field(description="A brief heading for this chunk, a few words long.")
    summary: str = Field(description="A few sentences summarizing the content of this chunk.")
    original_text: str = Field(description="The original text of this chunk from the document.")

    def as_result(self, document: dict[str, str]) -> Result:
        """Convert this chunk into a Result object with source and type metadata."""
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(
            page_content=f"{self.headline}\n\n{self.summary}\n\n{self.original_text}",
            metadata=metadata,
        )


class Chunks(BaseModel):
    """Structured list of semantic chunks for a document."""

    chunks: list[Chunk]


class RankOrder(BaseModel):
    """Relevance ranking of retrieved document chunks by chunk ID."""

    order: list[int] = Field(
        description=(
            "The order of relevance of chunks, from most relevant to least relevant, "
            "by chunk id number"
        )
    )
