"""
Shared data models — these cross the MCP wire as JSON.
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


SourceKind = Literal["plaintext", "markdown", "wikitext"]


class Source(BaseModel):
    """Input to the chunker.

    ``primary_value`` is the taxonomy key this source belongs to (e.g. a
    character slug, an author name, an era identifier). Every chunk derived
    from this source inherits this value for filtered retrieval.
    """
    kind: SourceKind
    content: str
    primary_value: str = Field(
        description="Taxonomy value this source belongs to, e.g. 'luna-lovegood'",
    )
    source_url: Optional[str] = None
    license: Optional[str] = None


class Chunk(BaseModel):
    """Output of the chunker. Tags are added later by the tagger."""
    chunk_id: str = Field(
        description="Unique id, e.g. 'luna-lovegood/biography-early-life-001'",
    )
    primary_value: str
    text: str
    word_count: int
    section_path: list[str] = Field(
        default_factory=list,
        description="Hierarchy of section headings this chunk sits under, top-down",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Secondary tags assigned by the tagger (empty until tagged)",
    )
    source_url: Optional[str] = None
    license: Optional[str] = None


class Taxonomy(BaseModel):
    """Describes how chunks are indexed + tagged."""
    primary_key: str = Field(
        description="Metadata field that partitions the corpus (e.g. 'character')",
        examples=["character", "author", "era"],
    )
    primary_values: list[str] = Field(min_length=1, max_length=100)
    secondary_tags: list[str] = Field(
        min_length=5, max_length=60,
        description="Controlled vocabulary of tags each chunk can receive (2-4 per chunk)",
    )


class CorpusHandle(BaseModel):
    """Opaque identifier returned by build_taxonomic_corpus, passed to
    query_taxonomic_corpus. Callers hold onto it between calls."""
    collection_name: str
    chunk_count: int
    taxonomy: Taxonomy


class RetrievedChunk(BaseModel):
    """Output of query_taxonomic_corpus — a chunk plus its similarity score."""
    chunk: Chunk
    score: float
