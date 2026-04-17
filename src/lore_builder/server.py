"""
FastMCP server exposing lore-builder tools.
===========================================

Two tools in v0.1:
  - chunk_document     — split a text into size-banded, section-aware chunks
  - tag_chunks_tool    — assign controlled-vocab tags to chunks via LLM

Run::

    python -m lore_builder.server

Install in Claude Desktop::

    claude mcp add lore-builder -- python -m lore_builder.server

Environment:
    GEMINI_API_KEY or GOOGLE_API_KEY  — required for tag_chunks_tool
"""

from __future__ import annotations

from typing import Annotated, Optional

from fastmcp import FastMCP
from pydantic import Field

from .chunker import chunk_source, DEFAULT_SIZE_BAND
from .models import Chunk, Source
from .tagger import tag_chunks as _tag_chunks, GeminiLLM


mcp = FastMCP(
    name="lore-builder",
    instructions=(
        "Build a taxonomy-aware RAG corpus from structured source documents. "
        "Supports wikitext (Wikipedia, Fandom), markdown, and plaintext. "
        "Chunks respect section boundaries and sentence boundaries; each "
        "chunk carries a primary_value (character, author, era...) so "
        "downstream retrieval can be filtered by that field. Use tag_chunks "
        "to assign controlled-vocabulary tags for post-retrieval ranking. "
        "Best for character-, era-, or author-partitioned corpora where "
        "filtered retrieval matters."
    ),
)


# ---------------------------------------------------------------------------
# Tool: chunk_document
# ---------------------------------------------------------------------------

@mcp.tool()
def chunk_document(
    content: Annotated[
        str,
        Field(description="Raw document text. Format depends on kind."),
    ],
    kind: Annotated[
        str,
        Field(description="One of: 'wikitext', 'markdown', 'plaintext'."),
    ],
    primary_value: Annotated[
        str,
        Field(
            description=(
                "The taxonomy value this document belongs to, e.g. a character "
                "slug 'luna-lovegood' or author name 'tolkien'. Every chunk "
                "inherits this value for later filtered retrieval."
            ),
        ),
    ],
    min_words: Annotated[int, Field(ge=50, le=2000)] = DEFAULT_SIZE_BAND[0],
    max_words: Annotated[int, Field(ge=50, le=2000)] = DEFAULT_SIZE_BAND[1],
    source_url: Annotated[
        Optional[str],
        Field(description="Citation URL. Carried on every resulting chunk."),
    ] = None,
    license: Annotated[
        Optional[str],
        Field(description="License string (e.g. 'CC-BY-SA-3.0'). Carried on every chunk."),
    ] = None,
    skip_sections: Annotated[
        Optional[list[str]],
        Field(description="Section titles to drop (case-insensitive). Use ['references', 'see also']."),
    ] = None,
    keep_sections: Annotated[
        Optional[list[str]],
        Field(
            description=(
                "If set, only chunks from these top-level sections are kept. "
                "Case-insensitive. Mutually compatible with skip_sections."
            ),
        ),
    ] = None,
) -> list[Chunk]:
    """
    Split a document into size-banded, section-aware chunks.

    Returns a list of Chunks ready to be tagged and/or ingested into a
    vector store. Chunks never span a heading boundary, never split
    mid-sentence, and fall in the range ``[min_words, max_words]``.

    Typical size_band values:
      - (200, 400) — default, suitable for most RAG use cases
      - (100, 250) — tighter, better when context window is precious
      - (400, 800) — wider, for richer chunks when retrieval precision matters less
    """
    source = Source(
        kind=kind,  # Pydantic validates this is one of the three literals
        content=content,
        primary_value=primary_value,
        source_url=source_url,
        license=license,
    )
    chunks = chunk_source(
        source=source,
        size_band=(min_words, max_words),
        skip_sections=set(skip_sections) if skip_sections else None,
        keep_sections=set(keep_sections) if keep_sections else None,
    )
    return chunks


# ---------------------------------------------------------------------------
# Tool: tag_chunks
# ---------------------------------------------------------------------------

@mcp.tool(name="tag_chunks")
async def tag_chunks_tool(
    chunks: Annotated[
        list[Chunk],
        Field(description="Chunks to tag (typically from chunk_document)."),
    ],
    vocabulary: Annotated[
        list[str],
        Field(
            min_length=5,
            max_length=60,
            description=(
                "Controlled tag vocabulary. Tags not in this list are silently "
                "dropped. 20-40 tags is the usable range; fewer = brittle, "
                "more = LLM can't hold them all."
            ),
        ),
    ],
    instruction: Annotated[
        str,
        Field(
            description=(
                "One-sentence framing of the tagging task, written to the LLM. "
                "Default works for 'life-theme' tagging of character-focused "
                "prose. Override for other domains (e.g. 'You are a music "
                "historian tagging liner notes...')."
            ),
        ),
    ] = (
        "You are a literary analyst. Assign 2-4 thematic tags that capture "
        "the emotional, psychological, or ethical territory each passage "
        "explores."
    ),
    model: Annotated[
        str,
        Field(description="Gemini model id. Cheap default: 'gemini-2.5-flash-lite'."),
    ] = "gemini-2.5-flash-lite",
    batch_size: Annotated[
        int,
        Field(ge=1, le=25, description="Chunks per LLM call. Bigger = cheaper but risk context overflow."),
    ] = 10,
    extra_rules: Annotated[
        Optional[str],
        Field(description="Domain-specific extra rule sentence appended to the prompt's rule list."),
    ] = None,
) -> list[Chunk]:
    """
    Tag each chunk with 2-4 values from a controlled vocabulary via Gemini.

    Returns new Chunks with ``tags`` populated. Purely factual chunks come
    back with ``tags=[]`` — filter those downstream if they're noise for
    your use case.

    Cost: ~$0.04 per 1000 chunks at Gemini 2.5 Flash-lite default pricing.

    Requires: GEMINI_API_KEY or GOOGLE_API_KEY environment variable.
    """
    return await _tag_chunks(
        chunks=chunks,
        vocabulary=vocabulary,
        instruction=instruction,
        llm=GeminiLLM(model=model),
        batch_size=batch_size,
        extra_rules=extra_rules or "",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for the ``lore-builder`` console script."""
    mcp.run()


if __name__ == "__main__":
    main()
