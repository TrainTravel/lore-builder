"""Server-level tests — verify MCP tools are exposed and round-trip cleanly."""

from __future__ import annotations

import json
import pytest

from lore_builder.models import Source
from lore_builder.server import mcp, chunk_document
from lore_builder.tagger import tag_chunks as _tag_chunks
from tests.test_tagger import FakeLLM


def test_server_instantiates_with_name():
    """Server object loads without error and reports its name."""
    assert mcp.name == "lore-builder"


async def test_server_exposes_both_tools():
    """Both tools are registered. FastMCP 3.x's get_tool is async."""
    chunk_tool = await mcp.get_tool("chunk_document")
    tag_tool = await mcp.get_tool("tag_chunks")
    assert chunk_tool is not None
    assert tag_tool is not None
    assert chunk_tool.name == "chunk_document"
    assert tag_tool.name == "tag_chunks"


def test_chunk_document_tool_returns_chunks():
    """Direct call of the tool function — verifies the wiring to chunk_source."""
    doc = """\
# Biography

Jane grew up on a small farm by the sea. Her days were long but quiet.
She rose with the sun to feed the chickens and walk the dogs along the cliff.
The sea air shaped her lungs and her temperament in equal measure.
At fifteen she left for the city to study medicine — a path no one in her
family had taken before. Her mother cried at the station; her father,
who said less but felt more, simply pressed a compass into her palm.
"""
    chunks = chunk_document(
        content=doc,
        kind="markdown",
        primary_value="jane-smith",
        min_words=30,
        max_words=90,
    )
    assert len(chunks) > 0
    assert all(c.primary_value == "jane-smith" for c in chunks)
    assert all(c.tags == [] for c in chunks)       # tags filled later
    assert all("Biography" in c.section_path for c in chunks)


async def test_roundtrip_chunk_then_tag():
    """End-to-end: chunk a document, tag the chunks via a fake LLM."""
    doc = """\
# Biography

Marco left home at eighteen with nothing but a suitcase and a sense
of inevitable loss. He understood, even then, that every path forward
would be shadowed by the path he did not take. He grieved that absent
life in quiet moments — on trains, before sleep, walking cold streets.
The grief was not sharp but patient. He carried it as a man carries
his wedding ring. It was part of him now, and he had begun to love
it in the way one loves a scar.
"""
    chunks = chunk_document(
        content=doc,
        kind="markdown",
        primary_value="marco",
        min_words=30,
        max_words=100,
    )
    assert chunks, "chunker produced no chunks"

    # Now tag. FakeLLM returns a scripted response for the batch.
    vocab = ["grief", "loss", "identity", "family", "regret"]
    response = {str(i + 1): ["grief", "loss"] for i in range(len(chunks))}
    fake_llm = FakeLLM(responses=[response])
    tagged = await _tag_chunks(
        chunks=chunks,
        vocabulary=vocab,
        llm=fake_llm,
        batch_size=10,
    )
    assert all(c.tags == ["grief", "loss"] for c in tagged)
    # The fake recorded one call — a batch of N chunks
    assert len(fake_llm.calls) == 1
    assert "marco" in fake_llm.calls[0].lower()


def test_tool_signatures_survive_json_serialisation():
    """Everything that crosses the MCP wire is serialised JSON. Verify
    we can round-trip a typical output through json.dumps/loads without
    losing fidelity — catches any Chunk fields that aren't JSON-safe."""
    source = Source(
        kind="plaintext",
        content="A short example. " * 30,
        primary_value="test",
    )
    from lore_builder.chunker import chunk_source
    chunks = chunk_source(source, size_band=(30, 100))
    serialised = json.dumps([c.model_dump() for c in chunks])
    deserialised = json.loads(serialised)
    assert isinstance(deserialised, list)
    assert all("chunk_id" in c for c in deserialised)
    assert all(c["tags"] == [] for c in deserialised)
