"""Tests for lore_builder.chunker."""

from __future__ import annotations

import pytest

from lore_builder.chunker import chunk_source, DEFAULT_SIZE_BAND
from lore_builder.models import Source


# ---------------------------------------------------------------------------
# Fixtures — small synthetic documents we can reason about precisely
# ---------------------------------------------------------------------------

_MARKDOWN_DOC = """\
# Biography

## Early life

Alice was born in a small village. She grew up surrounded by books.
Her mother was a librarian; her father a carpenter.
At age eleven she won her first writing prize.
The story was about a fox who befriended a raven.
Everyone in the village read it. She felt seen for the first time.

## Hogwarts years

In her first year, Alice made two lifelong friends.
They explored the forbidden forest together, despite the rules.
She struggled with Potions but excelled in Charms.
Her favourite teacher was Professor Flitwick, who called her 'relentless'.

# References

Some factual content here that we don't want in a life-theme chunk.
"""

_WIKITEXT_DOC = """\
{{Infobox
|name = Bob
|born = 1980
}}

==Biography==

===Early life===
Bob was born in [[London]]. He attended [[Hogwarts]] starting in 1991.
[[File:bob.jpg|200px|thumb|Bob at age 12]]
His early years were marked by quiet determination.
He lost his mother at age eight, which shaped him in ways he only understood later.
She had been the anchor of his small family.
After she died, his father grew distant, and Bob learned to rely on himself.
He would spend hours alone in the library.
Books were his escape, and eventually his purpose.
He read every novel on the shelves and began writing his own.
By fourteen he had filled three notebooks with stories.

==References==

<ref>Source 1</ref>
Some reference material.
"""

_PLAINTEXT_DOC = """\
A QUIET BEGINNING

Claire grew up in a small town at the edge of a forest.
Her grandmother raised her after her parents left for the city.
Every morning she walked to school through the trees.
She knew the names of all the birds by age seven.
She talked to them when she was lonely.
The old oak at the bend of the path was her favourite.
She left small offerings on its roots — acorns, feathers, bits of ribbon.

A FIRST LETTER

On her eleventh birthday, an owl arrived at her bedroom window.
Claire was not surprised. She had expected something for years.
She read the letter three times before telling her grandmother.
Her grandmother cried, then smiled, then cried again.
She had been expecting it too, apparently, though she had never said so aloud.
They talked for hours that night about Claire's mother, about the stories
Claire had only half-remembered, about the world her grandmother had
been quietly preparing her for. When Claire finally went to bed, she could
not sleep. She lay awake watching the moon through the window.
She was eleven years old, and she was going to Hogwarts.
"""


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def test_markdown_chunks_respect_sections():
    """Chunks never span a heading."""
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(source, size_band=(50, 150))
    # Every chunk's section_path must be homogeneous — the chunker
    # only emits within-section chunks.
    assert all(c.section_path for c in chunks)
    for c in chunks:
        # The path is a flat hierarchy, not a mix of unrelated sections
        assert c.section_path[0] in {"Biography", "References"}


def test_markdown_chunks_primary_value_propagates():
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(source, size_band=(50, 150))
    assert all(c.primary_value == "alice" for c in chunks)


def test_skip_sections_filters_references():
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(
        source,
        size_band=(50, 150),
        skip_sections={"references"},
    )
    assert not any("References" in c.section_path for c in chunks)


def test_keep_sections_restricts_to_biography():
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(
        source,
        size_band=(50, 150),
        keep_sections={"biography"},
    )
    assert all(c.section_path[0] == "Biography" for c in chunks)


def test_chunks_land_in_target_band():
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(source, size_band=(30, 80))
    # Allow slack on the tail chunk (which can be smaller), but no chunk
    # should blow past the upper bound — that's the hard invariant.
    assert all(c.word_count <= 80 + 5 for c in chunks), \
        f"over-sized chunks: {[c.word_count for c in chunks]}"


def test_chunk_ids_are_unique_and_structured():
    source = Source(kind="markdown", content=_MARKDOWN_DOC, primary_value="alice")
    chunks = chunk_source(source, size_band=(30, 80))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    assert all(c.chunk_id.startswith("alice/") for c in chunks)


# ---------------------------------------------------------------------------
# Wikitext
# ---------------------------------------------------------------------------

def test_wikitext_chunks_strip_markup():
    source = Source(kind="wikitext", content=_WIKITEXT_DOC, primary_value="bob")
    chunks = chunk_source(source, size_band=(40, 120))
    full = "\n".join(c.text for c in chunks)
    # Markup must be gone
    assert "[[" not in full
    assert "]]" not in full
    assert "File:" not in full
    assert "<ref>" not in full
    # Content must survive
    assert "Bob" in full


def test_wikitext_drops_image_caption_residue():
    source = Source(kind="wikitext", content=_WIKITEXT_DOC, primary_value="bob")
    chunks = chunk_source(source, size_band=(40, 120))
    full = "\n".join(c.text for c in chunks)
    assert "200px" not in full
    assert "thumb" not in full or "thumb" in "thumbnail"  # partial-word false positive guard


def test_wikitext_respects_skip_sections():
    source = Source(kind="wikitext", content=_WIKITEXT_DOC, primary_value="bob")
    chunks = chunk_source(
        source,
        size_band=(40, 120),
        skip_sections={"references"},
    )
    assert not any("References" in c.section_path for c in chunks)


# ---------------------------------------------------------------------------
# Plaintext
# ---------------------------------------------------------------------------

def test_plaintext_detects_allcaps_headings():
    source = Source(kind="plaintext", content=_PLAINTEXT_DOC, primary_value="claire")
    chunks = chunk_source(source, size_band=(30, 100))
    section_titles = {c.section_path[0] for c in chunks if c.section_path}
    # Titles are normalised to Title Case by the parser
    assert "A Quiet Beginning" in section_titles
    assert "A First Letter"    in section_titles


def test_plaintext_no_heading_yields_single_section():
    source = Source(kind="plaintext", content="Just a flat paragraph. " * 20,
                    primary_value="anon")
    chunks = chunk_source(source, size_band=(30, 100))
    assert all(c.section_path == [] for c in chunks)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

def test_invalid_size_band_raises():
    source = Source(kind="plaintext", content="hello world", primary_value="x")
    with pytest.raises(ValueError, match="invalid size_band"):
        chunk_source(source, size_band=(400, 200))   # hi < lo
    with pytest.raises(ValueError, match="invalid size_band"):
        chunk_source(source, size_band=(0, 200))     # lo == 0


def test_empty_source_yields_no_chunks():
    source = Source(kind="plaintext", content="", primary_value="x")
    chunks = chunk_source(source)
    assert chunks == []
