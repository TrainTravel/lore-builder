"""
Size-banded, section-aware, sentence-aligned chunker.
=====================================================

Supports three source kinds:
  - wikitext:  MediaWiki markup (Wikipedia, Fandom, etc.)
  - markdown:  ``#``/``##`` headings, standard prose
  - plaintext: ALL-CAPS or Title-Case heading lines (optional), prose otherwise

All three paths produce ``Chunk`` objects with the same shape. Chunks are:
  1. Split at heading boundaries (never span a heading)
  2. Further split within a section to stay in the target word band
  3. Split on sentence boundaries (never mid-sentence)

The three key design decisions — see learning_rag_chunking.md for the full
rationale — are size consistency, topical coherence, and readability of
each chunk in isolation.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from .models import Chunk, Source


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

DEFAULT_SIZE_BAND: tuple[int, int] = (200, 400)
_DROP_SHORT_SECTION_WORDS = 60
_DROP_TAIL_CHUNK_WORDS    = 80


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_source(
    source: Source,
    size_band: tuple[int, int] = DEFAULT_SIZE_BAND,
    skip_sections: Optional[set[str]] = None,
    keep_sections: Optional[set[str]] = None,
) -> list[Chunk]:
    """Split a ``Source`` into ``Chunk`` objects.

    Args:
        source: the input document, wrapped with ``primary_value`` + licensing.
        size_band: (min_words, max_words) target per chunk.
        skip_sections: lowercase section titles to drop (e.g. ``{"references"}``).
        keep_sections: if set, only these top-level sections are kept.

    Raises:
        ValueError: on unsupported ``source.kind`` or invalid size band.
    """
    lo, hi = size_band
    if not (lo > 0 and hi > lo):
        raise ValueError(f"invalid size_band {size_band}; expect (lo, hi) with 0 < lo < hi")

    if source.kind == "wikitext":
        sections = _parse_wikitext_sections(source.content)
        render = _render_wikitext
    elif source.kind == "markdown":
        sections = _parse_markdown_sections(source.content)
        render = _render_identity
    elif source.kind == "plaintext":
        sections = _parse_plaintext_sections(source.content)
        render = _render_identity
    else:  # pragma: no cover — Pydantic guards this
        raise ValueError(f"unsupported source kind: {source.kind}")

    skip_sections = {s.lower() for s in (skip_sections or set())}
    keep_sections = {s.lower() for s in (keep_sections or set())} or None

    chunks: list[Chunk] = []
    for section in sections:
        if not _is_section_allowed(section.path, skip_sections, keep_sections):
            continue
        plain = render(section.text).strip()
        if len(plain.split()) < _DROP_SHORT_SECTION_WORDS:
            continue
        section_slug = "-".join(_slugify(p) for p in section.path) or "top"
        for i, chunk_text in enumerate(_chunk_by_words(plain, lo, hi), start=1):
            chunk_id = f"{source.primary_value}/{section_slug}-{i:03d}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                primary_value=source.primary_value,
                text=chunk_text,
                word_count=len(chunk_text.split()),
                section_path=section.path,
                source_url=source.source_url,
                license=source.license,
            ))
    return chunks


# ---------------------------------------------------------------------------
# Section parsing — per source kind
# ---------------------------------------------------------------------------

class _Section:
    __slots__ = ("path", "text")

    def __init__(self, path: list[str], text: str) -> None:
        self.path = path
        self.text = text


_WIKITEXT_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$",       re.MULTILINE)


def _parse_wikitext_sections(raw: str) -> list[_Section]:
    return _parse_heading_based(raw, _WIKITEXT_HEADING_RE, level_fn=lambda m: len(m.group(1)))


def _parse_markdown_sections(raw: str) -> list[_Section]:
    return _parse_heading_based(raw, _MARKDOWN_HEADING_RE, level_fn=lambda m: len(m.group(1)))


def _parse_plaintext_sections(raw: str) -> list[_Section]:
    """Very simple: no headings → one section.

    If the text has ALL-CAPS lines surrounded by blank lines, treat those
    as level-1 headings. Good enough for Gutenberg-style books; caller
    can always pre-process if they need more.
    """
    # Cheap heading detection: all-caps line >= 3 words, alone on its line
    heading_re = re.compile(
        r"(?m)^[ \t]*([A-Z][A-Z\d\- ]{5,})[ \t]*$",
    )
    # Only treat as heading if it appears on its own line (blank line either side)
    sections: list[_Section] = []
    matches = [m for m in heading_re.finditer(raw) if _is_isolated_line(raw, m)]
    if not matches:
        return [_Section(path=[], text=raw)]

    if matches[0].start() > 0:
        sections.append(_Section(path=[], text=raw[:matches[0].start()]))
    for idx, m in enumerate(matches):
        title = m.group(1).strip().title()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        sections.append(_Section(path=[title], text=raw[start:end]))
    return sections


def _parse_heading_based(raw: str, regex: re.Pattern, level_fn) -> list[_Section]:
    """Shared heading-tree walker for wikitext + markdown."""
    matches = list(regex.finditer(raw))
    if not matches:
        return [_Section(path=[], text=raw)]

    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []

    if matches[0].start() > 0:
        sections.append(_Section(path=[], text=raw[:matches[0].start()]))

    for idx, m in enumerate(matches):
        level = level_fn(m)
        title = m.group(2).strip()
        # Trim common inline templates from titles (wikitext)
        title = re.sub(r"\{\{[^}]*\}\}", "", title).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        sections.append(_Section(path=[t for _, t in stack], text=raw[start:end]))
    return sections


def _is_isolated_line(raw: str, m: re.Match) -> bool:
    """True if the match's line has a blank-ish line before AND after."""
    start, end = m.start(), m.end()
    before = raw.rfind("\n", 0, start)
    after  = raw.find("\n", end)
    pre_line  = raw[before + 1 : start] if before >= 0 else raw[:start]
    post_line = raw[end : after] if after >= 0 else raw[end:]
    return pre_line.strip() == "" and post_line.strip() == ""


# ---------------------------------------------------------------------------
# Render — per source kind
# ---------------------------------------------------------------------------

_REF_RE       = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_REF_SELF_RE  = re.compile(r"<ref[^>]*/\s*>",     re.IGNORECASE)
_COMMENT_RE   = re.compile(r"<!--.*?-->",         re.DOTALL)
_WS_RE        = re.compile(r"[ \t]+")
_BLANK_RE     = re.compile(r"\n{3,}")
_IMAGE_RESIDUE_RE = re.compile(
    r"^\s*(?:\d+px\||thumb\||left\||right\||center\||border\|)+[^\n]*$",
    re.MULTILINE,
)


def _render_wikitext(raw: str) -> str:
    """Strip wikitext markup → plain text. Safe on any input string.

    Depends on ``mwparserfromhell``. Image/File wikilinks are dropped
    entirely (their captions bleed through strip_code otherwise); category
    links are dropped; refs and HTML comments are nuked pre-parse.
    """
    import mwparserfromhell  # imported lazily so pure-plaintext users don't pay

    cleaned = _REF_RE.sub("", raw)
    cleaned = _REF_SELF_RE.sub("", cleaned)
    cleaned = _COMMENT_RE.sub("", cleaned)
    wikicode = mwparserfromhell.parse(cleaned)

    for link in list(wikicode.filter_wikilinks()):
        title = str(link.title).strip().lower()
        if title.startswith(("file:", "image:", "category:")):
            try:
                wikicode.remove(link)
            except ValueError:
                pass

    plain = wikicode.strip_code(normalize=True, collapse=True)
    plain = _IMAGE_RESIDUE_RE.sub("", plain)
    plain = _strip_infobox_residue(plain)
    plain = _WS_RE.sub(" ", plain)
    plain = _BLANK_RE.sub("\n\n", plain)
    return plain.strip()


def _render_identity(raw: str) -> str:
    """Markdown + plaintext need no wire-format stripping — just whitespace norm."""
    return _BLANK_RE.sub("\n\n", _WS_RE.sub(" ", raw)).strip()


def _strip_infobox_residue(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            out.append("")
            continue
        if s.startswith(("|", "{{", "}}", "Category:")):
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Chunk splitting — sentence-aware, word-budget
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def _split_sentences(text: str) -> list[str]:
    joined = re.sub(r"\s*\n\s*", " ", text)
    return [s.strip() for s in _SENTENCE_RE.split(joined) if s.strip()]


def _chunk_by_words(text: str, lo: int, hi: int) -> Iterable[str]:
    sentences = _split_sentences(text)
    mid_target = lo + (hi - lo) // 2
    buf: list[str] = []
    buf_wc = 0
    for sent in sentences:
        wc = len(sent.split())
        if buf and buf_wc + wc > hi:
            yield " ".join(buf)
            buf, buf_wc = [], 0
        buf.append(sent)
        buf_wc += wc
        if buf_wc >= mid_target:
            yield " ".join(buf)
            buf, buf_wc = [], 0
    if buf_wc >= _DROP_TAIL_CHUNK_WORDS:
        yield " ".join(buf)


# ---------------------------------------------------------------------------
# Section filtering
# ---------------------------------------------------------------------------

def _is_section_allowed(
    path: list[str],
    skip: set[str],
    keep: Optional[set[str]],
) -> bool:
    """Skip list applies at any depth; keep list (if provided) must match top-level."""
    lowered = [p.lower() for p in path]
    if any(p in skip for p in lowered):
        return False
    if keep is None:
        return True
    return bool(lowered) and lowered[0] in keep


def _slugify(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s or "section"
