"""
Harry Potter characters — end-to-end lore-builder example.
===========================================================

Takes three pre-scraped HP Fandom wiki pages (Luna Lovegood, Neville
Longbottom, Draco Malfoy) and runs them through the ``lore-builder``
pipeline:

    raw wikitext
         ↓  chunk_source(kind="wikitext", ...)
    section-aware, size-banded chunks
         ↓  tag_chunks(vocabulary, ...)
    tagged chunks ready for any vector store

Demonstrates lore-builder as a *consumer* would use it — no knowledge
of the harry-potter-agent project; pure ``import lore_builder``.

Usage::

    # Chunking only — fast, no API key needed
    python examples/hp_characters.py --no-tag

    # Full pipeline with Gemini tagging
    export GEMINI_API_KEY=...
    python examples/hp_characters.py

Output: ``examples/out/hp_characters_tagged.jsonl``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

from lore_builder.chunker import chunk_source
from lore_builder.models import Chunk, Source
from lore_builder.tagger import tag_chunks, GeminiLLM


DATA_DIR = Path(__file__).parent / "data"
OUT_PATH = Path(__file__).parent / "out" / "hp_characters_tagged.jsonl"

# Sections you don't want in a thematic RAG corpus — navigation, citations,
# cross-references. Case-insensitive.
SKIP_SECTIONS = {
    "appearances", "behind the scenes", "notes and references",
    "references", "see also", "external links", "gallery",
    "in video games", "non-canon", "trivia",
}

# A small, hand-authored thematic vocabulary — 20 tags covering the life
# territory we want to index. In a real project you'd iterate on this with
# a human-in-the-loop review pass (see blog: `learning_rag_chunking.md`).
VOCABULARY = [
    "grief", "duty", "identity", "ambition", "loyalty",
    "sacrifice", "impostor-syndrome", "leadership", "rebellion",
    "friendship", "redemption", "fame", "isolation", "mentorship",
    "perseverance", "moral-ambiguity", "prejudice", "family",
    "courage", "betrayal", "protection", "trust", "trauma",
    "nonconformity",
]

# Extra nudge — most common failure mode we saw during the HP project was
# `duty` becoming a dumping-ground tag. Explicit rule fixes it.
EXTRA_RULES = (
    "'duty' is a dumping ground — prefer 'protection', 'leadership', or "
    "'loyalty' when one of those specifically fits."
)


def load_wiki_sources(data_dir: Path) -> list[Source]:
    """Load pre-scraped Fandom JSON into ``Source`` objects."""
    sources: list[Source] = []
    for path in sorted(data_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sources.append(Source(
            kind="wikitext",
            content=payload["wikitext"],
            primary_value=payload["slug"],
            source_url=payload["canonical_url"],
            license=payload["license"],
        ))
    return sources


def chunk_all(sources: list[Source]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for src in sources:
        src_chunks = chunk_source(
            src,
            size_band=(200, 400),
            skip_sections=SKIP_SECTIONS,
        )
        print(f"  {src.primary_value:24s}  {len(src_chunks):3d} chunks")
        chunks.extend(src_chunks)
    return chunks


async def tag_all(chunks: list[Chunk]) -> list[Chunk]:
    t0 = time.time()
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=VOCABULARY,
        llm=GeminiLLM(model="gemini-2.5-flash-lite"),
        batch_size=10,
        extra_rules=EXTRA_RULES,
    )
    print(f"  tagged {len(tagged)} chunks in {time.time() - t0:.1f}s")
    return tagged


def print_stats(chunks: list[Chunk], tagged: bool) -> None:
    print("\n── Stats ──")
    print(f"  Total chunks: {len(chunks)}")
    wc = [c.word_count for c in chunks]
    if wc:
        print(f"  Word count:   min={min(wc)}, median={sorted(wc)[len(wc) // 2]}, max={max(wc)}")
    if tagged:
        all_tags = [t for c in chunks for t in c.tags]
        empty = sum(1 for c in chunks if not c.tags)
        print(f"  Tag coverage: {len(chunks) - empty}/{len(chunks)} chunks tagged "
              f"(avg {len(all_tags) / max(1, len(chunks) - empty):.2f} tags/chunk)")
        print(f"  Top 10 tags:")
        for tag, n in Counter(all_tags).most_common(10):
            print(f"    {tag:16s}  {n}")


def save_jsonl(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    print(f"\nSaved to {out_path}")


async def run_async(no_tag: bool) -> int:
    print("Loading sample sources...")
    sources = load_wiki_sources(DATA_DIR)
    if not sources:
        print(f"ERROR: no JSON files found in {DATA_DIR}", file=sys.stderr)
        return 2
    print(f"  {len(sources)} character(s) loaded.\n")

    print("Chunking...")
    chunks = chunk_all(sources)

    if no_tag:
        print("\n--no-tag set: skipping LLM tagging.")
    else:
        print("\nTagging (Gemini 2.5 Flash-lite)...")
        chunks = await tag_all(chunks)

    print_stats(chunks, tagged=not no_tag)
    save_jsonl(chunks, OUT_PATH)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-tag", action="store_true",
                    help="skip LLM tagging (chunking-only; no API key required)")
    args = ap.parse_args()
    return asyncio.run(run_async(no_tag=args.no_tag))


if __name__ == "__main__":
    raise SystemExit(main())
