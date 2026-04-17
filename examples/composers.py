"""
Composers — a non-fandom example proving the API generalizes.
=============================================================

Builds a tagged corpus of short biographical essays on J.S. Bach,
Mozart, and Beethoven (hand-authored from public domain facts, under
``examples/data_markdown/``).

Differences from ``hp_characters.py`` that exercise the API:
  - ``kind="markdown"`` instead of ``"wikitext"``
  - ``primary_key="composer"`` instead of ``"character"``
  - Domain-specific vocabulary (musical/historical themes, not life-themes)
  - Domain-specific instruction (music-historian framing)

If `lore_builder.chunker.chunk_source` works on all three source kinds and
`tag_chunks` tolerates any vocabulary + any instruction, this example
runs cleanly without changes to the library.

Usage::

    python examples/composers.py --no-tag
    python examples/composers.py                # needs GEMINI_API_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter
from pathlib import Path

from lore_builder.chunker import chunk_source
from lore_builder.models import Chunk, Source
from lore_builder.tagger import tag_chunks, GeminiLLM


DATA_DIR = Path(__file__).parent / "data_markdown"
OUT_PATH = Path(__file__).parent / "out" / "composers_tagged.jsonl"


# Musical / biographical vocabulary — deliberately different from HP's
# "life-themes" to prove the tagger isn't domain-specific.
VOCABULARY = [
    "innovation", "tradition", "patronage", "virtuosity",
    "grief", "loss", "illness", "defiance",
    "isolation", "religion", "rivalry", "recognition",
    "legacy", "poverty", "discipline", "child-prodigy",
    "nonconformity", "craftsmanship",
]

INSTRUCTION = (
    "You are a music historian tagging biographical prose. Assign 2-4 "
    "tags capturing the historical, psychological, or professional "
    "territory each passage explores. Prefer specific tags like "
    "'patronage' or 'virtuosity' over generic ones like 'discipline' "
    "when they fit."
)


def load_markdown_sources(data_dir: Path) -> list[Source]:
    sources: list[Source] = []
    for path in sorted(data_dir.glob("*.md")):
        slug = path.stem
        sources.append(Source(
            kind="markdown",
            content=path.read_text(encoding="utf-8"),
            primary_value=slug,
            source_url=f"local://{path.name}",
            license="hand-authored from public-domain historical facts",
        ))
    return sources


def chunk_all(sources: list[Source]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for src in sources:
        # Smaller size band — these are short bios, not sprawling wiki pages
        src_chunks = chunk_source(
            src,
            size_band=(100, 250),
            skip_sections=None,   # keep everything; short bios have no navigation cruft
        )
        print(f"  {src.primary_value:12s}  {len(src_chunks):2d} chunks")
        chunks.extend(src_chunks)
    return chunks


async def tag_all(chunks: list[Chunk]) -> list[Chunk]:
    t0 = time.time()
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=VOCABULARY,
        instruction=INSTRUCTION,
        llm=GeminiLLM(model="gemini-2.5-flash-lite"),
        batch_size=8,
    )
    print(f"  tagged {len(tagged)} chunks in {time.time() - t0:.1f}s")
    return tagged


def print_stats(chunks: list[Chunk], tagged: bool) -> None:
    print("\n── Stats ──")
    print(f"  Total chunks: {len(chunks)}")
    if not chunks:
        return
    wc = [c.word_count for c in chunks]
    print(f"  Word count:   min={min(wc)}, median={sorted(wc)[len(wc)//2]}, max={max(wc)}")
    print(f"  Per composer:")
    pv_counts = Counter(c.primary_value for c in chunks)
    for pv, n in sorted(pv_counts.items()):
        print(f"    {pv:12s}  {n}")
    if tagged:
        all_tags = [t for c in chunks for t in c.tags]
        empty = sum(1 for c in chunks if not c.tags)
        print(f"  Tag coverage: {len(chunks)-empty}/{len(chunks)} chunks tagged "
              f"(avg {len(all_tags)/max(1, len(chunks)-empty):.2f} tags/chunk)")
        print(f"  Tag distribution:")
        for tag, n in Counter(all_tags).most_common():
            print(f"    {tag:16s}  {n}")


def save_jsonl(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    print(f"\nSaved to {out_path}")


async def run_async(no_tag: bool) -> int:
    print("Loading sources...")
    sources = load_markdown_sources(DATA_DIR)
    if not sources:
        print(f"ERROR: no .md files found in {DATA_DIR}", file=sys.stderr)
        return 2
    print(f"  {len(sources)} composer(s) loaded.\n")

    print("Chunking markdown...")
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
    ap.add_argument("--no-tag", action="store_true")
    args = ap.parse_args()
    return asyncio.run(run_async(no_tag=args.no_tag))


if __name__ == "__main__":
    raise SystemExit(main())
