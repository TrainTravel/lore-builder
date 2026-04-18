"""
US politicians + eccentric billionaires — a third domain example.
==================================================================

Three hand-authored bios covering a politically-colourful domain:
Theodore Roosevelt, Howard Hughes, Huey Long. Designed to stress-test
that the chunker and tagger aren't implicitly tuned to fandom or
classical music.

What this exercises:
  - Same markdown source kind as composers.py, but a wildly different
    register (political / biographical prose vs. artistic biography)
  - primary_key="figure" — neither "character" nor "composer"
  - Vocabulary built for power/wealth/populism themes, not life-themes
    or musical-themes

Usage::

    python examples/us_figures.py --no-tag
    python examples/us_figures.py               # needs GEMINI_API_KEY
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


DATA_DIR = Path(__file__).parent / "data_us_figures"
OUT_PATH = Path(__file__).parent / "out" / "us_figures_tagged.jsonl"


VOCABULARY = [
    "power", "wealth", "ambition", "controversy", "scandal",
    "litigation", "media-savvy", "showmanship", "innovation",
    "risk-taking", "reinvention", "philanthropy", "eccentricity",
    "legacy", "branding", "polarization", "political-influence",
    "tech-ambition", "media-ownership", "antitrust", "restructuring",
    "family", "divorce", "isolation", "public-conflict",
]

INSTRUCTION = (
    "You are a journalist tagging biographical prose about contemporary "
    "American political and business figures. Assign 2-4 tags from the "
    "vocabulary that best capture the themes of the passage — prefer "
    "specific tags over generic ones (e.g. 'tech-ambition' over 'ambition' "
    "when the passage is about engineering-driven companies; "
    "'polarization' over 'controversy' when the passage is specifically "
    "about partisan divide)."
)


def load_markdown_sources(data_dir: Path) -> list[Source]:
    sources: list[Source] = []
    for path in sorted(data_dir.glob("*.md")):
        sources.append(Source(
            kind="markdown",
            content=path.read_text(encoding="utf-8"),
            primary_value=path.stem,
            source_url=f"local://{path.name}",
            license="hand-authored from public-domain historical facts",
        ))
    return sources


def chunk_all(sources: list[Source]) -> list[Chunk]:
    out: list[Chunk] = []
    for src in sources:
        chunks = chunk_source(src, size_band=(100, 250))
        print(f"  {src.primary_value:20s}  {len(chunks):2d} chunks")
        out.extend(chunks)
    return out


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
    pv = Counter(c.primary_value for c in chunks)
    print(f"  Per figure:")
    for k, v in sorted(pv.items()):
        print(f"    {k:20s}  {v}")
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
        print(f"ERROR: no .md files in {DATA_DIR}", file=sys.stderr)
        return 2
    print(f"  {len(sources)} figure(s) loaded.\n")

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
    ap.add_argument("--no-tag", action="store_true")
    args = ap.parse_args()
    return asyncio.run(run_async(no_tag=args.no_tag))


if __name__ == "__main__":
    raise SystemExit(main())
