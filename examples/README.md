# Examples

Worked examples showing how to use `lore-builder` end-to-end — across
three distinct domains that exercise different source kinds, taxonomies,
and tag vocabularies.

| Example | Source kind | Primary key | What it proves |
|---|---|---|---|
| `hp_characters.py` | wikitext | character | Fandom-wiki RAG (the motivating use case) |
| `composers.py`     | markdown | composer   | Classical-music domain + markdown path |
| `us_figures.py`    | markdown | figure     | Political/biographical domain + different vocab |

The three examples share no code — each one imports from `lore_builder`
directly, just like a real user would. If the library is doing its job,
each example runs cleanly without modifying the library.

## `hp_characters.py` — Harry Potter character corpus

Builds a tagged, character-indexed RAG corpus from 3 Harry Potter
Fandom wiki pages (Luna Lovegood, Neville Longbottom, Draco Malfoy).

```bash
# Without tagging (chunking only — no API key needed)
python examples/hp_characters.py --no-tag

# With LLM tagging (requires GEMINI_API_KEY)
export GEMINI_API_KEY=...
python examples/hp_characters.py
```

### What it demonstrates

- Ingesting pre-scraped wikitext into `lore-builder`
- Per-character chunk metadata (primary_value = character slug)
- Section filtering (skip "References", "Behind the scenes", etc.)
- LLM-driven thematic tagging from a controlled vocabulary
- Serialising the resulting corpus to JSONL

### Output

Produces `examples/out/hp_characters_tagged.jsonl` — one chunk per line,
suitable as input to any vector store (ChromaDB, Pinecone, Weaviate, etc.).

## Sample data — attribution

The files under `examples/data/` are snapshots of Harry Potter Fandom
wiki pages retrieved via the MediaWiki API on 2026-04-17:

| File | Source page |
|---|---|
| `luna-lovegood.json`      | https://harrypotter.fandom.com/wiki/Luna_Lovegood |
| `neville-longbottom.json` | https://harrypotter.fandom.com/wiki/Neville_Longbottom |
| `draco-malfoy.json`       | https://harrypotter.fandom.com/wiki/Draco_Malfoy |

**License:** Content is © the respective authors and licensed under
**CC-BY-SA 3.0**. Each chunk produced by `hp_characters.py` preserves
its `source_url` and `license` metadata — downstream systems that
surface these chunks (e.g. in an answer) must honour the attribution
requirement.

Scrape more characters yourself with any MediaWiki API client — the
`action=parse&prop=wikitext` endpoint returns the raw payload
compatible with this example.

## `composers.py` — classical music biographies

Builds a tagged corpus from hand-authored markdown biographies of
J.S. Bach, Mozart, and Beethoven. Uses a musical/historical
vocabulary (`virtuosity`, `patronage`, `legacy`, `innovation`, …) and
a music-historian instruction string.

```bash
python examples/composers.py --no-tag
python examples/composers.py   # needs GEMINI_API_KEY
```

Demonstrates: markdown source kind, `primary_key="composer"`, domain
vocabulary tuning, and that the library is not coupled to fandom use
cases.

## `us_figures.py` — contemporary US political + business figures

Same shape as `composers.py` but exercises a third domain: contemporary
American power. Three figures included — **Donald Trump** (two-time
President), **Elon Musk** (multi-company founder, 2025 DOGE co-lead),
**Jeff Bezos** (Amazon / Blue Origin / Washington Post).

```bash
python examples/us_figures.py --no-tag
python examples/us_figures.py   # needs GEMINI_API_KEY
```

Demonstrates: contemporary-figure vocabulary (`tech-ambition`,
`polarization`, `political-influence`, `branding`, `restructuring`, …),
and that the tagger produces discriminating tags when the vocabulary
is tuned to the domain. Typical output shows `tech-ambition`
clustering on Musk, `political-influence` and `polarization` on Trump,
`branding` spanning Trump and Bezos' shared reliance on personal /
corporate identity as a business asset.

**On the choice of figures.** Contemporary polarizing subjects carry
factual-accuracy risk (evolving legal and public events) and
perception risk (political framing). The bios in this example are
written strictly from publicly-reported biographical facts as of
**April 2026** — widely documented dates, roles, company foundings,
major events. No editorial stance is taken. Readers should verify
details against current reporting; this is example data for
demonstrating the pipeline, not authoritative biography.

All three bios are hand-authored in the author's own words; no
copyrighted source material is redistributed.
