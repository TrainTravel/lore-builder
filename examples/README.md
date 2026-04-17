# Examples

Worked examples showing how to use `lore-builder` end-to-end.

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
