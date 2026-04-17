"""
LLM-driven chunk tagger.
========================

Assigns 2–4 tags from a caller-supplied **controlled vocabulary** to each
chunk, via an LLM (Gemini 2.5 Flash-lite by default). Designed to be
domain-agnostic: the caller provides the vocabulary and an instruction
sentence; nothing inside this module is HP-specific.

Key design choices:
  - Batched 10 chunks per LLM call for cost ~$0.04 per 1000 chunks.
  - Hard vocabulary enforcement: any tag not in the vocab is dropped
    silently (defense against LLM invention).
  - Empty-result escape hatch: if the LLM returns no valid tags for a
    chunk, that chunk is kept with ``tags=[]``. Callers drop empty-tag
    chunks downstream (they're often dates/item-lists).
  - The LLM client is injected for testability — unit tests pass a fake.

Usage::

    from lore_builder.tagger import tag_chunks, GeminiLLM

    tagged = await tag_chunks(
        chunks=my_chunks,
        vocabulary=["grief", "ambition", "loyalty", "courage"],
        instruction="Tag each passage with 2-4 life-theme tags.",
        llm=GeminiLLM(model="gemini-2.5-flash-lite"),
    )
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .models import Chunk


# ---------------------------------------------------------------------------
# LLM abstraction — inject a client for testability
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """Minimal interface the tagger needs from any LLM provider."""
    async def complete_json(self, prompt: str) -> str:
        """Send ``prompt`` and return the raw response (expected to be JSON).

        The implementation is free to request JSON mode, structured output,
        or to simply instruct the model to return JSON in the prompt. The
        tagger parses the response with a lenient regex — markdown fences
        and leading prose are tolerated.
        """
        ...


@dataclass
class GeminiLLM:
    """Adapter for Google's Gemini API via ``google.genai``."""
    model: str = "gemini-2.5-flash-lite"
    api_key: str | None = None        # falls back to GEMINI_API_KEY env var
    temperature: float = 0.2

    async def complete_json(self, prompt: str) -> str:
        from google import genai
        from google.genai import types

        key = self.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "No API key: set GEMINI_API_KEY / GOOGLE_API_KEY env var "
                "or pass api_key= to GeminiLLM."
            )
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return resp.text


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """{instruction}

Rules:
- Use ONLY tags from the controlled vocabulary below. Do not invent new tags.
- Assign 2-4 tags per passage.
- If a passage is purely factual (dates, item lists, dry exposition) with no
  thematic content, return an empty array [].
{extra_rules}

Controlled vocabulary:
{vocab}
{few_shot_block}

Now tag these passages:

{passages}

Return a single JSON object mapping passage number (as string) to an array of tags.
Example: {{"1": ["grief", "family"], "2": ["ambition", "courage"]}}

Return ONLY the JSON. No prose, no markdown fences."""


async def tag_chunks(
    chunks: list[Chunk],
    vocabulary: list[str],
    instruction: str = (
        "You are a literary analyst. Assign 2-4 thematic tags that capture the "
        "emotional, psychological, or ethical territory each passage explores."
    ),
    llm: LLMClient | None = None,
    batch_size: int = 10,
    extra_rules: str = "",
    few_shot: list[tuple[str, list[str]]] | None = None,
) -> list[Chunk]:
    """Tag each chunk with 2-4 tags from ``vocabulary``. Returns new Chunks.

    Args:
        chunks: input chunks (unchanged — this returns copies).
        vocabulary: allowed tags. Lower-cased and normalised (``_`` → ``-``)
            before matching.
        instruction: top-of-prompt sentence describing the task. Override
            for domain-specific framing.
        llm: injected client; defaults to ``GeminiLLM()``.
        batch_size: chunks per LLM call. Bigger = cheaper, but very large
            batches can exceed context or confuse numbering.
        extra_rules: appended to the built-in rules. Use for project-specific
            calibration (e.g. "avoid tagging antagonist arcs with neutral tags").
        few_shot: optional list of (passage, tags) examples to prepend. 3-5
            examples is usually enough to steer the LLM reliably.

    Returns:
        A new list of ``Chunk`` objects with ``tags`` populated.
    """
    if llm is None:
        llm = GeminiLLM()
    valid = {t.strip().lower().replace("_", "-") for t in vocabulary}
    out: list[Chunk] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        try:
            tag_lists = await _tag_one_batch(
                batch=batch, vocab=vocabulary, valid=valid, llm=llm,
                instruction=instruction, extra_rules=extra_rules,
                few_shot=few_shot or [],
            )
        except Exception:
            # Any failure: keep chunks with empty tags rather than crash the
            # whole pass. Caller can re-run with --resume (implementations
            # of resume live in the higher-level build tool, not here).
            tag_lists = [[] for _ in batch]

        for chunk, tags in zip(batch, tag_lists):
            out.append(chunk.model_copy(update={"tags": tags}))
    return out


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

async def _tag_one_batch(
    batch: list[Chunk],
    vocab: list[str],
    valid: set[str],
    llm: LLMClient,
    instruction: str,
    extra_rules: str,
    few_shot: list[tuple[str, list[str]]],
) -> list[list[str]]:
    few_shot_block = _format_few_shot(few_shot) if few_shot else ""
    prompt = _PROMPT_TEMPLATE.format(
        instruction=instruction.strip(),
        extra_rules=("- " + extra_rules if extra_rules else ""),
        vocab=", ".join(vocab),
        few_shot_block=few_shot_block,
        passages=_format_passages(batch),
    )
    raw = await llm.complete_json(prompt)
    parsed = _parse_json(raw, len(batch))
    return [_normalise_tags(parsed[str(i + 1)], valid) for i in range(len(batch))]


def _format_passages(batch: list[Chunk]) -> str:
    lines = []
    for i, chunk in enumerate(batch, start=1):
        text = chunk.text if len(chunk.text) <= 1800 else chunk.text[:1800] + "…"
        lines.append(f"[{i}] About {chunk.primary_value}:\n{text}\n")
    return "\n".join(lines)


def _format_few_shot(examples: list[tuple[str, list[str]]]) -> str:
    if not examples:
        return ""
    parts = ["\n### Examples of good tagging\n"]
    for passage, tags in examples:
        parts.append(f"Passage: \"{passage}\"")
        parts.append(f"Tags: {json.dumps(tags)}")
        parts.append("")
    return "\n".join(parts)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json(raw: str, batch_size: int) -> dict[str, list[str]]:
    m = _JSON_RE.search(raw)
    if not m:
        raise ValueError(f"no JSON object in response: {raw[:200]!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError(f"expected dict, got {type(obj).__name__}")
    missing = [str(i) for i in range(1, batch_size + 1) if str(i) not in obj]
    if missing:
        raise ValueError(f"response missing keys: {missing}")
    return {k: list(v) for k, v in obj.items()}


def _normalise_tags(raw_tags: list[Any], valid: set[str]) -> list[str]:
    """Filter to in-vocabulary tags; dedupe; preserve first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for t in raw_tags:
        if not isinstance(t, str):
            continue
        t_norm = t.strip().lower().replace("_", "-")
        if t_norm in valid and t_norm not in seen:
            out.append(t_norm)
            seen.add(t_norm)
    return out
