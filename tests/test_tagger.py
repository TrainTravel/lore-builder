"""Tests for lore_builder.tagger — fully mocked, no real LLM calls."""

from __future__ import annotations

import json
import pytest

from lore_builder.models import Chunk
from lore_builder.tagger import tag_chunks, LLMClient


# ---------------------------------------------------------------------------
# Fake LLM client — scripted responses keyed by batch index
# ---------------------------------------------------------------------------

class FakeLLM:
    """Deterministic LLM for testing.

    Initialise with a list of responses; each ``complete_json`` call returns
    the next one. A response can be a str (returned verbatim) or a dict
    (JSON-dumped). If the list is exhausted, raises to catch over-calling.
    """
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[str] = []   # prompts we received, for assertions

    async def complete_json(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        r = self._responses.pop(0)
        return r if isinstance(r, str) else json.dumps(r)


def _mk_chunk(i: int, pv: str = "alice") -> Chunk:
    return Chunk(
        chunk_id=f"{pv}/section-{i:03d}",
        primary_value=pv,
        text=f"This is passage {i}, talking about grief and identity.",
        word_count=9,
        section_path=["Biography"],
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

async def test_basic_tagging_assigns_tags():
    chunks = [_mk_chunk(i) for i in range(1, 3)]
    llm = FakeLLM(responses=[{"1": ["grief", "identity"], "2": ["loyalty"]}])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "identity", "loyalty", "ambition"],
        llm=llm,
    )
    assert [c.tags for c in tagged] == [["grief", "identity"], ["loyalty"]]
    # Original chunks untouched
    assert all(c.tags == [] for c in chunks)


async def test_batch_size_creates_multiple_calls():
    chunks = [_mk_chunk(i) for i in range(1, 12)]  # 11 chunks
    llm = FakeLLM(responses=[
        {str(i): ["grief"] for i in range(1, 11)},  # batch 1: 10 chunks
        {"1": ["ambition"]},                        # batch 2: 1 chunk
    ])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "ambition"],
        llm=llm,
        batch_size=10,
    )
    assert len(llm.calls) == 2
    assert [c.tags for c in tagged[:10]] == [["grief"]] * 10
    assert tagged[10].tags == ["ambition"]


# ---------------------------------------------------------------------------
# Vocabulary enforcement
# ---------------------------------------------------------------------------

async def test_oov_tags_are_dropped_silently():
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=[{"1": ["grief", "hallucinated-tag", "identity"]}])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "identity", "loyalty"],
        llm=llm,
    )
    # "hallucinated-tag" not in vocab → silently dropped
    assert tagged[0].tags == ["grief", "identity"]


async def test_tag_normalisation_case_and_underscore():
    chunks = [_mk_chunk(1)]
    # LLM returns messy casing + underscores instead of hyphens
    llm = FakeLLM(responses=[{"1": ["Grief", "DOUBLE_LIFE", "identity"]}])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "double-life", "identity"],
        llm=llm,
    )
    assert tagged[0].tags == ["grief", "double-life", "identity"]


async def test_empty_array_is_preserved():
    """Purely factual passages should come back with tags=[]."""
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=[{"1": []}])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "identity"],
        llm=llm,
    )
    assert tagged[0].tags == []


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

async def test_markdown_fenced_json_is_tolerated():
    """LLM might wrap JSON in ``` despite instructions — parser recovers."""
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=['```json\n{"1": ["grief"]}\n```'])
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief"],
        llm=llm,
    )
    assert tagged[0].tags == ["grief"]


async def test_batch_failure_yields_empty_tags_not_exception():
    """If the LLM returns garbage, we keep the chunk with empty tags
    and continue — we never crash the whole tagging pass."""
    chunks = [_mk_chunk(1), _mk_chunk(2)]
    llm = FakeLLM(responses=[
        "not json at all — help",                # batch 1 breaks
        {"1": ["grief"]},                        # batch 2 would succeed
    ])
    # Only one batch because both chunks fit in one call (batch_size=10 default)
    tagged = await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "identity"],
        llm=llm,
        batch_size=10,
    )
    assert len(tagged) == 2
    assert tagged[0].tags == []
    assert tagged[1].tags == []


async def test_missing_keys_in_response_treated_as_failure():
    """If the LLM returns a response missing chunk numbers, that batch
    falls back to empty tags for all chunks in the batch."""
    chunks = [_mk_chunk(1), _mk_chunk(2), _mk_chunk(3)]
    llm = FakeLLM(responses=[
        {"1": ["grief"], "2": ["identity"]},   # missing "3"
    ])
    tagged = await tag_chunks(chunks=chunks, vocabulary=["grief", "identity"], llm=llm)
    # Whole batch fails → all empty
    assert all(c.tags == [] for c in tagged)


# ---------------------------------------------------------------------------
# Prompt structure
# ---------------------------------------------------------------------------

async def test_custom_instruction_appears_in_prompt():
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=[{"1": ["grief"]}])
    await tag_chunks(
        chunks=chunks,
        vocabulary=["grief"],
        instruction="You are a music historian tagging liner notes.",
        llm=llm,
    )
    assert "music historian" in llm.calls[0]


async def test_few_shot_examples_appear_in_prompt():
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=[{"1": ["grief"]}])
    await tag_chunks(
        chunks=chunks,
        vocabulary=["grief", "identity"],
        llm=llm,
        few_shot=[
            ("Example passage one.", ["grief", "identity"]),
            ("Example passage two.", ["identity"]),
        ],
    )
    assert "Example passage one." in llm.calls[0]
    assert '["grief", "identity"]' in llm.calls[0]


async def test_extra_rules_appear_in_prompt():
    chunks = [_mk_chunk(1)]
    llm = FakeLLM(responses=[{"1": ["grief"]}])
    await tag_chunks(
        chunks=chunks,
        vocabulary=["grief"],
        llm=llm,
        extra_rules="Prefer specific emotional tags over generic ones.",
    )
    assert "Prefer specific emotional tags" in llm.calls[0]
