"""Unit tests for LLM intent parser, CLIP cosine similarity, and Unsplash client."""

from __future__ import annotations

import numpy as np
import pytest

from curator_app.clip_reranker import compute_cosine_similarities, similarity_to_match_percent
from curator_app.llm_parser import extract_json_object, fallback_parse_intent
from curator_app.schemas import SearchIntent
from curator_app.unsplash_client import search_candidates


def test_extract_json_object_handles_markdown_fences() -> None:
    raw = '```json\n{"query": "rainy cafe", "orientation": "portrait"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["query"] == "rainy cafe"
    assert parsed["orientation"] == "portrait"


def test_fallback_parse_intent_extracts_korean_keywords_and_filters() -> None:
    intent = fallback_parse_intent("비 오는 날 카페 창가, 따뜻한 느낌 세로 사진")
    assert "rainy" in intent.query
    assert "cafe" in intent.query
    assert intent.orientation == "portrait"
    assert intent.color == "orange"
    assert intent.used_llm is False


def test_fallback_parse_intent_preserves_previous_context() -> None:
    prev = SearchIntent(
        query="seoul night city",
        clip_prompt="seoul night city",
        reply="",
        orientation="landscape",
        color="black",
    )
    refined = fallback_parse_intent("세로로 바꿔줘", previous_intent=prev)
    assert refined.query == "seoul night city"
    assert refined.orientation == "portrait"


def test_compute_cosine_similarities_ranks_matching_vector_highest() -> None:
    text_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    img_vecs = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    sims = compute_cosine_similarities(text_vec, img_vecs)
    assert int(np.argmax(sims)) == 1
    assert sims[1] > sims[0] > sims[2]


def test_similarity_to_match_percent_bounds() -> None:
    assert similarity_to_match_percent(0.10) == 50.0
    assert similarity_to_match_percent(0.40) == 99.0
    assert 70.0 <= similarity_to_match_percent(0.25) <= 80.0


def test_search_candidates_requires_key() -> None:
    intent = SearchIntent(query="cat", clip_prompt="cat", reply="")
    with pytest.raises(ValueError, match="UNSPLASH_ACCESS_KEY"):
        search_candidates(intent, access_key="")
