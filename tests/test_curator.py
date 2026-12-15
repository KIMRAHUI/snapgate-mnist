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


def test_fallback_parse_intent_handles_food_keywords() -> None:
    intent = fallback_parse_intent("짜장면 중국집 아시안 사진")
    assert "jajangmyeon" in intent.query
    assert "chinese restaurant" in intent.query


def test_fallback_parse_intent_uses_raw_text_for_unknown_korean() -> None:
    prev = SearchIntent(query="cat", clip_prompt="cat", reply="")
    intent = fallback_parse_intent("노포 맛집 사진 보여줘", previous_intent=prev)
    # 사전에 없는 새 주제는 이전 검색어(cat)로 되돌아가지 않고 원문을 사용
    assert intent.query == "노포 맛집"


def test_rank_router_models_prefers_qwen_and_excludes_special_models() -> None:
    from curator_app.llm_parser import rank_router_models

    ranked = rank_router_models(
        ["mistralai/Mistral-7B-Instruct", "Qwen/Qwen2.5-Coder-32B-Instruct", "Qwen/Qwen3-8B", "foo/bar"]
    )
    assert ranked[0] == "Qwen/Qwen3-8B"
    assert "Qwen/Qwen2.5-Coder-32B-Instruct" not in ranked


def test_parse_chat_intent_switches_to_available_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import curator_app.llm_parser as lp

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            self.calls: list[str] = []

        def chat_completion(self, model: str, **_: object) -> object:
            if model == "old/unsupported":
                raise RuntimeError("model_not_supported")
            content = '{"query": "jajangmyeon", "clip_prompt": "a bowl of jajangmyeon", "reply": "ok"}'
            msg = types.SimpleNamespace(content=content)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    fake_hub = types.SimpleNamespace(InferenceClient=FakeClient)
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(lp, "_working_model", None)
    monkeypatch.setattr(lp, "_discovered_models", ["new/available"])

    intent = lp.parse_chat_intent(
        history=[{"role": "user", "content": "짜장면 사진"}],
        hf_token="hf_test",
        model_id="old/unsupported",
    )
    assert intent.used_llm is True
    assert intent.llm_model == "new/available"
    assert intent.query == "jajangmyeon"


def test_model_error_classification() -> None:
    import types

    from curator_app.llm_parser import _is_model_unavailable

    def err(code: int) -> Exception:
        e = RuntimeError(f"status {code}")
        e.response = types.SimpleNamespace(status_code=code)  # type: ignore[attr-defined]
        return e

    assert _is_model_unavailable(err(503)) is True
    assert _is_model_unavailable(err(400)) is True
    assert _is_model_unavailable(err(402)) is False
    assert _is_model_unavailable(err(401)) is False


def test_to_search_keywords_strips_request_words() -> None:
    from curator_app.local_translator import contains_korean, to_search_keywords

    assert to_search_keywords("Please show me photos of fine dining restaurants.") == "fine dining restaurants"
    assert contains_korean("파인다이닝") is True
    assert contains_korean("fine dining") is False


def test_fallback_uses_local_translator_without_dictionary() -> None:
    seen: list[str] = []

    def fake_translate(text: str) -> str:
        seen.append(text)
        return "A bowl of tteokbokki at a street food stall"

    # 용어집에 없는 표현만으로 요청 → 번역 결과만으로 검색어 생성
    intent = fallback_parse_intent("허름한 노포 맛집 사진 보여줘", translator=fake_translate)
    assert intent.query_source == "translator"
    assert intent.query == "bowl tteokbokki street food stall"
    assert "사진" not in seen[0] and "보여줘" not in seen[0]


def test_fallback_refinement_keeps_previous_query_even_with_translator() -> None:
    prev = SearchIntent(query="fine dining", clip_prompt="fine dining", reply="")

    def must_not_call(_: str) -> str:
        raise AssertionError("refinement should not be translated")

    intent = fallback_parse_intent("세로로 바꿔줘", previous_intent=prev, translator=must_not_call)
    assert intent.query == "fine dining"
    assert intent.orientation == "portrait"


def test_fallback_translator_failure_falls_back_to_dictionary() -> None:
    def broken(_: str) -> str:
        raise OSError("model download failed")

    intent = fallback_parse_intent("짜장면 사진", translator=broken)
    assert intent.query_source == "keywords"
    assert "jajangmyeon" in intent.query


def test_parse_chat_intent_uses_translator_when_credits_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import curator_app.llm_parser as lp

    class PaymentRequired(Exception):
        def __init__(self) -> None:
            super().__init__("402 Payment Required")
            self.response = types.SimpleNamespace(status_code=402)

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            pass

        def chat_completion(self, **_: object) -> object:
            raise PaymentRequired()

    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", types.SimpleNamespace(InferenceClient=FakeClient))
    monkeypatch.setattr(lp, "_working_model", None)
    monkeypatch.setattr(lp, "_discovered_models", [])

    intent = lp.parse_chat_intent(
        history=[{"role": "user", "content": "허름한 노포 맛집 사진"}],
        hf_token="hf_test",
        model_id="any/model",
        translator=lambda s: "A shabby old restaurant",
    )
    assert intent.used_llm is False
    assert intent.query_source == "translator"
    assert intent.query == "shabby old restaurant"
    assert "402" in (intent.fallback_reason or "")


def test_translator_mistranslation_is_corrected_by_glossary() -> None:
    # 실제로 opus-mt-ko-en이 '길거리 떡볶이 포장 마차'를 'street-sucking cart'로 오역한 사례
    # 용어집이 문장을 모두 설명하므로 번역 결과(오역)를 쓰지 않고, 대상(떡볶이)을 맨 앞에 둠
    intent = fallback_parse_intent("길거리 떡볶이 포장 마차", translator=lambda s: "street-sucking cart")
    assert intent.query.startswith("tteokbokki")
    assert "sucking" not in intent.query
    assert "stall" in intent.query


def test_glossary_covered_request_skips_translation_and_puts_subject_first() -> None:
    def must_not_call(_: str) -> str:
        raise AssertionError("fully covered request should not be translated")

    intent = fallback_parse_intent("길거리 떡볶이 사진", translator=must_not_call)
    assert intent.query.split()[0] == "tteokbokki"
    assert "street" in intent.query


def test_offensive_mistranslation_is_filtered() -> None:
    from curator_app.local_translator import to_search_keywords

    assert to_search_keywords("street tteokbokki dick") == "street tteokbokki"


def test_typo_jamo_is_removed_before_translation() -> None:
    seen: list[str] = []

    def fake(text: str) -> str:
        seen.append(text)
        return "rainy rain b"

    intent = fallback_parse_intent("비오는 ㄴ라", translator=fake)
    assert "ㄴ" not in seen[0]
    assert "b" not in intent.query.split()
    assert "CLIP" not in intent.reply


def test_accented_words_are_kept_as_ascii() -> None:
    from curator_app.local_translator import to_search_keywords

    assert to_search_keywords("A cozy café, café on Instagram") == "cozy cafe instagram"
