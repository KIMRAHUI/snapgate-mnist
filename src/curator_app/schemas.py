"""Domain dataclasses for chat turns, parsed search intents, and ranked photos."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchIntent:
    """Structured photo search parameters extracted from natural language chat."""

    query: str
    clip_prompt: str
    reply: str
    orientation: str | None = None  # landscape | portrait | squarish | None
    color: str | None = None
    used_llm: bool = True
    llm_model: str | None = None  # 실제로 응답한 LLM 모델 ID
    fallback_reason: str | None = None  # LLM 실패 시 원인 (대체 검색 모드 안내용)
    query_source: str = "llm"  # 검색어를 만든 방식: llm | translator(로컬 번역) | keywords(단어 사전)


@dataclass(frozen=True)
class PhotoCandidate:
    """Raw candidate photo returned by Unsplash API."""

    photo_id: str
    description: str
    thumb_url: str
    regular_url: str
    download_location: str
    photographer: str
    photographer_url: str
    width: int
    height: int


@dataclass(frozen=True)
class RankedPhoto:
    """Candidate photo paired with its CLIP image-text cosine similarity score."""

    photo: PhotoCandidate
    similarity: float  # raw cosine similarity
    match_percent: float  # 0..100 display score
