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
