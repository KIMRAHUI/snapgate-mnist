"""Unsplash API client for candidate retrieval and high-resolution download."""

from __future__ import annotations

import logging
from typing import Any

import httpx2  # Pydantic이 유지보수하는 httpx 포크 (OS 인증서 저장소 기반 검증, huggingface-hub와 공용)

from curator_app.schemas import PhotoCandidate, SearchIntent

logger = logging.getLogger(__name__)
UNSPLASH_API_BASE = "https://api.unsplash.com"


def _parse_candidate(item: dict[str, Any]) -> PhotoCandidate:
    urls = item.get("urls") or {}
    links = item.get("links") or {}
    user = item.get("user") or {}
    user_links = user.get("links") or {}
    desc = item.get("alt_description") or item.get("description") or "Untitled"
    return PhotoCandidate(
        photo_id=str(item.get("id", "")),
        description=str(desc).strip()[:80],
        thumb_url=str(urls.get("small") or urls.get("regular") or ""),
        regular_url=str(urls.get("regular") or urls.get("small") or ""),
        download_location=str(links.get("download_location") or ""),
        photographer=str(user.get("name") or "Unsplash Photographer"),
        photographer_url=str(user_links.get("html") or "https://unsplash.com"),
        width=int(item.get("width") or 1200),
        height=int(item.get("height") or 800),
    )


def search_candidates(
    intent: SearchIntent,
    access_key: str,
    per_page: int = 12,
    timeout_seconds: float = 15.0,
) -> list[PhotoCandidate]:
    """Fetch candidate photos from Unsplash with progressive filter relaxation."""
    if not access_key.strip():
        raise ValueError("UNSPLASH_ACCESS_KEY가 설정되어 있지 않습니다.")

    headers = {
        "Authorization": f"Client-ID {access_key.strip()}",
        "Accept-Version": "v1",
    }
    words = intent.query.split()
    short_query = " ".join(words[:2]) if len(words) > 2 else intent.query

    # 1차: 전체 조건 -> 2차: 색상 필터 완화 -> 3차: 핵심 2단어 + 비율 -> 4차: 핵심 2단어만
    attempts: list[dict[str, Any]] = [
        {"query": intent.query, "orientation": intent.orientation, "color": intent.color},
        {"query": intent.query, "orientation": intent.orientation, "color": None},
        {"query": short_query, "orientation": intent.orientation, "color": None},
        {"query": short_query, "orientation": None, "color": None},
    ]

    with httpx2.Client(timeout=timeout_seconds) as client:
        for spec in attempts:
            params: dict[str, Any] = {
                "query": spec["query"],
                "per_page": per_page,
                "order_by": "relevant",
            }
            if spec["orientation"]:
                params["orientation"] = spec["orientation"]
            if spec["color"]:
                params["color"] = spec["color"]

            resp = client.get(
                f"{UNSPLASH_API_BASE}/search/photos",
                headers=headers,
                params=params,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                return [_parse_candidate(item) for item in results if isinstance(item, dict)]

    return []


def download_photo_bytes(
    photo: PhotoCandidate,
    access_key: str = "",
    timeout_seconds: float = 30.0,
) -> bytes:
    """Trigger Unsplash download tracking and return high-resolution JPEG bytes."""
    with httpx2.Client(follow_redirects=True, timeout=timeout_seconds) as client:
        if photo.download_location and access_key.strip():
            try:
                client.get(
                    photo.download_location,
                    headers={"Authorization": f"Client-ID {access_key.strip()}"},
                )
            except Exception as exc:
                logger.debug("Unsplash download trigger skipped: %s", exc)
        img_resp = client.get(photo.regular_url)
        img_resp.raise_for_status()
        return img_resp.content
