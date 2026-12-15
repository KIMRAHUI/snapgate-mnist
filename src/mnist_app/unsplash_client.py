"""Unsplash API 클라이언트: 카테고리·방향·색상 필터 지원 및 고화질 다운로드."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx2  # Pydantic이 유지보수하는 httpx 포크 (OS 인증서 저장소 기반 검증, huggingface-hub와 공용)

logger = logging.getLogger(__name__)

UNSPLASH_API_BASE = "https://api.unsplash.com"

# 사용자 친화적 한국어 라벨 → Unsplash 검색 키워드 매핑
CATEGORY_MAP: dict[str, str] = {
    "인기 사진": "trending",
    "미니멀": "minimal",
    "건축 · 공간": "architecture",
    "자연 · 풍경": "nature",
    "고양이 · 동물": "cat",
    "서울 · 도시": "seoul city",
    "카페 · 감성": "coffee aesthetic",
    "배경화면": "wallpaper",
}

ORIENTATION_MAP: dict[str, str | None] = {
    "전체 비율": None,
    "가로형 (와이드)": "landscape",
    "세로형 (모바일)": "portrait",
    "정사각형": "squarish",
}

COLOR_MAP: dict[str, str | None] = {
    "모든 색상": None,
    "흑백": "black_and_white",
    "화이트": "white",
    "블랙": "black",
    "블루": "blue",
    "그린": "green",
    "웜톤 (오렌지)": "orange",
    "파스텔 (옐로우)": "yellow",
}

ORDER_MAP: dict[str, str] = {
    "인기순": "relevant",
    "최신순": "latest",
}


@dataclass(frozen=True)
class UnsplashPhoto:
    """Unsplash 사진 카드 및 다운로드에 필요한 불변 메타데이터."""

    photo_id: str
    description: str
    thumb_url: str
    regular_url: str
    download_location: str
    photographer: str
    photographer_url: str
    width: int
    height: int
    color: str = "#f1f5f9"


def _parse_photo_item(item: dict[str, Any]) -> UnsplashPhoto:
    urls = item.get("urls") or {}
    links = item.get("links") or {}
    user = item.get("user") or {}
    user_links = user.get("links") or {}

    description = (
        item.get("alt_description")
        or item.get("description")
        or "무제 사진"
    )
    return UnsplashPhoto(
        photo_id=str(item.get("id", "")),
        description=str(description).strip()[:70],
        thumb_url=str(urls.get("small") or urls.get("regular") or ""),
        regular_url=str(urls.get("regular") or urls.get("small") or ""),
        download_location=str(links.get("download_location") or ""),
        photographer=str(user.get("name") or "Unsplash 작가"),
        photographer_url=str(user_links.get("html") or "https://unsplash.com"),
        width=int(item.get("width") or 1200),
        height=int(item.get("height") or 800),
        color=str(item.get("color") or "#f1f5f9"),
    )


def fetch_unsplash_photos(
    access_key: str,
    query: str = "",
    orientation: str | None = None,
    color: str | None = None,
    order_by: str = "relevant",
    per_page: int = 9,
    timeout_seconds: float = 15.0,
) -> list[UnsplashPhoto]:
    """Unsplash API에서 필터(검색어·방향·색상·정렬)에 맞는 고화질 사진 목록을 가져옵니다."""
    if not access_key.strip():
        raise ValueError("UNSPLASH_ACCESS_KEY가 설정되어 있지 않습니다.")

    headers = {
        "Authorization": f"Client-ID {access_key.strip()}",
        "Accept-Version": "v1",
    }
    cleaned_query = query.strip()
    has_filters = bool(orientation or color)
    is_trending = not cleaned_query or cleaned_query.lower() == "trending"

    # 방향/색상 필터는 /search/photos 엔드포인트에서만 지원됨
    if not is_trending or has_filters:
        endpoint = f"{UNSPLASH_API_BASE}/search/photos"
        params: dict[str, Any] = {
            "query": "aesthetic photography" if is_trending else cleaned_query,
            "per_page": per_page,
            "order_by": order_by if order_by in ("relevant", "latest") else "relevant",
        }
        if orientation:
            params["orientation"] = orientation
        if color:
            params["color"] = color
        is_search = True
    else:
        endpoint = f"{UNSPLASH_API_BASE}/photos"
        params = {
            "per_page": per_page,
            "order_by": "latest" if order_by == "latest" else "popular",
        }
        is_search = False

    with httpx2.Client(timeout=timeout_seconds) as client:
        response = client.get(endpoint, headers=headers, params=params)
        response.raise_for_status()
        payload = response.json()

    raw_items = payload.get("results", []) if is_search else payload
    return [_parse_photo_item(item) for item in raw_items if isinstance(item, dict)]


def download_photo_bytes(
    photo: UnsplashPhoto,
    access_key: str = "",
    timeout_seconds: float = 30.0,
) -> bytes:
    """Unsplash 가이드라인에 따라 다운로드 이벤트를 기록하고 고화질 이미지 바이트를 내려받습니다."""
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
