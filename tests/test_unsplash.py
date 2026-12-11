"""Unit tests for Unsplash photo metadata parsing and filter validation."""

from __future__ import annotations

import pytest

from mnist_app.unsplash_client import (
    CATEGORY_MAP,
    COLOR_MAP,
    ORIENTATION_MAP,
    _parse_photo_item,
    fetch_unsplash_photos,
)


def test_parse_photo_item_extracts_metadata() -> None:
    raw = {
        "id": "abc123",
        "alt_description": "Minimal white architecture",
        "width": 4000,
        "height": 3000,
        "color": "#ffffff",
        "urls": {
            "small": "https://images.unsplash.com/small.jpg",
            "regular": "https://images.unsplash.com/regular.jpg",
        },
        "links": {
            "download_location": "https://api.unsplash.com/photos/abc123/download",
        },
        "user": {
            "name": "Jane Doe",
            "links": {"html": "https://unsplash.com/@janedoe"},
        },
    }
    photo = _parse_photo_item(raw)

    assert photo.photo_id == "abc123"
    assert photo.description == "Minimal white architecture"
    assert photo.photographer == "Jane Doe"
    assert photo.width == 4000
    assert photo.height == 3000


def test_fetch_unsplash_photos_requires_access_key() -> None:
    with pytest.raises(ValueError, match="UNSPLASH_ACCESS_KEY"):
        fetch_unsplash_photos(access_key="", query="cat")


def test_filter_maps_have_defaults() -> None:
    assert "인기 사진" in CATEGORY_MAP
    assert ORIENTATION_MAP["전체 비율"] is None
    assert COLOR_MAP["모든 색상"] is None
