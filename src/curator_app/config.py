"""Configuration and environment settings for the conversational image curator."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class CuratorSettings:
    """Immutable application settings loaded from environment variables."""

    hf_token: str
    unsplash_access_key: str
    hf_chat_model: str = "Qwen/Qwen2.5-7B-Instruct"
    clip_model_id: str = "openai/clip-vit-base-patch32"
    translator_model_id: str = "Helsinki-NLP/opus-mt-ko-en"
    candidate_pool_size: int = 12
    top_k_results: int = 6

    @property
    def has_hf_token(self) -> bool:
        return bool(self.hf_token.strip())

    @property
    def has_unsplash_key(self) -> bool:
        return bool(self.unsplash_access_key.strip())


def load_settings() -> CuratorSettings:
    """Load settings from environment variables."""
    return CuratorSettings(
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        unsplash_access_key=os.getenv("UNSPLASH_ACCESS_KEY", "").strip(),
        hf_chat_model=os.getenv("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()
        or "Qwen/Qwen2.5-7B-Instruct",
        clip_model_id=os.getenv("CLIP_MODEL_ID", "openai/clip-vit-base-patch32").strip()
        or "openai/clip-vit-base-patch32",
        translator_model_id=os.getenv("TRANSLATOR_MODEL_ID", "Helsinki-NLP/opus-mt-ko-en").strip()
        or "Helsinki-NLP/opus-mt-ko-en",
    )


SETTINGS: CuratorSettings = load_settings()
