"""로컬 한국어→영어 번역기: HF LLM을 쓸 수 없을 때(크레딧 소진 · 토큰 없음 · 네트워크 차단)
사전 없이 자유로운 한국어 요청을 Unsplash 검색어와 CLIP 문장으로 바꾸기 위한 오프라인 대체 경로."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TRANSLATOR_MODEL_ID = "Helsinki-NLP/opus-mt-ko-en"

# 한글 음절 · 자모 범위
_HANGUL_RE = re.compile(r"[가-힣ㄱ-ㆎ]")
# 번역 결과에서 검색어로 쓸모없는 요청형 영어 표현
_EN_FILLER_RE = re.compile(
    r"\b(please|show me|find me|find|show|give me|recommend|i want|i'd like|photos?|pictures?|images?|"
    r"of|a|an|the|on|in|at|with|and|for|to|is|are|some)\b",
    re.IGNORECASE,
)


# 작은 번역 모델의 오역으로 생길 수 있는 부적절한 단어는 검색어 · 화면에서 제외
_BLOCKED_WORDS = frozenset(
    {"dick", "cock", "fuck", "fucking", "shit", "sex", "sexy", "porn", "nude", "naked", "ass", "bitch", "pussy", "boobs"}
)


def contains_korean(text: str) -> bool:
    """문자열에 한글이 하나라도 포함되어 있는지 확인합니다."""
    return bool(_HANGUL_RE.search(text))


def to_search_keywords(english: str, max_words: int = 6) -> str:
    """번역된 영어 문장에서 요청형 표현과 문장부호를 지우고 짧은 검색 키워드로 만듭니다."""
    # 'café' → 'cafe'처럼 악센트 글자를 기본 알파벳으로 바꾼 뒤 정리 (악센트 글자가 잘려 'caf'가 되는 문제 방지)
    ascii_text = unicodedata.normalize("NFKD", english).encode("ascii", "ignore").decode("ascii")
    cleaned = _EN_FILLER_RE.sub(" ", ascii_text)
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", cleaned)  # 하이픈 · 문장부호는 공백으로 분리
    words: list[str] = []
    for w in cleaned.lower().split():
        # 부적절한 단어 · 오역 낱글자 · 중복 단어 제거
        if w in _BLOCKED_WORDS or len(w) <= 1 or w in words:
            continue
        words.append(w)
    return " ".join(words[:max_words])


class LocalTranslator:
    """MarianMT(opus-mt-ko-en) 모델을 최초 1회 로드해 CPU에서 한국어를 영어로 번역합니다."""

    def __init__(self, model_id: str = DEFAULT_TRANSLATOR_MODEL_ID, max_new_tokens: int = 64) -> None:
        # torch · transformers는 무거우므로 실제로 번역기를 만들 때만 불러옵니다.
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self._model_id = model_id
        self._max_new_tokens = max_new_tokens
        self._tokenizer: Any = AutoTokenizer.from_pretrained(model_id)
        self._model: Any = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        self._model.eval()
        logger.info("Loaded local translator model: %s", model_id)

    @property
    def model_id(self) -> str:
        return self._model_id

    def translate(self, text: str) -> str:
        """한국어 문장 하나를 영어로 번역합니다 (한글이 없으면 원문 그대로 반환)."""
        if not contains_korean(text):
            return text
        batch = self._tokenizer([text], return_tensors="pt", truncation=True, max_length=128)
        with self._torch.no_grad():
            generated = self._model.generate(**batch, max_new_tokens=self._max_new_tokens, num_beams=4)
        return str(self._tokenizer.decode(generated[0], skip_special_tokens=True)).strip()
