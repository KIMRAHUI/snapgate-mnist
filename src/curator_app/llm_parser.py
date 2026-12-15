"""Conversational NLP intent parser using Hugging Face Inference API with rule fallback."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from typing import Any, Callable

import httpx2

from curator_app.local_translator import contains_korean, to_search_keywords
from curator_app.schemas import SearchIntent

logger = logging.getLogger(__name__)

VALID_ORIENTATIONS = {"landscape", "portrait", "squarish"}
VALID_COLORS = {
    "black_and_white",
    "black",
    "white",
    "yellow",
    "orange",
    "red",
    "purple",
    "magenta",
    "green",
    "teal",
    "blue",
}

SYSTEM_PROMPT = """You are a helpful Korean visual curator assistant that converts a user's
conversational photo request (including multi-turn refinements) into structured Unsplash search
parameters and a rich English CLIP visual prompt.

Always respond with ONLY a valid JSON object (no markdown fences) with these exact keys:
- "query": concise English Unsplash search keywords (2 to 5 words)
- "clip_prompt": detailed English visual description for CLIP image-text matching (1 sentence)
- "orientation": one of "landscape", "portrait", "squarish", or null
- "color": one of "black_and_white", "black", "white", "yellow", "orange", "red", "purple",
  "magenta", "green", "teal", "blue", or null
- "reply": a warm, casual-polite Korean reply (해요체, 1 to 2 short sentences) telling the user what kind of
  photos you found and inviting a follow-up (mood, color, landscape/portrait). Never mention technical terms
  such as CLIP, Unsplash, query, keyword, model, or similarity. No emojis.
"""

_KO_KEYWORD_MAP: dict[str, str] = {
    # 분위기 · 장소
    "카페": "cozy cafe",
    "커피": "coffee",
    "비": "rainy",
    "야경": "night city lights",
    "서울": "seoul",
    "도시": "city",
    "거리": "street",
    "바다": "ocean",
    "해변": "beach",
    "산": "mountain",
    "숲": "forest",
    "자연": "nature",
    "하늘": "sky",
    "여행": "travel",
    "미니멀": "minimalist",
    "건축": "architecture",
    "노을": "sunset",
    "창가": "window",
    "따뜻": "warm aesthetic",
    "어두": "dark moody",
    "감성": "aesthetic",
    # 계절 · 날씨
    "봄": "spring",
    "벚꽃": "cherry blossom",
    "여름": "summer",
    "가을": "autumn",
    "단풍": "autumn leaves",
    "겨울": "winter",
    "눈": "snow winter",
    "꽃": "flowers",
    # 동물
    "고양이": "cat",
    "강아지": "puppy",
    # 음식 (LLM 실패 시에도 기본적인 음식 요청을 처리)
    "짜장면": "jajangmyeon black bean noodles",
    "짬뽕": "jjamppong spicy seafood noodle soup",
    "중국집": "chinese restaurant food",
    "중식": "chinese food",
    "아시안": "asian food",
    "한식": "korean food",
    "라멘": "ramen",
    "초밥": "sushi",
    "파스타": "pasta",
    "피자": "pizza",
    "버거": "burger",
    "디저트": "dessert",
    "케이크": "cake",
    "빵": "bakery bread",
    "음식": "food",
    "길거리": "street",
    "레스토랑": "restaurant interior",
    "고급": "luxury elegant",
    "파인다이닝": "fine dining plated dish",
    "파인 다이닝": "fine dining plated dish",
    "다이닝": "fine dining",
    "와인": "wine",
    "스테이크": "steak",
    "브런치": "brunch",
    "칵테일": "cocktail bar",
    # 한국 고유 음식 · 장소 (작은 번역 모델이 오역하기 쉬운 고유명사 용어집)
    "떡볶이": "tteokbokki",
    "포장마차": "korean street food stall",
    "김밥": "gimbap",
    "비빔밥": "bibimbap",
    "삼겹살": "korean bbq pork belly",
    "불고기": "bulgogi",
    "치킨": "fried chicken",
    "순대": "sundae korean sausage",
    "어묵": "fish cake skewers",
    "붕어빵": "bungeoppang fish shaped pastry",
    "호떡": "hotteok sweet pancake",
    "국밥": "korean soup rice",
    "냉면": "naengmyeon cold noodles",
    "라면": "korean ramyeon",
    "전통시장": "korean traditional market",
    "시장": "market",
    "한옥": "hanok traditional korean house",
    "한복": "hanbok",
    "경복궁": "gyeongbokgung palace",
    "남산": "namsan seoul tower",
    "한강": "han river seoul",
}


# 조건만 바꾸는 후속 요청을 나타내는 표현
_REFINE_HINTS = ("바꿔", "말고", "더 ", "조금", "으로 해", "로 해", "세로", "가로", "정사각", "색", "톤")
# 검색어에서 제거할 요청형 표현
_FILLER_WORDS = ("사진", "이미지", "찾아줘", "찾아 줘", "보여줘", "보여 줘", "추천해줘", "추천", "주세요", "줘", "같은", "느낌", "좀")

# HF Inference Providers 라우터 (OpenAI 호환 엔드포인트)
HF_ROUTER_MODELS_URL = "https://router.huggingface.co/v1/models"
# 한국어 대화 품질이 좋은 순서로 선호 모델 계열을 정의
_PREFERRED_MODEL_PREFIXES = (
    "Qwen/Qwen3",
    "Qwen/Qwen2.5",
    "meta-llama/Llama-3",
    "google/gemma",
    "mistralai/",
)
# JSON 의도 추출에 맞지 않는 특수 목적 모델은 후보에서 제외
_EXCLUDED_MODEL_HINTS = ("coder", "vl", "vision", "guard", "embed", "math", "thinking", "r1", "ocr", "audio")
# 한 번 성공한 모델은 다음 요청부터 가장 먼저 시도
_working_model: str | None = None
_discovered_models: list[str] | None = None


def rank_router_models(model_ids: list[str]) -> list[str]:
    """라우터가 제공하는 모델 ID 목록을 선호 계열 순으로 정렬하고 특수 목적 모델을 제외합니다."""
    usable = [m for m in model_ids if not any(h in m.lower() for h in _EXCLUDED_MODEL_HINTS)]

    def score(model_id: str) -> int:
        for rank, prefix in enumerate(_PREFERRED_MODEL_PREFIXES):
            if model_id.startswith(prefix):
                return rank
        return len(_PREFERRED_MODEL_PREFIXES)

    return sorted(usable, key=score)


def discover_router_models(hf_token: str, timeout: float = 10.0) -> list[str]:
    """HF 라우터에서 현재 제공 중인 채팅 모델 목록을 1회 조회해 캐싱합니다."""
    global _discovered_models
    if _discovered_models is not None:
        return _discovered_models
    try:
        with httpx2.Client(timeout=timeout) as client:
            resp = client.get(HF_ROUTER_MODELS_URL, headers={"Authorization": f"Bearer {hf_token}"})
            resp.raise_for_status()
            ids = [str(item.get("id")) for item in resp.json().get("data", []) if item.get("id")]
        _discovered_models = rank_router_models(ids)
    except Exception as exc:  # 목록 조회 실패 시 설정 모델만 사용
        logger.warning("HF router model discovery failed: %s", exc)
        _discovered_models = []
    return _discovered_models


def _status_code(exc: Exception) -> int | None:
    """HF 예외에서 HTTP 상태 코드를 꺼냅니다 (없으면 None)."""
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


_FRIENDLY_HTTP_ERRORS = {
    401: "HF 토큰이 유효하지 않음",
    402: "HF 무료 추론 크레딧 소진",
    403: "HF 토큰에 Inference Providers 권한 없음",
    429: "HF 요청 한도 초과, 잠시 후 다시 시도",
}


def _error_summary(exc: Exception) -> str:
    """화면 안내용으로 오류를 짧게 요약합니다 (자주 나는 상태 코드는 한국어 안내로 변환)."""
    code = _status_code(exc)
    if code in _FRIENDLY_HTTP_ERRORS:
        return f"{_FRIENDLY_HTTP_ERRORS[code]} (HTTP {code})"
    detail = " ".join(str(exc).split())
    m = re.search(r"'message':\s*['\"]([^'\"]+)", detail)
    if m:
        detail = m.group(1)
    detail = re.sub(r"https?://\S+", "", detail)  # URL · 요청 ID는 화면에서 제외
    prefix = f"HTTP {code}" if code else type(exc).__name__
    return f"{prefix} {detail[:80]}".strip()


def _is_model_unavailable(exc: Exception) -> bool:
    """다른 모델로 바꾸면 해결될 수 있는 오류인지 판별합니다.

    401(토큰) · 402(크레딧 소진) · 403(권한) · 429(요청 한도)는 모델을 바꿔도 같으므로 False,
    모델 미지원 · 미배포 · 제공자 서버 오류(5xx) 등은 다음 후보로 넘어가도록 True를 돌려줍니다.
    """
    code = _status_code(exc)
    if code in (401, 402, 403, 429):
        return False
    if code is not None and (code >= 500 or code in (400, 404, 408, 422)):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("model_not_supported", "not supported", "404", "not found", "no provider", "timeout"))


# 사진의 '주인공'이 되는 구체적 대상(음식 · 명소 · 동물)은 검색어 맨 앞에 둠
# (Unsplash 완화 검색이 앞 2단어만 남기므로 분위기 단어보다 우선해야 함)
_SPECIFIC_KO = frozenset(
    {
        "고양이", "강아지", "짜장면", "짬뽕", "중국집", "중식", "한식", "라멘", "초밥", "파스타", "피자",
        "버거", "디저트", "케이크", "빵", "레스토랑", "파인다이닝", "파인 다이닝", "와인", "스테이크",
        "브런치", "칵테일", "떡볶이", "포장마차", "김밥", "비빔밥", "삼겹살", "불고기", "치킨", "순대",
        "어묵", "붕어빵", "호떡", "국밥", "냉면", "라면", "전통시장", "한옥", "한복", "경복궁", "남산", "한강",
    }
)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response string."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON is not an object.")
    return data


def fallback_parse_intent(
    user_message: str,
    previous_intent: SearchIntent | None = None,
    translator: Callable[[str], str] | None = None,
) -> SearchIntent:
    """LLM을 쓸 수 없을 때의 대체 파서.

    비율 · 색상은 규칙으로 추출하고, 검색어는 ① 로컬 번역 모델(translator)이 있으면 한국어 원문을
    영어로 번역해 만들고 ② 번역기가 없거나 실패하면 한국어 단어 사전으로 만듭니다.
    """
    # 'ㄴ', 'ㅋㅋ'처럼 오타로 남은 낱자모는 번역 · 검색어에 섞이지 않도록 제거
    text = " ".join(re.sub(r"[\u3131-\u318e]+", " ", user_message).split())
    lowered = text.lower()

    orientation: str | None = previous_intent.orientation if previous_intent else None
    if any(k in text for k in ("세로", "모바일", "폰 배경", "핸드폰")):
        orientation = "portrait"
    elif any(k in text for k in ("가로", "와이드", "PC", "데스크탑", "배경화면")):
        orientation = "landscape"
    elif "정사각" in text:
        orientation = "squarish"

    color: str | None = previous_intent.color if previous_intent else None
    color_rules = [
        (("흑백", "모노"), "black_and_white"),
        (("어두", "블랙", "검정", "야경"), "black"),
        (("화이트", "하얀", "밝은"), "white"),
        (("파란", "블루", "바다", "시원"), "blue"),
        (("초록", "그린", "숲"), "green"),
        (("따뜻", "오렌지", "노을", "웜톤"), "orange"),
        (("노란", "파스텔"), "yellow"),
    ]
    for keywords, mapped in color_rules:
        if any(k in text for k in keywords):
            color = mapped
            break

    # "포장 마차"처럼 띄어 써도 인식되도록 공백을 뺀 문장도 함께 비교
    compact = text.replace(" ", "")
    matched_pairs = [(ko, en) for ko, en in _KO_KEYWORD_MAP.items() if ko in text or ko.replace(" ", "") in compact]
    # 구체적 대상 → 분위기 · 장소 순으로 정렬 (예: '길거리 떡볶이' → 'tteokbokki street')
    matched_pairs.sort(key=lambda pair: 0 if pair[0] in _SPECIFIC_KO else 1)
    matched_terms = [en for _, en in matched_pairs]
    # 용어집이 문장의 한국어 단어를 거의 다 설명하면 번역을 덧붙이지 않음 (오역 단어 유입 방지)
    leftover = compact
    for ko, _ in sorted(matched_pairs, key=lambda pair: -len(pair[0])):
        leftover = leftover.replace(ko.replace(" ", ""), "")
    for filler in _FILLER_WORDS:
        leftover = leftover.replace(filler.replace(" ", ""), "")
    glossary_covers_all = bool(matched_pairs) and len(re.findall(r"[\uac00-\ud7a3]", leftover)) <= 1
    # "파인다이닝"과 "다이닝"처럼 겹치는 사전 키워드는 한 번만 사용
    unique_terms: list[str] = []
    for term in matched_terms:
        if not any(term in kept for kept in unique_terms):
            unique_terms.append(term)
    # "세로로 바꿔줘"처럼 조건만 고치는 후속 요청이면 이전 검색어를 유지
    is_refinement = previous_intent is not None and any(k in text for k in _REFINE_HINTS)

    # 요청형 군더더기 표현을 지운 원문 (번역 · 원문 검색 공용)
    cleaned = text
    for filler in _FILLER_WORDS:
        cleaned = cleaned.replace(filler, " ")
    cleaned = " ".join(cleaned.split())

    query_source = "keywords"
    translated_sentence = ""
    query = ""
    # ① 로컬 번역: 새 주제를 말한 한국어 요청이면 사전 없이 번역으로 검색어 생성
    if (
        translator is not None
        and cleaned
        and contains_korean(cleaned)
        and not glossary_covers_all
        and not (is_refinement and not unique_terms)
    ):
        try:
            translated_sentence = translator(cleaned).strip()
            translated_keywords = to_search_keywords(translated_sentence)
            # 용어집에 있는 한국 고유 단어(떡볶이 · 포장마차 등)는 오역을 막기 위해 우선 사용하고,
            # 나머지 의미는 번역 결과로 채웁니다 (중복 단어 제거, 최대 5단어 — 용어집 단어가 앞에 오므로
            # 번역 모델의 오역 단어는 뒤로 밀려 잘려 나갑니다).
            merged: list[str] = []
            for word in " ".join(unique_terms).split() + translated_keywords.split():
                if word not in merged:
                    merged.append(word)
            query = " ".join(merged[:5]) if unique_terms else translated_keywords
            if query:
                query_source = "translator"
        except Exception as exc:  # 모델 다운로드 · 로딩 실패 시 사전 방식으로 계속 진행
            logger.warning("Local translator failed (%s); using keyword dictionary.", exc)
            query = ""

    # ② 단어 사전 (번역기를 못 쓴 경우)
    if not query:
        if unique_terms:
            query = " ".join(unique_terms[:4])
        elif re.search(r"[a-zA-Z]{2,}", lowered):
            query = text[:60]
        elif previous_intent and is_refinement:
            query = previous_intent.query
        else:
            # 사전에 없는 한국어는 원문 그대로 검색에 사용
            query = cleaned[:60] or (previous_intent.query if previous_intent else "aesthetic photography")

    if query_source == "translator":
        clip_subject = query if unique_terms else to_search_keywords(translated_sentence, max_words=16)
        clip_prompt = f"A high quality aesthetic photograph of {clip_subject}"
        reply = (
            f"'{text}' 느낌의 사진을 찾아봤어요. "
            "원하는 분위기나 색감, 가로·세로를 더 말씀해 주시면 다시 찾아드릴게요."
        )
    else:
        clip_prompt = f"A high quality aesthetic photograph of {query}"
        reply = (
            f"'{text}'에 어울리는 사진을 찾아봤어요. "
            "원하는 분위기나 색감, 가로·세로를 더 말씀해 주시면 다시 찾아드릴게요."
        )
    return SearchIntent(
        query=query,
        clip_prompt=clip_prompt,
        reply=reply,
        orientation=orientation,
        color=color,
        used_llm=False,
        query_source=query_source,
    )


def _build_messages(history: list[dict[str, str]], previous_intent: SearchIntent | None) -> list[dict[str, str]]:
    """시스템 프롬프트 + 이전 검색 상태 + 최근 대화 6턴으로 LLM 입력 메시지를 구성합니다."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if previous_intent is not None:
        messages.append(
            {
                "role": "system",
                "content": (
                    f"Previous active search state: query='{previous_intent.query}', "
                    f"orientation={previous_intent.orientation}, color={previous_intent.color}. "
                    "Keep relevant context if the user asks to refine."
                ),
            }
        )
    # 최근 6개 대화 턴만 전달하여 응답 속도 유지
    for turn in history[-6:]:
        role = turn.get("role", "user")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": turn.get("content", "")})
    return messages


def _intent_from_llm_json(parsed: dict[str, Any], previous_intent: SearchIntent | None, model_id: str) -> SearchIntent:
    """LLM이 돌려준 JSON을 검증해 SearchIntent로 변환합니다."""
    query = str(parsed.get("query") or "").strip() or (
        previous_intent.query if previous_intent else "aesthetic photography"
    )
    clip_prompt = str(parsed.get("clip_prompt") or query).strip()
    raw_orientation = parsed.get("orientation")
    orientation = raw_orientation if isinstance(raw_orientation, str) and raw_orientation in VALID_ORIENTATIONS else None
    raw_color = parsed.get("color")
    color = raw_color if isinstance(raw_color, str) and raw_color in VALID_COLORS else None
    reply = str(parsed.get("reply") or "").strip() or (
        "말씀하신 느낌에 어울리는 사진을 찾아봤어요. 더 원하는 분위기가 있으면 알려 주세요."
    )
    return SearchIntent(
        query=query,
        clip_prompt=clip_prompt,
        reply=reply,
        orientation=orientation,
        color=color,
        used_llm=True,
        llm_model=model_id,
    )


def parse_chat_intent(
    history: list[dict[str, str]],
    hf_token: str,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    previous_intent: SearchIntent | None = None,
    max_model_attempts: int = 4,
    translator: Callable[[str], str] | None = None,
) -> SearchIntent:
    """HF Inference Providers로 멀티턴 의도를 분석합니다.

    설정 모델이 지원 중단되면 라우터의 현재 제공 모델 목록에서 자동으로 대체 모델을 찾고,
    모두 실패하면 키워드 규칙 파서로 전환하면서 실패 원인을 SearchIntent에 남깁니다.
    """
    global _working_model
    latest_user_msg = next(
        (m["content"] for m in reversed(history) if m.get("role") == "user"),
        "",
    )
    token = hf_token.strip()
    if not token:
        return replace(fallback_parse_intent(latest_user_msg, previous_intent, translator), fallback_reason="HF_TOKEN 미설정")

    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        return replace(fallback_parse_intent(latest_user_msg, previous_intent, translator), fallback_reason="huggingface_hub 미설치")

    client = InferenceClient(api_key=token)
    messages = _build_messages(history, previous_intent)

    # 시도 순서: 직전에 성공한 모델 → 설정 모델 → 라우터가 현재 제공하는 모델
    candidates: list[str] = []
    for m in (_working_model, model_id):
        if m and m not in candidates:
            candidates.append(m)

    last_error = "알 수 없는 오류"
    attempts = 0
    discovered = False
    idx = 0
    while attempts < max_model_attempts:
        if idx >= len(candidates):
            if discovered:
                break
            discovered = True
            for m in discover_router_models(token):
                if m not in candidates:
                    candidates.append(m)
            if idx >= len(candidates):
                break
        current = candidates[idx]
        idx += 1
        attempts += 1
        try:
            completion = client.chat_completion(
                model=current,
                messages=messages,
                max_tokens=300,
                temperature=0.3,
            )
            raw_content = completion.choices[0].message.content or ""
            intent = _intent_from_llm_json(extract_json_object(raw_content), previous_intent, current)
            if current != model_id:
                logger.info("HF chat model '%s' unavailable; switched to '%s'.", model_id, current)
            _working_model = current
            return intent
        except Exception as exc:
            last_error = f"{current}: {_error_summary(exc)}"
            if _is_model_unavailable(exc):
                logger.warning("HF chat model unavailable (%s); trying next candidate.", current)
                continue
            # 인증 · 사용량 초과 · 네트워크 오류 등은 모델을 바꿔도 해결되지 않으므로 즉시 대체 파서로 전환
            logger.warning("HF Inference API failed (%s): %s", current, exc)
            break

    logger.warning("All HF chat model attempts failed (%s); using fallback parser.", last_error)
    return replace(fallback_parse_intent(latest_user_msg, previous_intent, translator), fallback_reason=last_error)
