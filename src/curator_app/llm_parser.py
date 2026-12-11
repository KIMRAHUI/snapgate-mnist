"""Conversational NLP intent parser using Hugging Face Inference API with rule fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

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
- "reply": natural, concise Korean reply (1 to 2 sentences) explaining what photos you curated
  and suggesting a helpful follow-up refinement. No emojis.
"""

_KO_KEYWORD_MAP: dict[str, str] = {
    "카페": "cozy cafe",
    "커피": "coffee",
    "비": "rainy",
    "야경": "night city lights",
    "서울": "seoul",
    "바다": "ocean",
    "해변": "beach",
    "숲": "forest",
    "자연": "nature",
    "고양이": "cat",
    "강아지": "puppy",
    "미니멀": "minimalist",
    "건축": "architecture",
    "노을": "sunset",
    "눈": "snow winter",
    "꽃": "flowers",
    "창가": "window",
    "따뜻": "warm aesthetic",
    "어두": "dark moody",
    "감성": "aesthetic",
}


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


def fallback_parse_intent(user_message: str, previous_intent: SearchIntent | None = None) -> SearchIntent:
    """Deterministic Korean/English fallback parser when HF_TOKEN is absent or API fails."""
    text = user_message.strip()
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

    matched_terms = [en for ko, en in _KO_KEYWORD_MAP.items() if ko in text]
    if matched_terms:
        query = " ".join(matched_terms[:4])
    elif re.search(r"[a-zA-Z]{2,}", lowered):
        query = text[:60]
    elif previous_intent:
        query = previous_intent.query
    else:
        query = "aesthetic photography"

    clip_prompt = f"A high quality aesthetic photograph of {query}"
    reply = (
        f"'{text}' 요청에 맞춰 관련 사진을 찾고 CLIP 유사도 순으로 정렬했습니다. "
        "원하는 분위기나 비율(가로/세로)이 있으면 이어서 말씀해 주세요."
    )
    return SearchIntent(
        query=query,
        clip_prompt=clip_prompt,
        reply=reply,
        orientation=orientation,
        color=color,
        used_llm=False,
    )


def parse_chat_intent(
    history: list[dict[str, str]],
    hf_token: str,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    previous_intent: SearchIntent | None = None,
) -> SearchIntent:
    """Use Hugging Face InferenceClient chat_completion to parse multi-turn image search intent."""
    latest_user_msg = next(
        (m["content"] for m in reversed(history) if m.get("role") == "user"),
        "",
    )
    if not hf_token.strip():
        return fallback_parse_intent(latest_user_msg, previous_intent)

    try:
        from huggingface_hub import InferenceClient

        client = InferenceClient(api_key=hf_token.strip())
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

        completion = client.chat_completion(
            model=model_id,
            messages=messages,
            max_tokens=300,
            temperature=0.3,
        )
        raw_content = completion.choices[0].message.content or ""
        parsed = extract_json_object(raw_content)

        query = str(parsed.get("query") or "").strip() or (
            previous_intent.query if previous_intent else "aesthetic photography"
        )
        clip_prompt = str(parsed.get("clip_prompt") or query).strip()
        raw_orientation = parsed.get("orientation")
        orientation = (
            str(raw_orientation)
            if isinstance(raw_orientation, str) and raw_orientation in VALID_ORIENTATIONS
            else None
        )
        raw_color = parsed.get("color")
        color = (
            str(raw_color)
            if isinstance(raw_color, str) and raw_color in VALID_COLORS
            else None
        )
        reply = str(parsed.get("reply") or "").strip() or (
            f"'{query}' 키워드로 후보 이미지를 찾고 CLIP 유사도 순으로 정렬했습니다."
        )
        return SearchIntent(
            query=query,
            clip_prompt=clip_prompt,
            reply=reply,
            orientation=orientation,
            color=color,
            used_llm=True,
        )
    except Exception as exc:
        logger.warning("HF Inference API failed (%s); using fallback parser.", exc)
        return fallback_parse_intent(latest_user_msg, previous_intent)
