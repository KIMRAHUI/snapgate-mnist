# [보관용 · 미사용 코드]
# 심화 초기 버전의 단독 CLIP 큐레이터 Streamlit 화면입니다.
# 현재는 동일 기능이 mnist_app/ui/app.py의 'AI 대화로 찾기' 탭에 통합되어
# 어디에서도 import되지 않으므로, 참고용으로 남기고 전체를 주석 처리했습니다.
# 다시 사용하려면 각 줄 앞의 '# '를 제거하세요.

# """Conversational multimodal image search Streamlit app (HF LLM + CLIP)."""
#
# from __future__ import annotations
#
# from typing import Any
#
# import streamlit as st
#
# from curator_app.clip_reranker import ClipReranker
# from curator_app.config import SETTINGS
# from curator_app.llm_parser import parse_chat_intent
# from curator_app.schemas import PhotoCandidate, RankedPhoto, SearchIntent
# from curator_app.unsplash_client import download_photo_bytes, search_candidates
#
# CUSTOM_CSS = """
# <style>
# .block-container {
#     padding-top: 2.8rem !important;
# }
# .curator-title {
#     font-size: 1.65rem;
#     font-weight: 800;
#     letter-spacing: -0.02em;
#     color: #111827;
#     margin: 0;
# }
# .curator-sub {
#     font-size: 0.9rem;
#     color: #6b7280;
#     margin: 4px 0 14px 0;
# }
# .intent-pill-row {
#     display: flex;
#     flex-wrap: wrap;
#     gap: 6px;
#     margin: 6px 0 12px 0;
# }
# .intent-pill {
#     font-size: 0.76rem;
#     padding: 3px 10px;
#     border-radius: 999px;
#     background: #f1f5f9;
#     color: #334155;
#     border: 1px solid #e2e8f0;
# }
# .photo-meta {
#     display: flex;
#     justify-content: space-between;
#     align-items: center;
#     font-size: 0.78rem;
#     color: #4b5563;
#     margin: 6px 0 8px 0;
# }
# .photo-meta a {
#     color: #111827;
#     text-decoration: none;
#     font-weight: 600;
# }
# .score-badge {
#     font-size: 0.74rem;
#     font-weight: 700;
#     color: #0f766e;
#     background: #f0fdfa;
#     border: 1px solid #ccfbf1;
#     border-radius: 6px;
#     padding: 2px 6px;
# }
# </style>
# """
#
# SAMPLE_PROMPTS: tuple[str, ...] = (
#     "비 오는 날 카페 창가에서 커피 마시는 따뜻한 느낌, 세로 사진",
#     "미니멀한 화이트 톤 현대 건축물, 가로 배경화면",
#     "어두운 서울 야경 네온사인 분위기",
#     "햇살 드는 숲속 고양이 감성 사진",
# )
#
# ORIENTATION_LABELS = {
#     "landscape": "가로형",
#     "portrait": "세로형",
#     "squarish": "정사각형",
# }
#
#
# @st.cache_resource(show_spinner="CLIP 멀티모달 모델을 로드하는 중입니다 (최초 1회)...")
# def get_clip_reranker() -> ClipReranker:
#     return ClipReranker(model_id=SETTINGS.clip_model_id)
#
#
# @st.cache_data(ttl=600, show_spinner=False)
# def get_cached_download(photo: PhotoCandidate) -> bytes:
#     return download_photo_bytes(photo, access_key=SETTINGS.unsplash_access_key)
#
#
# def _init_state() -> None:
#     if "messages" not in st.session_state:
#         st.session_state["messages"] = []
#     if "last_intent" not in st.session_state:
#         st.session_state["last_intent"] = None
#     if "pending_prompt" not in st.session_state:
#         st.session_state["pending_prompt"] = None
#
#
# def _render_intent_pills(intent: SearchIntent) -> None:
#     pills = [f"검색어: {intent.query}"]
#     if intent.orientation:
#         pills.append(f"비율: {ORIENTATION_LABELS.get(intent.orientation, intent.orientation)}")
#     if intent.color:
#         pills.append(f"색상: {intent.color}")
#     pills.append(
#         "엔진: HF LLM + CLIP" if intent.used_llm else "엔진: 한국어 의도 분석 + CLIP"
#     )
#     html = "".join(f'<span class="intent-pill">{p}</span>' for p in pills)
#     st.markdown(f'<div class="intent-pill-row">{html}</div>', unsafe_allow_html=True)
#
#
# def _render_photo_grid(ranked_photos: list[RankedPhoto], turn_idx: int) -> None:
#     if not ranked_photos:
#         st.info("조건에 맞는 사진을 찾지 못했습니다. 조금 다른 표현으로 다시 말씀해 주세요.")
#         return
#
#     cols = st.columns(3, gap="medium")
#     for idx, item in enumerate(ranked_photos):
#         photo = item.photo
#         with cols[idx % 3]:
#             with st.container(border=True):
#                 st.image(photo.thumb_url, use_container_width=True)
#                 st.markdown(
#                     f"""
#                     <div class="photo-meta">
#                       <a href="{photo.photographer_url}" target="_blank">{photo.photographer}</a>
#                       <span class="score-badge">CLIP {item.match_percent:.1f}%</span>
#                     </div>
#                     """,
#                     unsafe_allow_html=True,
#                 )
#                 try:
#                     if st.button(
#                         "원본 다운로드 준비",
#                         key=f"prep_{turn_idx}_{photo.photo_id}",
#                         use_container_width=True,
#                     ):
#                         raw = get_cached_download(photo)
#                         st.download_button(
#                             label="고화질 JPG 저장",
#                             data=raw,
#                             file_name=f"curated_{photo.photo_id}.jpg",
#                             mime="image/jpeg",
#                             type="primary",
#                             key=f"dl_{turn_idx}_{photo.photo_id}",
#                             use_container_width=True,
#                         )
#                 except Exception as exc:
#                     st.error(f"다운로드 실패: {exc}")
#
#
# def _handle_user_prompt(
#     prompt_text: str,
#     candidate_pool: int,
#     top_k: int,
#     use_clip: bool,
# ) -> None:
#     st.session_state["messages"].append({"role": "user", "content": prompt_text})
#
#     history_for_llm = [
#         {"role": m["role"], "content": m["content"]}
#         for m in st.session_state["messages"]
#     ]
#     with st.status("AI가 어울리는 사진을 찾고 있습니다...", expanded=True) as status:
#         st.write("1. 대화 의도 및 필터(키워드·비율·색상) 분석 중...")
#         intent = parse_chat_intent(
#             history=history_for_llm,
#             hf_token=SETTINGS.hf_token,
#             model_id=SETTINGS.hf_chat_model,
#             previous_intent=st.session_state["last_intent"],
#         )
#         st.session_state["last_intent"] = intent
#
#         ranked: list[RankedPhoto] = []
#         error_msg: str | None = None
#
#         if not SETTINGS.has_unsplash_key:
#             error_msg = "`.env`에 `UNSPLASH_ACCESS_KEY`를 설정하면 실제 사진 검색 결과가 표시됩니다."
#         else:
#             try:
#                 st.write(f"2. Unsplash에서 '{intent.query}' 후보 사진 {candidate_pool}장 조회 중...")
#                 candidates = search_candidates(
#                     intent=intent,
#                     access_key=SETTINGS.unsplash_access_key,
#                     per_page=candidate_pool,
#                 )
#                 if use_clip and candidates:
#                     st.write("3. CLIP 멀티모달 모델로 이미지-문장 유사도 재정렬 중 (최초 1회 모델 다운로드)...")
#                     reranker = get_clip_reranker()
#                     ranked = reranker.rerank(
#                         prompt=intent.clip_prompt,
#                         candidates=candidates,
#                         top_k=top_k,
#                     )
#                 else:
#                     ranked = [
#                         RankedPhoto(photo=c, similarity=0.0, match_percent=0.0)
#                         for c in candidates[:top_k]
#                     ]
#                 status.update(label="큐레이션 완료", state="complete", expanded=False)
#             except Exception as exc:
#                 error_msg = f"사진 검색 중 오류가 발생했습니다: {exc}"
#                 status.update(label="오류 발생", state="error", expanded=True)
#
#     st.session_state["messages"].append(
#         {
#             "role": "assistant",
#             "content": intent.reply,
#             "intent": intent,
#             "photos": ranked,
#             "error": error_msg,
#         }
#     )
#
#
# def main() -> None:
#     st.set_page_config(
#         page_title="SnapGate Curator · 대화형 AI 이미지 검색",
#         layout="wide",
#     )
#     st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
#     _init_state()
#
#     with st.sidebar:
#         st.header("큐레이션 설정")
#         use_clip = st.toggle(
#             "CLIP 유사도 정밀 재정렬",
#             value=True,
#             help="Unsplash 후보 이미지를 CLIP으로 임베딩하여 대화 문장과 가장 잘 맞는 순으로 정렬합니다.",
#         )
#         candidate_pool = st.slider("후보 탐색 수", min_value=6, max_value=18, value=12, step=3)
#         top_k = st.slider("표시할 추천 사진 수", min_value=3, max_value=9, value=6, step=3)
#
#         st.divider()
#         st.caption(f"대화 모델: `{SETTINGS.hf_chat_model}`")
#         st.caption(f"CLIP 모델: `{SETTINGS.clip_model_id}`")
#         st.caption(f"HF 토큰: **{'연결됨' if SETTINGS.has_hf_token else '미설정 (Fallback)'}**")
#         st.caption(
#             f"Unsplash 키: **{'연결됨' if SETTINGS.has_unsplash_key else '미설정'}**"
#         )
#
#         st.divider()
#         if st.button("대화 기록 초기화", use_container_width=True):
#             st.session_state["messages"] = []
#             st.session_state["last_intent"] = None
#             st.rerun()
#
#     st.markdown('<p class="curator-title">SnapGate Curator</p>', unsafe_allow_html=True)
#     st.markdown(
#         '<p class="curator-sub">원하는 분위기·구도·색감을 자연어로 말하면 '
#         "LLM이 의도를 파악하고 CLIP이 가장 잘 어울리는 고화질 사진을 골라드립니다.</p>",
#         unsafe_allow_html=True,
#     )
#
#     if not st.session_state["messages"]:
#         st.caption("예시 질문으로 바로 시작해 보세요:")
#         sample_cols = st.columns(2)
#         for idx, text in enumerate(SAMPLE_PROMPTS):
#             with sample_cols[idx % 2]:
#                 if st.button(text, key=f"sample_{idx}", use_container_width=True):
#                     st.session_state["pending_prompt"] = text
#                     st.rerun()
#
#     # 기존 대화 히스토리 렌더링
#     for idx, msg in enumerate(st.session_state["messages"]):
#         with st.chat_message(msg["role"]):
#             st.write(msg["content"])
#             if msg["role"] == "assistant":
#                 intent: SearchIntent | None = msg.get("intent")
#                 if intent is not None:
#                     _render_intent_pills(intent)
#                 if msg.get("error"):
#                     st.warning(msg["error"])
#                 elif msg.get("photos") is not None:
#                     _render_photo_grid(msg["photos"], turn_idx=idx)
#
#     # 채팅 입력 또는 예시 버튼 클릭 처리
#     user_input = st.chat_input("어떤 사진을 찾고 계신가요? (예: 노을 지는 바다, 가로형으로 바꿔줘)")
#     active_prompt = user_input or st.session_state.pop("pending_prompt", None)
#     if active_prompt:
#         _handle_user_prompt(
#             prompt_text=active_prompt,
#             candidate_pool=candidate_pool,
#             top_k=top_k,
#             use_clip=use_clip,
#         )
#         st.rerun()
#
#
# if __name__ == "__main__":
#     main()
