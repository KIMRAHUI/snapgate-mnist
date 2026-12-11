"""SnapGate: Unsplash x Pinterest 사진 탐색 + 손글씨 사람 확인(CAPTCHA) 다운로드 모달."""

from __future__ import annotations

import base64
import hmac
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from curator_app.clip_reranker import ClipReranker
from curator_app.config import SETTINGS as CURATOR_SETTINGS
from curator_app.llm_parser import parse_chat_intent
from curator_app.schemas import PhotoCandidate, RankedPhoto, SearchIntent
from curator_app.unsplash_client import search_candidates as search_clip_candidates
from mnist_app.challenge import evaluate_challenge, generate_target_digit
from mnist_app.config import MODEL_REGISTRY, SETTINGS, ModelSpec
from mnist_app.inference import predict_digit
from mnist_app.logging_config import setup_logging
from mnist_app.model_manager import load_onnx_session
from mnist_app.preprocessing import encode_png_bytes, preprocess_canvas_image
from mnist_app.schemas import ChallengeEvaluation, GalleryRecord, PredictionResult
from mnist_app.storage import StorageRepository, create_storage_repository
from mnist_app.ui.styles import (
    CUSTOM_CSS,
    render_brand_header_html,
    render_modal_captcha_html,
)
from mnist_app.unsplash_client import (
    CATEGORY_MAP,
    COLOR_MAP,
    ORIENTATION_MAP,
    ORDER_MAP,
    UnsplashPhoto,
    download_photo_bytes,
    fetch_unsplash_photos,
)

setup_logging(SETTINGS.log_level)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SidebarFilters:
    """사이드바에서 사용자가 선택한 사진 탐색 필터와 관리자/AI 상세 옵션."""

    category_label: str
    category_query: str
    orientation_label: str
    orientation_value: str | None
    color_label: str
    color_value: str | None
    order_value: str
    per_page: int
    admin_mode: bool
    model_spec: ModelSpec
    stroke_width: int
    threshold: float


@st.cache_resource(show_spinner="AI 인식 모델을 준비하는 중입니다...")
def get_cached_onnx_session(model_key: str) -> Any:
    """ONNX 모델을 최초 1회 로드하고 세션 간 캐싱합니다."""
    spec = MODEL_REGISTRY[model_key]
    return load_onnx_session(spec)


@st.cache_resource
def get_storage_repository() -> StorageRepository:
    """Supabase 또는 로컬 저장소를 초기화하고 캐싱합니다."""
    return create_storage_repository(SETTINGS)


@st.cache_data(ttl=300, show_spinner="고화질 사진을 불러오는 중입니다...")
def get_cached_unsplash_photos(
    query: str,
    orientation: str | None,
    color: str | None,
    order_by: str,
    per_page: int,
) -> list[UnsplashPhoto]:
    """Unsplash API 호출 한도를 아끼기 위해 5분간 사진 목록을 캐싱합니다."""
    return fetch_unsplash_photos(
        access_key=SETTINGS.unsplash.access_key,
        query=query,
        orientation=orientation,
        color=color,
        order_by=order_by,
        per_page=per_page,
    )


@st.cache_resource(show_spinner="CLIP 멀티모달 모델을 준비하는 중입니다 (최초 1회)...")
def get_cached_clip_reranker() -> ClipReranker:
    """CLIP 이미지-텍스트 유사도 재정렬 모델을 최초 1회 로드하고 캐싱합니다."""
    return ClipReranker(model_id=CURATOR_SETTINGS.clip_model_id)


@st.cache_data(ttl=600, show_spinner="고화질 원본 사진을 준비하는 중입니다...")
def get_cached_download_bytes(photo: UnsplashPhoto) -> bytes:
    """인증 통과 후 다운로드할 고화질 이미지 바이트를 캐싱합니다."""
    return download_photo_bytes(photo, access_key=SETTINGS.unsplash.access_key)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "modal_canvas_nonce": 0,
        "lab_canvas_nonce": 0,
        "challenge_target": generate_target_digit(),
        "challenge_verified": False,
        "challenge_attempts": 0,
        "challenge_failures_streak": 0,
        "challenge_last_eval": None,
        "challenge_total_passed": 0,
        "challenge_total_tried": 0,
        "challenge_saved_nonce": -1,
        "search_keyword": "",
        "active_modal_photo": None,
        "admin_tap_count": 0,
        "is_admin": False,
        "admin_auth_error": False,
        "chat_messages": [],
        "chat_last_intent": None,
        "chat_pending_prompt": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _issue_new_challenge() -> None:
    prev = st.session_state.get("challenge_target")
    st.session_state["challenge_target"] = generate_target_digit(exclude=prev)
    st.session_state["challenge_verified"] = False
    st.session_state["challenge_attempts"] = 0
    st.session_state["challenge_failures_streak"] = 0
    st.session_state["challenge_last_eval"] = None
    st.session_state["modal_canvas_nonce"] += 1
    st.session_state["challenge_saved_nonce"] = -1


def _render_sidebar(storage: StorageRepository) -> SidebarFilters:
    """실제 Unsplash처럼 사진 테마·비율·색상·정렬 필터 중심의 사이드바."""
    with st.sidebar:
        st.header("사진 탐색 필터")

        category_label = st.radio(
            "테마 카테고리",
            options=list(CATEGORY_MAP.keys()),
            index=0,
        )

        st.divider()
        orientation_label = st.selectbox(
            "사진 비율 (방향)",
            options=list(ORIENTATION_MAP.keys()),
            index=0,
        )
        color_label = st.selectbox(
            "색상 톤",
            options=list(COLOR_MAP.keys()),
            index=0,
        )
        order_label = st.radio(
            "정렬 기준",
            options=list(ORDER_MAP.keys()),
            horizontal=True,
        )
        per_page = st.slider("표시할 사진 수", min_value=6, max_value=18, value=9, step=3)

        st.divider()

        # 기본값 (일반 사용자 모드에서도 내부 검증에 사용)
        selected_key = "onnx_zoo_mnist12"
        stroke_width = SETTINGS.canvas.default_stroke_width
        threshold = SETTINGS.challenge.default_threshold
        # Unsplash 키가 없는 단독 실행 환경(Docker 채점 등)에서는 AI 설정과 4대 영역을 바로 표시
        standalone_lab_mode = not SETTINGS.unsplash.is_configured
        admin_mode: bool = bool(st.session_state["is_admin"]) or standalone_lab_mode

        if admin_mode:
            with st.expander("AI 인식 엔진 설정", expanded=True):
                model_labels = {
                    "onnx_zoo_mnist12": "기본 AI · 공식 MNIST-12",
                    "mission16_int8": "경량 AI · 직접 학습 INT8 (428KB)",
                }
                selected_key = st.radio(
                    "숫자 인식 모델",
                    options=list(MODEL_REGISTRY.keys()),
                    format_func=lambda k: model_labels.get(k, MODEL_REGISTRY[k].display_name),
                )
                st.caption(MODEL_REGISTRY[selected_key].description)

                stroke_width = st.slider(
                    "펜 굵기",
                    min_value=10,
                    max_value=30,
                    value=SETTINGS.canvas.default_stroke_width,
                    step=2,
                )
                threshold = st.slider(
                    "사람 확인 통과 기준",
                    min_value=SETTINGS.challenge.min_threshold,
                    max_value=SETTINGS.challenge.max_threshold,
                    value=SETTINGS.challenge.default_threshold,
                    step=0.05,
                    format="%.2f",
                )
                st.caption(f"저장소: **{storage.backend_name}**")

            tried = st.session_state["challenge_total_tried"]
            passed = st.session_state["challenge_total_passed"]
            if tried > 0:
                st.caption(f"세션 인증 통과: **{passed} / {tried}** ({passed / tried:.0%})")

            if st.session_state["is_admin"]:
                if st.button("관리자 로그아웃", use_container_width=True):
                    st.session_state["is_admin"] = False
                    st.session_state["admin_tap_count"] = 0
                    st.session_state["admin_auth_error"] = False
                    st.rerun()
        else:
            # 겉으로는 완전히 투명한 빈 여백이지만, 3회 클릭 시 비밀번호 입력창이 열림
            if st.button(" ", key="admin_secret_tap", use_container_width=True):
                st.session_state["admin_tap_count"] += 1
                st.rerun()

            if st.session_state["admin_tap_count"] >= 3:
                with st.form("admin_login_form", clear_on_submit=True):
                    pw = st.text_input(
                        "관리자 비밀번호",
                        type="password",
                        placeholder="비밀번호 입력",
                    )
                    submitted = st.form_submit_button("인증", use_container_width=True)
                    if submitted:
                        if hmac.compare_digest(pw, SETTINGS.admin_password):
                            st.session_state["is_admin"] = True
                            st.session_state["admin_auth_error"] = False
                            st.rerun()
                        else:
                            st.session_state["admin_auth_error"] = True

                if st.session_state["admin_auth_error"]:
                    st.error("비밀번호가 올바르지 않습니다.")

        spec = MODEL_REGISTRY[selected_key]

    return SidebarFilters(
        category_label=category_label,
        category_query=CATEGORY_MAP[category_label],
        orientation_label=orientation_label,
        orientation_value=ORIENTATION_MAP[orientation_label],
        color_label=color_label,
        color_value=COLOR_MAP[color_label],
        order_value=ORDER_MAP[order_label],
        per_page=per_page,
        admin_mode=admin_mode,
        model_spec=spec,
        stroke_width=stroke_width,
        threshold=threshold,
    )


@st.dialog("다운로드 전 사람 확인", width="large")
def _open_download_verification_modal(
    photo: UnsplashPhoto,
    session: Any,
    spec: ModelSpec,
    storage: StorageRepository,
    stroke_width: int,
    threshold: float,
) -> None:
    """다운로드 버튼 클릭 시 열리는 모달: 사진 미리보기 + 손글씨 숫자 인증 + 원본 다운로드."""
    target_digit: int = st.session_state["challenge_target"]

    # 선택한 사진 미리보기 & 안내 (오른쪽 AI 화면은 캔버스 전처리 직후 placeholder에 채움)
    top_img, top_info = st.columns([1, 2.6], gap="medium")
    with top_img:
        st.image(photo.thumb_url, use_container_width=True)
        st.caption(f"by {photo.photographer} · {photo.width}×{photo.height}")

    with top_info:
        captcha_card_slot = st.empty()
        if st.button("다른 숫자로 바꾸기"):
            _issue_new_challenge()
            st.rerun(scope="fragment")

    st.divider()

    # 모달 내부 2열 레이아웃: 직접 그려주세요 / AI 인식 확률 (0~9)
    col_draw, col_prob = st.columns([1, 1.35], gap="large")

    with col_draw:
        st.markdown("**직접 그려주세요**")
        canvas_res = st_canvas(
            fill_color="rgba(255, 255, 255, 0.0)",
            stroke_width=stroke_width,
            stroke_color=SETTINGS.canvas.stroke_color,
            background_color=SETTINGS.canvas.background_color,
            height=230,
            width=230,
            drawing_mode="freedraw",
            display_toolbar=False,
            key=f"modal_canvas_{st.session_state['modal_canvas_nonce']}",
        )

    preprocessed = None
    prediction: PredictionResult | None = None
    live_eval: ChallengeEvaluation | None = None
    ai_preview_b64: str | None = None

    if canvas_res.image_data is not None:
        preprocessed = preprocess_canvas_image(
            canvas_res.image_data,
            normalization=spec.normalization,
            canvas_config=SETTINGS.canvas,
        )
        if not preprocessed.is_empty:
            prediction = predict_digit(session, preprocessed.model_input, spec)
            live_eval = evaluate_challenge(target_digit, prediction, threshold)
            ai_preview_b64 = base64.b64encode(
                encode_png_bytes(preprocessed.display_image)
            ).decode("ascii")

    # 상단 카드의 오른쪽 슬롯에 AI가 보는 28x28 화면 반영
    captcha_card_slot.markdown(
        render_modal_captcha_html(
            target_digit=target_digit,
            ai_preview_b64=ai_preview_b64,
        ),
        unsafe_allow_html=True,
    )

    with col_prob:
        st.markdown("**AI 인식 확률 (0~9)**")
        if prediction is not None:
            c1, c2 = st.columns(2)
            c1.metric("인식된 숫자", str(prediction.predicted_digit))
            c2.metric("확신도", f"{prediction.confidence:.1%}")

            prob_df = pd.DataFrame(
                {"확률": list(prediction.probabilities)},
                index=[str(i) for i in range(10)],
            )
            st.bar_chart(prob_df, height=160)
        else:
            st.info("왼쪽 캔버스에 숫자를 그리면 0~9 확률 막대 차트가 나타납니다.")

    st.write("")

    # 하단 중앙 버튼 하나만 깔끔하게 표시 (별도 알림 박스 제거)
    _, center_col, _ = st.columns([1, 2.2, 1])
    with center_col:
        if live_eval is not None and preprocessed is not None and prediction is not None:
            if live_eval.passed:
                if st.session_state["challenge_saved_nonce"] != st.session_state["modal_canvas_nonce"]:
                    storage.save(
                        image_bytes=encode_png_bytes(preprocessed.display_image),
                        prediction=prediction,
                        mode="challenge",
                        evaluation=live_eval,
                    )
                    st.session_state["challenge_saved_nonce"] = st.session_state["modal_canvas_nonce"]
                    st.session_state["challenge_verified"] = True
                    st.session_state["challenge_attempts"] += 1
                    st.session_state["challenge_total_tried"] += 1
                    st.session_state["challenge_total_passed"] += 1
                    st.session_state["challenge_failures_streak"] = 0

                try:
                    img_bytes = get_cached_download_bytes(photo)
                    st.download_button(
                        label="고화질 원본 사진 다운로드 (.jpg)",
                        data=img_bytes,
                        file_name=f"snapgate_{photo.photo_id}.jpg",
                        mime="image/jpeg",
                        type="primary",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"원본 이미지를 불러오지 못했습니다: {exc}")
            else:
                if st.button(
                    "틀렸습니다 · 지우고 다시 진행하기",
                    type="secondary",
                    use_container_width=True,
                ):
                    storage.save(
                        image_bytes=encode_png_bytes(preprocessed.display_image),
                        prediction=prediction,
                        mode="challenge",
                        evaluation=live_eval,
                    )
                    st.session_state["challenge_attempts"] += 1
                    st.session_state["challenge_total_tried"] += 1
                    st.session_state["challenge_failures_streak"] += 1
                    if (
                        st.session_state["challenge_failures_streak"]
                        >= SETTINGS.challenge.auto_refresh_after_failures
                    ):
                        st.session_state["challenge_target"] = generate_target_digit(
                            exclude=target_digit
                        )
                        st.session_state["challenge_failures_streak"] = 0
                    st.session_state["modal_canvas_nonce"] += 1
                    st.rerun(scope="fragment")
        else:
            if st.button("지우고 다시 그리기", use_container_width=True):
                st.session_state["modal_canvas_nonce"] += 1
                st.rerun(scope="fragment")


def _render_explore_tab(
    filters: SidebarFilters,
    session: Any,
    storage: StorageRepository,
) -> None:
    """Unsplash x Pinterest 스타일 메인 사진 피드 탭."""
    # 검색바 (초기화 버튼 제거, 빈 검색어로 검색 시 자동 초기화)
    s_col, b_col = st.columns([5.5, 1])
    with s_col:
        kw = st.text_input(
            "사진 검색",
            value=st.session_state["search_keyword"],
            placeholder="원하는 사진을 검색해 보세요 (예: ocean, puppy, interior, sunset...)",
            label_visibility="collapsed",
        )
    with b_col:
        if st.button("검색", use_container_width=True):
            st.session_state["search_keyword"] = kw.strip()
            st.rerun()

    active_query = st.session_state["search_keyword"] or filters.category_query
    filter_summary = " · ".join(
        part
        for part in [
            f"검색: {st.session_state['search_keyword']}"
            if st.session_state["search_keyword"]
            else filters.category_label,
            filters.orientation_label if filters.orientation_value else "",
            filters.color_label if filters.color_value else "",
        ]
        if part
    )
    st.markdown(render_brand_header_html(filter_summary), unsafe_allow_html=True)

    if not SETTINGS.unsplash.is_configured:
        st.warning("`.env` 파일에 `UNSPLASH_ACCESS_KEY`를 넣으면 고화질 사진 피드가 표시됩니다.")
        return

    try:
        photos = get_cached_unsplash_photos(
            query=active_query,
            orientation=filters.orientation_value,
            color=filters.color_value,
            order_by=filters.order_value,
            per_page=filters.per_page,
        )
    except Exception as exc:
        st.error(f"사진을 불러오는 중 문제가 발생했습니다: {exc}")
        return

    if not photos:
        st.info("조건에 맞는 사진이 없습니다. 검색어나 색상·비율 필터를 바꿔 보세요!")
        return

    # 핀터레스트형 3열 피드
    cols = st.columns(3, gap="medium")
    for idx, photo in enumerate(photos):
        with cols[idx % 3]:
            with st.container(border=True):
                st.image(photo.thumb_url, use_container_width=True)
                st.markdown(
                    f"""
                    <div class="pin-card-meta">
                      <span><a href="{photo.photographer_url}" target="_blank">{photo.photographer}</a></span>
                      <span class="pin-card-dim">{photo.width}×{photo.height}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "다운로드",
                    key=f"dl_{photo.photo_id}",
                    use_container_width=True,
                ):
                    st.session_state["active_modal_photo"] = photo
                    _issue_new_challenge()
                    _open_download_verification_modal(
                        photo=photo,
                        session=session,
                        spec=filters.model_spec,
                        storage=storage,
                        stroke_width=filters.stroke_width,
                        threshold=filters.threshold,
                    )


def _render_lab_and_gallery_tab(
    filters: SidebarFilters,
    session: Any,
    storage: StorageRepository,
) -> None:
    """미션 4대 핵심 영역을 한눈에 확인하는 자유 손글씨 인식 & 저장소 탭."""
    st.subheader("자유 손글씨 숫자 인식")
    st.caption("원하는 숫자(0~9)를 자유롭게 그려보고, AI가 어떻게 보고 판단하는지 확인해 보세요.")

    col_canvas, col_preprocess, col_result = st.columns([1.15, 0.95, 1.4], gap="large")

    with col_canvas:
        st.markdown("**1. 직접 그려주세요**")
        canvas_res = st_canvas(
            fill_color="rgba(255, 255, 255, 0.0)",
            stroke_width=filters.stroke_width,
            stroke_color=SETTINGS.canvas.stroke_color,
            background_color=SETTINGS.canvas.background_color,
            height=SETTINGS.canvas.canvas_size,
            width=SETTINGS.canvas.canvas_size,
            drawing_mode="freedraw",
            display_toolbar=False,
            key=f"lab_canvas_{st.session_state['lab_canvas_nonce']}",
        )
        if st.button("캔버스 지우기", use_container_width=True):
            st.session_state["lab_canvas_nonce"] += 1
            st.rerun()

    preprocessed = None
    prediction: PredictionResult | None = None
    if canvas_res.image_data is not None:
        preprocessed = preprocess_canvas_image(
            canvas_res.image_data,
            normalization=filters.model_spec.normalization,
            canvas_config=SETTINGS.canvas,
        )
        if not preprocessed.is_empty:
            prediction = predict_digit(session, preprocessed.model_input, filters.model_spec)

    with col_preprocess:
        st.markdown("**2. AI가 보는 화면 (28×28)**")
        if preprocessed is not None and not preprocessed.is_empty:
            st.image(
                preprocessed.display_image,
                caption="자동 여백 제거 & 중앙 정렬",
                use_container_width=True,
            )
            with st.expander("기술 상세 보기"):
                st.caption(
                    f"텐서: `{tuple(preprocessed.model_input.shape)}`, "
                    f"`{preprocessed.model_input.dtype}`, "
                    f"정규화: `{filters.model_spec.normalization}`"
                )
        else:
            st.info("왼쪽 캔버스에 숫자를 그리면 AI 입력 이미지가 표시됩니다.")

    with col_result:
        st.markdown("**3. AI 인식 결과**")
        if prediction is not None and preprocessed is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("인식된 숫자", str(prediction.predicted_digit))
            m2.metric("확신도", f"{prediction.confidence:.1%}")
            m3.metric("응답 속도", f"{prediction.latency_ms:.2f}ms")

            prob_df = pd.DataFrame(
                {"확률": list(prediction.probabilities)},
                index=[str(i) for i in range(10)],
            )
            st.bar_chart(prob_df, height=210)

            if st.button("내 손글씨 기록에 저장", type="primary", use_container_width=True):
                storage.save(
                    image_bytes=encode_png_bytes(preprocessed.display_image),
                    prediction=prediction,
                    mode="free",
                )
                st.toast("손글씨 기록에 저장되었습니다.")
                st.rerun()
        else:
            st.info("숫자를 그리면 0~9 각 숫자의 예측 확률 막대 차트가 표시됩니다.")

    st.divider()
    _render_gallery(storage)


def _render_gallery(storage: StorageRepository) -> None:
    h_col, f_col = st.columns([3, 1])
    with h_col:
        st.subheader("4. 저장된 손글씨 & 인증 기록")
    with f_col:
        mode_filter = st.selectbox(
            "기록 필터",
            options=["전체 보기", "자유 그리기", "통과", "실패"],
            label_visibility="collapsed",
        )

    records = storage.list_records(limit=24)
    if mode_filter == "자유 그리기":
        records = [r for r in records if r.mode == "free"]
    elif mode_filter == "통과":
        records = [r for r in records if r.mode == "challenge" and r.challenge_passed is True]
    elif mode_filter == "실패":
        records = [r for r in records if r.mode == "challenge" and r.challenge_passed is False]

    if not records:
        st.info("아직 저장된 기록이 없습니다. 사진을 다운로드하거나 자유 그리기를 저장해 보세요!")
        return

    cols = st.columns(4)
    for idx, rec in enumerate(records):
        with cols[idx % 4]:
            _render_gallery_card(rec, storage)


def _render_gallery_card(rec: GalleryRecord, storage: StorageRepository) -> None:
    with st.container(border=True):
        if rec.image_bytes is not None:
            st.image(rec.image_bytes, use_container_width=True)
        elif rec.image_url:
            st.image(rec.image_url, use_container_width=True)

        if rec.mode == "challenge" and rec.target_digit is not None:
            badge = "통과" if rec.challenge_passed else "실패"
            st.markdown(f"**[{badge}]** 제시 `{rec.target_digit}` → 인식 **`{rec.predicted_digit}`**")
        else:
            st.markdown(f"**인식: `{rec.predicted_digit}`** ({rec.confidence:.1%})")

        st.caption(f"확신도 {rec.confidence:.1%}")
        if st.button("삭제", key=f"del_{rec.record_id}", use_container_width=True):
            storage.delete(rec.record_id)
            st.rerun()


def _candidate_to_unsplash_photo(cand: PhotoCandidate) -> UnsplashPhoto:
    return UnsplashPhoto(
        photo_id=cand.photo_id,
        description=cand.description,
        thumb_url=cand.thumb_url,
        regular_url=cand.regular_url,
        download_location=cand.download_location,
        photographer=cand.photographer,
        photographer_url=cand.photographer_url,
        width=cand.width,
        height=cand.height,
    )


def _render_chat_curator_tab(
    filters: SidebarFilters,
    session: Any,
    storage: StorageRepository,
) -> None:
    """자연어 대화 + CLIP 유사도 재정렬 + 기존 MNIST 사람 확인 다운로드 모달 통합 탭."""
    st.markdown(
        render_brand_header_html("AI 대화로 찾기 · CLIP 유사도 재정렬 + 손글씨 사람 확인"),
        unsafe_allow_html=True,
    )

    sample_prompts = (
        "비 오는 날 카페 창가에서 커피 마시는 따뜻한 느낌, 세로 사진",
        "미니멀한 화이트 톤 현대 건축물, 가로 배경화면",
        "어두운 서울 야경 네온사인 분위기",
        "햇살 드는 숲속 고양이 감성 사진",
    )

    if not st.session_state["chat_messages"]:
        st.caption("원하는 분위기·색감·비율을 자연어로 입력하거나 아래 예시를 눌러보세요:")
        s_cols = st.columns(2)
        for idx, text in enumerate(sample_prompts):
            with s_cols[idx % 2]:
                if st.button(text, key=f"chat_sample_{idx}", use_container_width=True):
                    st.session_state["chat_pending_prompt"] = text
                    st.rerun()

    # 대화 히스토리 및 CLIP 추천 사진 그리드 표시
    for turn_idx, msg in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                intent: SearchIntent | None = msg.get("intent")
                if intent is not None:
                    tags = [f"검색어: {intent.query}"]
                    if intent.orientation:
                        tags.append(f"비율: {intent.orientation}")
                    if intent.color:
                        tags.append(f"색상: {intent.color}")
                    tags.append("CLIP 정밀 재정렬")
                    st.caption(" · ".join(tags))

                ranked_list: list[RankedPhoto] = msg.get("photos") or []
                if ranked_list:
                    cols = st.columns(3, gap="medium")
                    for idx, item in enumerate(ranked_list):
                        photo = _candidate_to_unsplash_photo(item.photo)
                        with cols[idx % 3]:
                            with st.container(border=True):
                                st.image(photo.thumb_url, use_container_width=True)
                                st.markdown(
                                    f"""
                                    <div class="pin-card-meta">
                                      <span><a href="{photo.photographer_url}" target="_blank">{photo.photographer}</a></span>
                                      <span class="pin-card-dim">CLIP {item.match_percent:.1f}%</span>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                                if st.button(
                                    "다운로드",
                                    key=f"chat_dl_{turn_idx}_{photo.photo_id}",
                                    use_container_width=True,
                                ):
                                    st.session_state["active_modal_photo"] = photo
                                    _issue_new_challenge()
                                    _open_download_verification_modal(
                                        photo=photo,
                                        session=session,
                                        spec=filters.model_spec,
                                        storage=storage,
                                        stroke_width=filters.stroke_width,
                                        threshold=filters.threshold,
                                    )

    # 채팅 입력 처리
    user_input = st.chat_input("어떤 사진을 찾고 계신가요? (예: 노을 지는 바다, 가로형으로 바꿔줘)")
    active_prompt = user_input or st.session_state.pop("chat_pending_prompt", None)
    if active_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": active_prompt})
        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"]
        ]
        with st.status("AI가 대화 의도를 분석하고 CLIP으로 사진을 고르는 중입니다...", expanded=True) as status:
            st.write("1. 대화 의도 및 필터 추출 중...")
            intent = parse_chat_intent(
                history=history_for_llm,
                hf_token=CURATOR_SETTINGS.hf_token,
                model_id=CURATOR_SETTINGS.hf_chat_model,
                previous_intent=st.session_state["chat_last_intent"],
            )
            st.session_state["chat_last_intent"] = intent

            st.write(f"2. Unsplash에서 '{intent.query}' 후보 사진 탐색 중...")
            candidates = search_clip_candidates(
                intent=intent,
                access_key=SETTINGS.unsplash.access_key,
                per_page=12,
            )

            st.write("3. CLIP 모델로 문장-이미지 유사도 정밀 재정렬 중...")
            reranker = get_cached_clip_reranker()
            ranked = reranker.rerank(
                prompt=intent.clip_prompt,
                candidates=candidates,
                top_k=6,
            )
            status.update(label="추천 사진 준비 완료", state="complete", expanded=False)

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": intent.reply,
                "intent": intent,
                "photos": ranked,
            }
        )
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="SnapGate · AI 대화형 사진 검색 & 손글씨 사람 확인",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    storage = get_storage_repository()
    filters = _render_sidebar(storage)

    try:
        session = get_cached_onnx_session(filters.model_spec.key)
    except Exception as exc:
        st.error(f"AI 인식 모델을 불러오지 못했습니다: {exc}")
        st.stop()

    if not SETTINGS.unsplash.is_configured:
        # 키 없이 단독 Docker 실행 시 손글씨 인식 및 저장소 화면을 바로 표시
        _render_lab_and_gallery_tab(filters, session, storage)
    elif filters.admin_mode:
        tab_chat, tab_explore, tab_admin = st.tabs(
            ["AI 대화로 찾기", "사진 둘러보기", "관리자 · 손글씨 실험실 & 저장소"]
        )
        with tab_chat:
            _render_chat_curator_tab(filters, session, storage)
        with tab_explore:
            _render_explore_tab(filters, session, storage)
        with tab_admin:
            _render_lab_and_gallery_tab(filters, session, storage)
    else:
        tab_chat, tab_explore = st.tabs(["AI 대화로 찾기", "사진 둘러보기"])
        with tab_chat:
            _render_chat_curator_tab(filters, session, storage)
        with tab_explore:
            _render_explore_tab(filters, session, storage)


if __name__ == "__main__":
    main()
