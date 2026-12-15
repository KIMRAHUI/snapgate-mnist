"""SnapGate: Unsplash x Pinterest 사진 탐색 + 손글씨 사람 확인(CAPTCHA) 다운로드 모달."""

from __future__ import annotations

import base64
import hmac
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from curator_app.clip_reranker import ClipReranker
from curator_app.config import SETTINGS as CURATOR_SETTINGS
from curator_app.llm_parser import parse_chat_intent
from curator_app.local_translator import LocalTranslator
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


def _render_prob_chart(prob_df: pd.DataFrame, height: int) -> None:
    """0~9 확률 막대 차트를 그립니다. 가로축 숫자가 눕지 않고 똑바로 보이도록 글자 각도를 0도로 고정합니다."""
    chart_df = prob_df.reset_index()
    chart_df.columns = ["숫자", "확률"]
    chart = (
        alt.Chart(chart_df)
        .mark_bar(color="#0068c9")
        .encode(
            x=alt.X("숫자:N", sort=[str(i) for i in range(10)], axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("확률:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title=None)),
            tooltip=["숫자", alt.Tooltip("확률:Q", format=".1%")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, use_container_width=True)


# 기존: 로딩 문구가 말풍선(진행 상태 박스) 밖에 튀어나와 보여서, 호출하는 쪽에서 박스 안에 표시하도록 변경
# @st.cache_resource(show_spinner="한국어를 알아듣는 도우미를 준비하고 있어요 (처음 한 번만 조금 걸려요)...")
@st.cache_resource(show_spinner=False)
def get_cached_translator() -> LocalTranslator:
    """LLM을 쓸 수 없을 때 사용할 로컬 한→영 번역 모델을 최초 1회 로드하고 캐싱합니다."""
    return LocalTranslator(model_id=CURATOR_SETTINGS.translator_model_id)


def _translate_with_cached_model(text: str) -> str:
    """번역기를 실제로 필요할 때(LLM 실패 시)만 로드하도록 지연 호출합니다."""
    # return get_cached_translator().translate(text)  # 기존: 로딩 문구가 박스 밖에 표시됨
    with st.spinner("한국어를 알아듣는 도우미를 준비하고 있어요 (처음 한 번만 조금 걸려요)..."):
        translator = get_cached_translator()
    return translator.translate(text)


# @st.cache_resource(show_spinner="사진 고르기 도우미를 준비하고 있어요 (처음 한 번만 조금 걸려요)...")
@st.cache_resource(show_spinner=False)
def get_cached_clip_reranker() -> ClipReranker:
    """CLIP 이미지-텍스트 유사도 재정렬 모델을 최초 1회 로드하고 캐싱합니다."""
    return ClipReranker(model_id=CURATOR_SETTINGS.clip_model_id)


@st.cache_data(ttl=600, show_spinner="고화질 원본 사진을 준비하는 중입니다...")
def get_cached_download_bytes(photo: UnsplashPhoto) -> bytes:
    """인증 통과 후 다운로드할 고화질 이미지 바이트를 캐싱합니다."""
    return download_photo_bytes(photo, access_key=SETTINGS.unsplash.access_key)


# ---------------------------------------------------------------------------
# 새로고침 대비 상태 유지: 보고 있던 탭 · 필터 · 검색어는 URL 주소(쿼리 파라미터)에,
# AI 대화 기록은 서버 메모리에 대화 ID(sid)별로 보관해 새로고침 후에도 복원합니다.
# ---------------------------------------------------------------------------
_MAX_CHAT_SESSIONS = 200  # 서버 메모리에 보관할 최대 대화 수 (오래된 것부터 정리)
_ADMIN_SESSION_SECONDS = 2 * 60 * 60  # 관리자 로그인 유지 시간 (새로고침해도 2시간 유지)


@st.cache_resource
def _chat_session_store() -> "OrderedDict[str, dict[str, Any]]":
    """대화 ID별 대화 기록 저장소 (서버 프로세스가 살아 있는 동안 유지)."""
    return OrderedDict()


def _qp_get(key: str, default: str = "") -> str:
    """URL 쿼리 파라미터 값을 읽습니다."""
    value = st.query_params.get(key)
    return str(value) if value is not None else default


def _qp_set(key: str, value: str | None) -> None:
    """URL 쿼리 파라미터를 바꿉니다 (값이 기본값/비어 있으면 주소에서 제거)."""
    if value:
        if st.query_params.get(key) != value:
            st.query_params[key] = value
    elif key in st.query_params:
        del st.query_params[key]


def _restore_index(options: list[str], key: str, default_index: int = 0) -> int:
    """URL에 저장된 선택값을 위젯의 index로 바꿉니다 (없거나 잘못된 값이면 기본값)."""
    saved = _qp_get(key)
    return options.index(saved) if saved in options else default_index


def _chat_entry() -> dict[str, Any]:
    """현재 대화 ID에 해당하는 대화 기록 묶음을 돌려줍니다 (없으면 새로 만듦)."""
    sid = _qp_get("sid")
    if not sid:
        sid = uuid.uuid4().hex[:12]
        st.query_params["sid"] = sid
    store = _chat_session_store()
    if sid not in store:
        store[sid] = {"messages": [], "last_intent": None, "admin_until": 0.0}
        while len(store) > _MAX_CHAT_SESSIONS:
            store.popitem(last=False)
    store.move_to_end(sid)
    return store[sid]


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

    # 새로고침 후 복원: 대화 기록은 서버 저장소의 같은 리스트를 공유하고, 검색어는 URL에서 읽음
    if not st.session_state.get("_state_restored"):
        entry = _chat_entry()
        st.session_state["chat_messages"] = entry["messages"]
        st.session_state["chat_last_intent"] = entry["last_intent"]
        st.session_state["search_keyword"] = _qp_get("q")
        # 관리자 인증은 URL이 아니라 서버 저장소에 만료 시각으로 보관 (비밀번호 · 토큰이 주소에 남지 않음)
        st.session_state["is_admin"] = float(entry.get("admin_until", 0.0)) > time.time()
        st.session_state["_state_restored"] = True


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

        category_options = list(CATEGORY_MAP.keys())
        category_label = st.radio(
            "테마 카테고리",
            options=category_options,
            index=_restore_index(category_options, "cat"),
        )

        st.divider()
        orientation_options = list(ORIENTATION_MAP.keys())
        orientation_label = st.selectbox(
            "사진 비율 (방향)",
            options=orientation_options,
            index=_restore_index(orientation_options, "ori"),
        )
        color_options = list(COLOR_MAP.keys())
        color_label = st.selectbox(
            "색상 톤",
            options=color_options,
            index=_restore_index(color_options, "color"),
        )
        order_options = list(ORDER_MAP.keys())
        order_label = st.radio(
            "정렬 기준",
            options=order_options,
            index=_restore_index(order_options, "order"),
            horizontal=True,
        )
        saved_count = _qp_get("n")
        per_page = st.slider(
            "표시할 사진 수",
            min_value=6,
            max_value=18,
            value=int(saved_count) if saved_count in {"6", "9", "12", "15", "18"} else 9,
            step=3,
        )
        # 선택값을 URL에 기록 (기본값이면 주소를 깔끔하게 비워 둠)
        _qp_set("cat", category_label if category_label != category_options[0] else None)
        _qp_set("ori", orientation_label if orientation_label != orientation_options[0] else None)
        _qp_set("color", color_label if color_label != color_options[0] else None)
        _qp_set("order", order_label if order_label != order_options[0] else None)
        _qp_set("n", str(per_page) if per_page != 9 else None)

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
                    _chat_entry()["admin_until"] = 0.0  # 새로고침해도 다시 관리자로 돌아가지 않도록 해제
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
                            _chat_entry()["admin_until"] = time.time() + _ADMIN_SESSION_SECONDS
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
            # st.bar_chart(prob_df, height=160)  # 기존: 가로축 숫자가 누워서 표시됨
            _render_prob_chart(prob_df, height=160)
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
            placeholder="찾고 싶은 사진을 영어로 검색해 보세요 (예: ocean, puppy, sunset)",
            label_visibility="collapsed",
        )
    with b_col:
        if st.button("검색", use_container_width=True):
            st.session_state["search_keyword"] = kw.strip()
            _qp_set("q", kw.strip())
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
        st.info("맞는 사진을 찾지 못했어요. 다른 단어로 검색하거나 색상·비율 필터를 바꿔 보세요.")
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
            # st.bar_chart(prob_df, height=210)  # 기존: 가로축 숫자가 누워서 표시됨
            _render_prob_chart(prob_df, height=210)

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


_GALLERY_PAGE_SIZE = 8  # 저장된 손글씨 & 인증 기록: 한 페이지에 보여줄 개수
_GALLERY_FETCH_LIMIT = 200  # 페이지 나누기를 위해 한 번에 불러올 최대 기록 수


def _render_gallery(storage: StorageRepository) -> None:
    h_col, f_col = st.columns([3, 1])
    with h_col:
        st.subheader("4. 저장된 손글씨 & 인증 기록")
    with f_col:
        mode_filter = st.selectbox(
            "기록 필터",
            options=["전체 보기", "자유 그리기", "통과", "실패"],
            label_visibility="collapsed",
            key="gallery_filter",
        )

    # 필터를 바꾸면 첫 페이지부터 다시 보여줌
    if st.session_state.get("gallery_filter_prev") != mode_filter:
        st.session_state["gallery_filter_prev"] = mode_filter
        st.session_state["gallery_page"] = 1

    # records = storage.list_records(limit=24)  # 기존: 최근 24개만 한 화면에 표시
    records = storage.list_records(limit=_GALLERY_FETCH_LIMIT)
    if mode_filter == "자유 그리기":
        records = [r for r in records if r.mode == "free"]
    elif mode_filter == "통과":
        records = [r for r in records if r.mode == "challenge" and r.challenge_passed is True]
    elif mode_filter == "실패":
        records = [r for r in records if r.mode == "challenge" and r.challenge_passed is False]

    if not records:
        st.info("아직 저장된 기록이 없습니다. 사진을 다운로드하거나 자유 그리기를 저장해 보세요!")
        return

    # cols = st.columns(4)
    # for idx, rec in enumerate(records):
    #     with cols[idx % 4]:
    #         _render_gallery_card(rec, storage)

    # 한 페이지에 8개씩(4열 x 2줄) 보여주는 페이지 나누기
    total_pages = max(1, -(-len(records) // _GALLERY_PAGE_SIZE))
    page = min(max(int(st.session_state.get("gallery_page", 1)), 1), total_pages)  # 삭제 등으로 줄어든 경우 보정
    st.session_state["gallery_page"] = page
    start = (page - 1) * _GALLERY_PAGE_SIZE
    page_records = records[start : start + _GALLERY_PAGE_SIZE]

    cols = st.columns(4)
    for idx, rec in enumerate(page_records):
        with cols[idx % 4]:
            _render_gallery_card(rec, storage)

    if total_pages > 1:
        prev_col, info_col, next_col = st.columns([1, 2, 1])
        with prev_col:
            if st.button("◀ 이전", key="gallery_prev", disabled=page <= 1, use_container_width=True):
                st.session_state["gallery_page"] = page - 1
                st.rerun()
        with info_col:
            st.markdown(
                f"<div style='text-align:center; padding-top:0.4rem;'>{page} / {total_pages} 페이지 "
                f"<span style='color:#888;'>(총 {len(records)}개)</span></div>",
                unsafe_allow_html=True,
            )
        with next_col:
            if st.button("다음 ▶", key="gallery_next", disabled=page >= total_pages, use_container_width=True):
                st.session_state["gallery_page"] = page + 1
                st.rerun()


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


# 대화 결과 태그에 쓰는 쉬운 표현
_FRIENDLY_ORIENTATION = {"landscape": "가로 사진", "portrait": "세로 사진", "squarish": "정사각 사진"}
_FRIENDLY_COLOR = {
    "black_and_white": "흑백",
    "black": "어두운 톤",
    "white": "밝은 톤",
    "yellow": "노란 톤",
    "orange": "따뜻한 톤",
    "red": "붉은 톤",
    "purple": "보라 톤",
    "magenta": "분홍 톤",
    "green": "초록 톤",
    "teal": "청록 톤",
    "blue": "파란 톤",
}


def _render_chat_curator_tab(
    filters: SidebarFilters,
    session: Any,
    storage: StorageRepository,
) -> None:
    """자연어 대화 + CLIP 유사도 재정렬 + 기존 MNIST 사람 확인 다운로드 모달 통합 탭."""
    st.markdown(
        render_brand_header_html("말로 설명하면 어울리는 사진을 찾아드려요"),
        unsafe_allow_html=True,
    )

    sample_prompts = (
        "비 오는 날 카페 창가에서 커피 마시는 따뜻한 느낌, 세로 사진",
        "미니멀한 화이트 톤 현대 건축물, 가로 배경화면",
        "어두운 서울 야경 네온사인 분위기",
        "햇살 드는 숲속 고양이 감성 사진",
    )

    if not st.session_state["chat_messages"]:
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
                    # 사용자에게는 쉬운 말로 '어떻게 찾았는지'만 보여줌
                    tags = []
                    if intent.orientation:
                        tags.append(_FRIENDLY_ORIENTATION.get(intent.orientation, intent.orientation))
                    if intent.color:
                        tags.append(_FRIENDLY_COLOR.get(intent.color, intent.color))
                    tags.append(f"찾은 단어: {intent.query}")
                    # 화면이 복잡해 보여서 일반 사용자에게는 표시하지 않음 (관리자 상세 정보는 아래에 그대로 유지)
                    # st.caption("이렇게 찾았어요 · " + " · ".join(tags))
                    # if not intent.used_llm:
                    #     st.caption("지금은 AI 대화 기능이 잠시 쉬고 있어서 핵심 단어로 찾았어요. 결과가 아쉬우면 다르게 표현해 보세요.")
                    if st.session_state.get("is_admin"):
                        # 관리자에게만 기술 정보(검색 방식 · 모델 · 실패 원인)를 표시
                        detail = f"[관리자] 검색 방식: {intent.query_source}"
                        if intent.llm_model:
                            detail += f" · 모델: {intent.llm_model}"
                        if intent.fallback_reason:
                            detail += f" · 원인: {intent.fallback_reason}"
                        st.caption(detail)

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
                                      <span class="pin-card-dim">어울림 {item.match_percent:.0f}%</span>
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
        with st.status("사진을 찾고 있어요...", expanded=True) as status:
            st.write("말씀하신 내용을 이해하고 있어요")
            intent = parse_chat_intent(
                history=history_for_llm,
                hf_token=CURATOR_SETTINGS.hf_token,
                model_id=CURATOR_SETTINGS.hf_chat_model,
                previous_intent=st.session_state["chat_last_intent"],
                translator=_translate_with_cached_model,
            )
            st.session_state["chat_last_intent"] = intent
            _chat_entry()["last_intent"] = intent  # 새로고침 후에도 대화 맥락 유지

            st.write("어울리는 사진을 모으고 있어요")
            candidates = search_clip_candidates(
                intent=intent,
                access_key=SETTINGS.unsplash.access_key,
                per_page=12,
            )

            st.write("그중에서 가장 잘 어울리는 사진을 고르고 있어요")
            # reranker = get_cached_clip_reranker()  # 기존: 로딩 문구가 박스 밖에 표시됨
            with st.spinner("사진 고르기 도우미를 준비하고 있어요 (처음 한 번만 조금 걸려요)..."):
                reranker = get_cached_clip_reranker()
            ranked = reranker.rerank(
                prompt=intent.clip_prompt,
                candidates=candidates,
                top_k=6,
            )
            status.update(label="이런 사진을 찾았어요", state="complete", expanded=False)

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
        return

    # st.tabs는 새로고침하면 항상 첫 탭으로 돌아가므로, 선택한 화면을 URL(?tab=)에 기록하는 탭 바 사용
    pages: dict[str, str] = {"chat": "AI 대화로 찾기", "explore": "사진 둘러보기"}
    if filters.admin_mode:
        pages["admin"] = "관리자 · 손글씨 실험실 & 저장소"
    current = _qp_get("tab", "chat")
    if current not in pages:
        current = "chat"
    selected_label = st.segmented_control(
        "화면 선택",
        options=list(pages.values()),
        default=pages[current],
        label_visibility="collapsed",
        key=f"nav_tab_{'admin' if filters.admin_mode else 'user'}",
    )
    # 이미 선택된 탭을 다시 눌러 선택이 풀린 경우에는 보던 화면을 그대로 유지
    if selected_label:
        current = next(k for k, v in pages.items() if v == selected_label)
    _qp_set("tab", current if current != "chat" else None)

    # 선택한 화면만 그려서 다른 탭의 사진 API 호출도 줄임
    if current == "explore":
        _render_explore_tab(filters, session, storage)
    elif current == "admin":
        _render_lab_and_gallery_tab(filters, session, storage)
    else:
        _render_chat_curator_tab(filters, session, storage)

if __name__ == "__main__":
    main()
