"""Unsplash x Pinterest 미니멀 스타일 및 다운로드 사람 확인 모달 HTML/CSS."""

from __future__ import annotations

CUSTOM_CSS = """
<style>
/* 전체 여백 및 깔끔한 미니멀 톤 (상단 탭 잘림 방지) */
.block-container {
    padding-top: 3.4rem !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.4rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    color: #64748b !important;
}

/* Unsplash 스타일 미니멀 상단 브랜드 바 */
.brand-bar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.brand-title {
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #111827;
    margin: 0;
}
.brand-tagline {
    font-size: 0.9rem;
    color: #6b7280;
    margin: 0;
}

/* 핀터레스트형 사진 카드 하단 메타 */
.pin-card-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 6px;
    margin-bottom: 8px;
    font-size: 0.8rem;
    color: #4b5563;
}
.pin-card-meta a {
    color: #111827;
    text-decoration: none;
    font-weight: 600;
}
.pin-card-meta a:hover {
    text-decoration: underline;
}
.pin-card-dim {
    font-size: 0.73rem;
    color: #9ca3af;
}

/* 모달 내부 사람 확인 안내 박스 */
.modal-captcha-box {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 14px 18px;
    background: #f9fafb;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 14px;
}
.modal-captcha-verified {
    border: 2px solid #16a34a;
    border-radius: 14px;
    padding: 14px 18px;
    background: #f0fdf4;
    margin-bottom: 14px;
}
.captcha-digit-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 68px;
    height: 68px;
    border-radius: 12px;
    border: 2px dashed #374151;
    background: repeating-linear-gradient(
        -45deg,
        #ffffff,
        #ffffff 6px,
        #f3f4f6 6px,
        #f3f4f6 12px
    );
    font-family: "Georgia", serif;
    font-size: 2.3rem;
    font-weight: 800;
    color: #111827;
    user-select: none;
    flex-shrink: 0;
}
/* 사이드바 하단 숨김 관리자 트리거 버튼 (겉으로는 빈 여백처럼 보임) */
.st-key-admin_secret_tap button,
.st-key-admin_secret_tap button:hover,
.st-key-admin_secret_tap button:focus,
.st-key-admin_secret_tap button:active {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: transparent !important;
    outline: none !important;
    cursor: default !important;
    min-height: 2.2rem !important;
}
</style>
"""


def render_brand_header_html(active_filter_text: str) -> str:
    """Unsplash 스타일 미니멀 상단 헤더."""
    return f"""
    <div class="brand-bar">
      <p class="brand-title">SnapGate</p>
      <p class="brand-tagline">무료 고화질 사진 라이브러리 · {active_filter_text}</p>
    </div>
    """


def render_modal_captcha_html(
    target_digit: int,
    ai_preview_b64: str | None = None,
) -> str:
    """다운로드 모달 상단 카드: 목표 숫자 안내 + 오른쪽에 AI가 보는 화면(28x28) 표시."""
    if ai_preview_b64:
        right_box = (
            f'<div style="text-align:center; flex-shrink:0;">'
            f'<img src="data:image/png;base64,{ai_preview_b64}" '
            f'style="width:72px; height:72px; border-radius:10px; border:1px solid #d1d5db; '
            f'image-rendering:pixelated; display:block;" />'
            f'<div style="font-size:0.68rem; color:#6b7280; margin-top:4px;">AI가 보는 화면</div>'
            f"</div>"
        )
    else:
        right_box = (
            '<div style="text-align:center; flex-shrink:0;">'
            '<div style="width:72px; height:72px; border-radius:10px; border:1px dashed #cbd5e1; '
            'background:#ffffff; display:flex; align-items:center; justify-content:center; '
            'font-size:0.72rem; color:#94a3b8;">대기 중</div>'
            '<div style="font-size:0.68rem; color:#6b7280; margin-top:4px;">AI가 보는 화면</div>'
            "</div>"
        )

    return f"""
    <div class="modal-captcha-box">
      <div>
        <div style="font-size:0.75rem; font-weight:700; color:#6b7280; margin-bottom:4px;">
          사람 확인 · 자동 다운로드 방지
        </div>
        <div style="font-size:1.12rem; font-weight:800; color:#111827; line-height:1.4;">
          로봇이 아닌지 확인해 주세요 — 숫자 <span style="font-size:1.35rem;">{target_digit}</span>을(를) 그려주세요
        </div>
      </div>
      {right_box}
    </div>
    """


def render_modal_verified_html(
    target_digit: int,
    confidence: float,
) -> str:
    """다운로드 모달 안에서 인증 통과 시 표시되는 초록색 배너."""
    return f"""
    <div class="modal-captcha-verified">
      <div style="font-size:0.76rem; font-weight:700; color:#15803d;">사람으로 확인되었습니다</div>
      <div style="font-size:1.05rem; font-weight:700; color:#14532d; margin-top:2px;">
        숫자 '{target_digit}' 인증 통과! (AI 확신도 {confidence:.1%})
      </div>
      <div style="font-size:0.84rem; color:#166534; margin-top:4px;">
        아래 버튼을 눌러 고화질 원본 사진을 바로 저장하세요.
      </div>
    </div>
    """
