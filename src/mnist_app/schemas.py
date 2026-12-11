"""추론 결과와 결과 정보를 전달하는 데이터형식 정의"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np

AppMode = Literal["free","challenge"]

@dataclass(frozen=True)
class PreprocessedImage:
    """캔버스원본 추론용 텐서,미리보기 이미지로 전처리한 결과"""
    model_input: np.ndarray # shape (1, 1, 28, 28), dtype float32
    display_image: np.ndarray # shape (28, 28), dtype uint8 (0..255)
    is_empty: bool

@dataclass(frozen=True)
class PredictionResult:
    """단일 MNIST ONNX 추론의 구조화된 예측 결과"""
    predicted_digit: int
    confidence: float
    probabilities: tuple[float, ...] # length 10, digits 0..9
    latency_ms: float
    model_key: str
    model_name: str
@dataclass(frozen=True)
class ChallengeEvaluation:
    """그린 숫자가 목표 CAPTCHA 숫자와 일치,신뢰도 기준 만족여부 나타냄"""
    target_digit: int
    predicted_digit: int
    confidence: float
    threshold: float
    passed: bool
    reason: str
@dataclass(frozen=True)
class GalleryRecord:
    """이미지 저장소 갤러리에 표시되는 저장 기록"""
    record_id: str
    created_at: str
    mode: AppMode
    model_key: str
    model_name: str
    predicted_digit: int
    confidence: float
    image_bytes: bytes | None = None
    image_url: str | None = None
    target_digit: int | None = None
    challenge_passed: bool | None = None   