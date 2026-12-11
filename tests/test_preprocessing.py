"""MNIST 캔버스 전처리 파이프라인 단위 테스트"""

from __future__ import annotations

import numpy as np
import pytest

from mnist_app.config import MNIST_MEAN, MNIST_STD
from mnist_app.preprocessing import encode_png_bytes, preprocess_canvas_image


def test_empty_canvas_returns_empty_flag() -> None:
    blank = np.zeros((280, 280, 4), dtype=np.uint8)
    result = preprocess_canvas_image(blank, normalization="zero_one")
    # 빈 상태 플래그, ONNX 입력 규격,미리보기 크기를 확인
    assert result.is_empty is True
    assert result.model_input.shape == (1, 1, 28, 28)
    assert result.model_input.dtype == np.float32
    assert np.all(result.model_input == 0.0)
    assert result.display_image.shape == (28, 28)
    
def test_non_empty_canvas_zero_one_normalization() -> None:
    # 좌상단에 밝은 획을 배치 -> 전경 숫자 입력 구성
    canvas = np.zeros((280, 280, 4), dtype=np.uint8)
    canvas[20:140, 30:55, :3] = 255
    canvas[20:140, 30:55, 3] = 255
    result = preprocess_canvas_image(canvas, normalization="zero_one")
    # 비어 있지 않고 모델 입력 크기 및 [0, 1] 값 범위 만족하는지 확인
    assert result.is_empty is False
    assert result.model_input.shape == (1, 1, 28, 28)
    assert result.model_input.dtype == np.float32
    assert float(result.model_input.min()) >= 0.0
    assert float(result.model_input.max()) <= 1.0
    # 결과 이미지의 밝기 무게중심이 중앙 근처로 이동했는지 계산
    ys, xs = np.indices((28, 28))
    mass = float(result.display_image.sum())
    cx = float((xs * result.display_image).sum() / mass)
    cy = float((ys * result.display_image).sum() / mass)
    assert 10.0 <= cx <= 17.0
    assert 10.0 <= cy <= 17.0
    
def test_mnist_standard_normalization_range() -> None:
    # 흰 숫자 획을 가진 입력을 MNIST 평균·표준편차 방식 처리
    canvas = np.zeros((280, 280, 4), dtype=np.uint8)
    canvas[80:200, 100:180, :3] = 255
    canvas[80:200, 100:180, 3] = 255
    result = preprocess_canvas_image(canvas, normalization="mnist_standard")
    # 검은 배경은 표준화된 배경값과 일치하고 흰 획은 더 큰 값인지 확인
    expected_bg = (0.0 - MNIST_MEAN) / MNIST_STD
    assert np.isclose(float(result.model_input.min()), expected_bg, atol=1e-4)
    assert float(result.model_input.max()) > 2.0


def test_invalid_image_shape_raises() -> None:
    # 지원하지 않는 1차원 입력 배열을 전달 -> 오류 처리 확인
    with pytest.raises(ValueError, match="지원하지 않는 이미지 형태"):
        preprocess_canvas_image(np.zeros((10,), dtype=np.uint8))


def test_encode_png_bytes_produces_valid_png_signature() -> None:
    # 간단한 흑백 이미지를 만들고 PNG 바이트로 인코딩
    img = np.zeros((28, 28), dtype=np.uint8)
    img[10:18, 10:18] = 255
    raw = encode_png_bytes(img)
    # PNG 규격의 파일 시그니처가 출력 맨 앞에 있는지 확인
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")