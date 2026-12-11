"""소프트맥스와 ONNX 추론 래퍼의 단위 테스트"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from mnist_app.config import ModelSpec
from mnist_app.inference import predict_digit, softmax

@dataclass
class _FakeNode:
    # ONNX 노드가 제공하는 이름 필드
    name: str


class _FakeSession:
    # 주어진 로짓을 응답하는 추론 세션 대역
    def __init__(self, logits: np.ndarray) -> None:
        self._logits = logits

    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode(name="input")]

    def get_outputs(self) -> list[_FakeNode]:
        return [_FakeNode(name="output")]

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        # 기대한 입력 이름으로 텐서가 전달 확인 -> 가짜 로짓을 돌려줌
        assert "input" in input_feed
        return [self._logits]
    
def _dummy_spec() -> ModelSpec:
    # 네트워크나 파일 접근 없이 추론 결과에 쓸 모델 사양을 만듦
    return ModelSpec(
        key="test_model",
        display_name="Test Model",
        filename="test.onnx",
        local_dir=Path("."),
        normalization="zero_one",
        description="test",
    )
    
def test_softmax_sums_to_one_and_is_numerically_stable() -> None:
    # 큰 로짓도 안정적으로 정규화되는지 소프트맥스 함수를 실행
    probs = softmax(np.array([1000.0, 1001.0, 999.0]))
    # 확률 합이 1이고 가장 큰 점수가 최대 확률 확인
    assert np.isclose(probs.sum(), 1.0)
    assert int(np.argmax(probs)) == 1


def test_predict_digit_returns_expected_digit_and_probabilities() -> None:
    # 숫자 3 점수가 가장 높은 모의 모델 로짓 준비
    logits = np.array([[0.1, 0.2, 0.0, 5.5, 0.0, -1.0, 0.0, 0.3, 0.0, 0.0]], dtype=np.float32)
    session = _FakeSession(logits)
    # MNIST 모델 입력 모양의 영 텐서로 추론을 호출
    tensor = np.zeros((1, 1, 28, 28), dtype=np.float32)
    result = predict_digit(session, tensor, _dummy_spec())
    # 선택된 숫자와 확률 배열, 신뢰도 및 추론 시간의 유효성 확인
    assert result.predicted_digit == 3
    assert len(result.probabilities) == 10
    assert np.isclose(sum(result.probabilities), 1.0)
    assert result.confidence > 0.95
    assert result.latency_ms >= 0.0


def test_predict_digit_rejects_wrong_input_shape() -> None:
    # 잘못된 모양의 입력->추론 검증 오류 유도
    session = _FakeSession(np.zeros((1, 10), dtype=np.float32))
    # 28×28 단일 배열은 ONNX 배치/채널 차원이 없어 거부되어야함!
    with pytest.raises(ValueError, match="모델 입력 형태"):
        predict_digit(session, np.zeros((28, 28), dtype=np.float32), _dummy_spec())
    
    