"""목표 숫자 챌린지 생성,사람 확인 판정 로직의 단위 테스트"""
from __future__ import annotations

# 고정 난수 생성 및 예외 검증에 필요한 테스트 도구를 가져옵니다.
import random

import pytest

from mnist_app.challenge import evaluate_challenge, generate_target_digit
from mnist_app.schemas import PredictionResult

def _make_prediction(digit:int, confidence:float) ->PredictionResult:
    """지정숫자에신뢰도배정, 나머지 확률은 0"""
    probs = [0.0] * 10
    probs[digit] = confidence
    return PredictionResult(
        predicted_digit=digit,
        confidence=confidence,
        probabilities=tuple(probs),
        latency_ms=0.5,
        model_key="test",
        model_name="Test Model",
    )
    
def test_generate_target_digit_excludes_previous_digit() -> None:
    """반복 실행 결과가 재현 목적 -> 시드 고정 난수 생성기"""
    rng = random.Random(42)
    for excluded in range(10):
        generated = generate_target_digit(exclude=excluded,rng=rng)
        assert 0 <= generated <= 9
        assert generated !=excluded
        
def test_evaluate_challenge_passes_when_digit_and_threshold_match() -> None:
    # 목표 숫자 일치,기준보다 높은 신뢰도의 예측 준비
    pred = _make_prediction(digit=7, confidence=0.85)
    # 입력한 목표,임계값-> 통과 판정 실행
    ev = evaluate_challenge(target_digit=7, prediction=pred, threshold=0.70)
    # 성공 여부와 결과에 포함된 숫자를 확인
    assert ev.passed is True
    assert ev.target_digit == 7
    assert ev.predicted_digit == 7

def test_evaluate_challenge_fails_when_confidence_below_threshold() -> None:
    # 숫자는 일치하지만 신뢰도만 기준보다 낮은 예측 만듦
    pred = _make_prediction(digit=7, confidence=0.69)
    ev = evaluate_challenge(target_digit=7, prediction=pred, threshold=0.70)
    # 인증이 실패 -> 안내 문구가 신뢰도 사유를 설명하는지 검증
    assert ev.passed is False
    assert "신뢰도" in ev.reason


def test_evaluate_challenge_fails_when_digit_mismatch() -> None:
    # 신뢰도는 충분하지만 숫자가 목표와 다른 예측을 준비
    pred = _make_prediction(digit=1, confidence=0.95)
    ev = evaluate_challenge(target_digit=7, prediction=pred, threshold=0.70)
    # 숫자 불일치 -> 실패하고 관련 메시지가 생성되는지 확인
    assert ev.passed is False
    assert "일치하지 않습니다" in ev.reason


def test_evaluate_challenge_rejects_invalid_arguments() -> None:
    # 검증 경로 실행에 사용할 유효한 예측 객체를 준비
    pred = _make_prediction(digit=5, confidence=0.9)
    # 허용 숫자 범위를 벗어난 목표는 ValueError!
    with pytest.raises(ValueError, match="target_digit"):
        evaluate_challenge(target_digit=10, prediction=pred)
    # 0인 임계값도 허용 확률 구간 밖이므로 ValueError!
    with pytest.raises(ValueError, match="threshold"):
        evaluate_challenge(target_digit=5, prediction=pred, threshold=0.0)