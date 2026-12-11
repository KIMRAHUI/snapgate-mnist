"""사람 확인을 위한 목표 숫자 생성과 챌린지 판정 로직 제공"""
from __future__ import annotations
import random

# 챌린지 판정 결과과,모델 예측 결과
from mnist_app.schemas import ChallengeEvaluation, PredictionResult

def generate_target_digit(
    exclude: int | None = None,
    rng : random.Random | None = None,
) -> int:
    """0 ~ 9 사이 숫자 무작위로 선택, 즉시 반복하는것 피함!"""
    generator = rng or random
    #직전 숫자 제외, 연속무넺에서 같은 숫자 반복되지 않게
    candidates = [d for d in range(10) if d != exclude]
    #후보 중 하나 골라서 정수로 반환
    return int(generator.choice(candidates))

def evaluate_challenge(
    target_digit: int,
    prediction: PredictionResult,
    threshold: float = 0.70,
)-> ChallengeEvaluation:
    """예측 숫자가 목표와일치, 신뢰도가 기준이상인지 검증"""
    #도메인 범위
    if not 0 <= target_digit <=9:
        raise ValueError(f"목표 숫자(target_digit)는 0부터 9 사이여야 합니다. 입력값: {target_digit}")
    #신뢰도 기준
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"임계값(threshold)은 0보다 크고 1 이하여야 합니다. 입력값: {threshold}")
    #예측 숫자와 목표숫자 같은지
    digit_matched = prediction.predicted_digit == target_digit
    #예측 신뢰도가 기준 만족하는지
    confident_enough = prediction.confidence >= threshold
    #두 조건이 모두 참일때 통과
    passed = digit_matched and confident_enough
    
    if passed:
        reason = (
            f"사람으로 확인되었습니다! 목표 숫자 '{target_digit}'을(를) "
            f"{prediction.confidence:.1%} 신뢰도로 인식했습니다."
        )
    elif not digit_matched:
        reason = (
            f"숫자가 일치하지 않습니다. 목표는 '{target_digit}'이지만 "
            f"모델이 '{prediction.predicted_digit}' ({prediction.confidence:.1%})로 인식했습니다."
        )
    else:
        reason = (
            f"숫자 '{target_digit}'로 인식했으나 신뢰도({prediction.confidence:.1%})가 "
            f"인증 기준({threshold:.0%})보다 낮습니다. 조금 더 또렷하게 다시 그려주세요."
        )
    # 평가 결과와 사용자 메시지 -> 하나의 객체로 반환
    return ChallengeEvaluation(
        target_digit=target_digit,
        predicted_digit=prediction.predicted_digit,
        confidence=prediction.confidence,
        threshold=threshold,
        passed=passed,
        reason=reason,
    )
