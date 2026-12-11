"""ONNX Runtime 추론, 소프트맥스 확률 계산 """

from __future__ import annotations
#추론시간측정, 외부세션객체타입정의
import time
from typing import Protocol
#배열변환,확률계산,ONNX모델사양,결과타입
import numpy as np
from mnist_app.config import ModelSpec
from mnist_app.schemas import PredictionResult


class _SessionInput(Protocol):
    name: str #ONNX세션 입력, 출력 노드에서 사용하는 이름속성
    
class InferenceSessionLike(Protocol):
    """onnxruntime.InferenceSession,테스트 대역이 만족하는 최소 프로토콜"""
    #입출력 노드목록 조회 : 세션 인터페이스
    def get_inputs(self) -> list[_SessionInput]: ... # 필요한 인터페이스 선언->메서드 구현 생략
    def get_outputs(self) -> list[_SessionInput]: ...
    
    #입력텐서 모델에전달, 결과배열목록 반환 : 인터페이스
    def run(
        self,output_name: list[str] | None,
        input_feed: dict[str,np.ndarray]
    )-> list[np.ndarray]: ...
    

def softmax(logits:np.ndarray) -> np.ndarray:
    """한개의 로짓 벡터 -> softmax확률로 변환"""
    #입력을 1차원 float64배열로 정규화
    arr = np.array(logits,dtype=np.float64).reshape(-1)
    #클래스 점수가 비어있으면 확률 계산 중단
    if arr.size == 0:
         raise ValueError("빈 배열의 소프트맥스는 계산할 수 없습니다.")
    # 최대 점수를 빼 지수 계산 중 오버플로를 방지
    shifted = arr - np.max(arr)
    # 이동된 점수의 지수값으로 각 클래스의 비정규화 확률 계산
    exps = np.exp(shifted)
    # 지수값의 합이 1이 되도록 정규화
    probs: np.ndarray = (exps / np.sum(exps)).astype(np.float64)
    # 클래스별 확률 배열을 반환
    return probs
    
def predict_digit(
    session: InferenceSessionLike,
    model_input: np.ndarray,
    spec: ModelSpec,
) -> PredictionResult:
    """MNIST ONNX 추론 실행,예측 확률과 처리 시간 반환"""
    #모델에 넣을 텐서 MNIST ONNX 입력규격 인지 확인
    if model_input.shape != (1, 1, 28, 28):
        raise ValueError(f"모델 입력 형태는 (1, 1, 28, 28)이어야 합니다. 현재 형태: {model_input.shape}")
    #ONNX 세션에서 1번재 입력,출력노드 이름가져오기
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    #모델실행시작시간
    start = time.perf_counter()
    outputs = session.run([output_name], {input_name: model_input.astype(np.float32)})
    #추론소요시간 : 밀리초단위
    latency_ms = (time.perf_counter() - start) * 1_000.0
    #모델 1차원 로짓 배열로 변환
    logits = np.asarray(outputs[0]).reshape(-1)
    # 숫자 클래스 10개에 해당하는 점수가 반환됐는지 검사
    if logits.size != 10:
        raise ValueError(f"Expected 10 class logits, got {logits.size}")
    #로짓을 각 숫자 클래스의 확률로 변환
    probs = softmax(logits)
    #확률 제일 높은 숫자 예측값으로 선택
    predicted_digit = int(np.argmax(probs))
    #선택된 숫자의 확률을 신뢰도로 기록
    confidence = float(probs[predicted_digit])
    #예측,확률분포,지연시간,모델 메타데이터 묶어서 반환
    return PredictionResult(
        predicted_digit=predicted_digit,
        confidence=confidence,
        probabilities=tuple(float(p) for p in probs),
        latency_ms=latency_ms,
        model_key=spec.key,
        model_name=spec.display_name,
    )
