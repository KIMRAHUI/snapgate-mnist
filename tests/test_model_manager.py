"""ONNX 모델 캐시와 Mission 16 INT8 모델 로딩의 단위 테스트"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mnist_app import model_manager
from mnist_app.config import MODEL_REGISTRY, ModelSpec
from mnist_app.inference import predict_digit
from mnist_app.model_manager import ensure_model_file, load_onnx_session

def test_ensure_model_file_reuses_existing_cached_file(tmp_path: Path) -> None:
    # 최소 유효 크기를 넘는 임시 ONNX 파일로 캐시 적중 상황 만듦
    cached_file = tmp_path / "cached.onnx"
    cached_file.write_bytes(b"0" * 2_048)
    spec = ModelSpec(
        key="cached_test",
        display_name="Cached Test",
        filename="cached.onnx",
        local_dir=tmp_path,
        normalization="zero_one",
        description="test",
        download_url="https://example.invalid/should-not-be-called.onnx",
    )
    # 캐시 파일이 그대로 선택되어 다운로드를 건너뛰는지 확인
    resolved = ensure_model_file(spec)
    assert resolved == cached_file


def test_missing_local_custom_model_raises_file_not_found(tmp_path: Path) -> None:
    # 다운로드 주소가 없는 커스텀 모델 사양을 구성
    spec = ModelSpec(
        key="missing_custom",
        display_name="Missing Custom",
        filename="does_not_exist.onnx",
        local_dir=tmp_path,
        normalization="mnist_standard",
        description="test",
        download_url=None,
    )
    # 로컬 파일이 없으면 명확한 파일 누락 예외가 발생
    with pytest.raises(FileNotFoundError):
        ensure_model_file(spec)


@pytest.mark.parametrize(
    ("available_providers", "expected_providers"),
    [
        (
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ),
        (["CPUExecutionProvider"], ["CPUExecutionProvider"]),
    ],
)
def test_load_onnx_session_prefers_cuda_when_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available_providers: list[str],
    expected_providers: list[str],
) -> None:
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"m" * 2_048)
    spec = ModelSpec(
        key="provider_test",
        display_name="Provider Test",
        filename="model.onnx",
        local_dir=tmp_path,
        normalization="zero_one",
        description="test",
        download_url=None,
    )
    captured: dict[str, list[str]] = {}

    class FakeSession:
        def get_providers(self) -> list[str]:
            return expected_providers

    def create_session(model_bytes: bytes, providers: list[str]) -> FakeSession:
        assert model_bytes == b"m" * 2_048
        captured["providers"] = providers
        return FakeSession()

    monkeypatch.setattr(model_manager.ort, "get_available_providers", lambda: available_providers)
    monkeypatch.setattr(model_manager.ort, "preload_dlls", lambda: None)
    monkeypatch.setattr(model_manager.ort, "InferenceSession", create_session)

    load_onnx_session(spec)

    assert captured["providers"] == expected_providers


def test_mission16_int8_model_loads_and_infers() -> None:
    # 설정 레지스트리에서 배포된 Mission 16 모델 사양 조회
    spec = MODEL_REGISTRY["mission16_int8"]
    # 모델 바이너리가 없는 환경에서는 이 통합 검사를 건너뜀
    if not spec.file_path.exists():
        pytest.skip("Mission 16 INT8 model file is not present.")
    # 실제 ONNX Runtime 세션을 열고 28×28 입력으로 추론
    session = load_onnx_session(spec)
    dummy = np.zeros((1, 1, 28, 28), dtype=np.float32)
    result = predict_digit(session, dummy, spec)
    # 예측 클래스가 유효하고 확률 분포 합이 1인지 확인
    assert 0 <= result.predicted_digit <= 9
    assert len(result.probabilities) == 10
    assert np.isclose(sum(result.probabilities), 1.0)
