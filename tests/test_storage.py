"""로컬 저장소와 저장소 팩토리 폴백 동작의 단위 테스트"""
from __future__ import annotations

from pathlib import Path

from mnist_app.challenge import evaluate_challenge
from mnist_app.config import (
    AppPaths,
    AppSettings,
    CanvasConfig,
    ChallengeConfig,
    SupabaseConfig,
)
from mnist_app.schemas import PredictionResult
from mnist_app.storage import LocalStorageRepository, create_storage_repository


def _sample_prediction(digit: int = 4, confidence: float = 0.92) -> PredictionResult:
    # 선택된 숫자 -> 지정 신뢰도줌! 나머지 확률 균등 배분
    probs = tuple(confidence if i == digit else (1.0 - confidence) / 9 for i in range(10))
    # 저장 테스트에 사용할 추론 결과 객체를 구성합니다.
    return PredictionResult(
        predicted_digit=digit,
        confidence=confidence,
        probabilities=probs,
        latency_ms=0.12,
        model_key="mission16_int8",
        model_name="Mission 16 INT8",
    )


def test_local_storage_save_list_and_delete(tmp_path: Path) -> None:
    # 테스트 격리용 폴더와 기록 저장소, 샘플 이미지·예측을 준비
    repo = LocalStorageRepository(tmp_path)
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
    pred = _sample_prediction(digit=7, confidence=0.94)
    # 성공하는 챌린지 판정 결과를 저장 데이터에 포함
    ev = evaluate_challenge(target_digit=7, prediction=pred, threshold=0.70)
    # 이미지와 예측 정보 챌린지 기록 저장
    saved = repo.save(
        image_bytes=png_bytes,
        prediction=pred,
        mode="challenge",
        evaluation=ev,
    )
    # 저장 직후 목록을 읽음 -> 레코드, 라벨, 인증 결과,이미지 바이트 검증
    records = repo.list_records()
    assert len(records) == 1
    assert records[0].record_id == saved.record_id
    assert records[0].predicted_digit == 7
    assert records[0].target_digit == 7
    assert records[0].challenge_passed is True
    assert records[0].image_bytes == png_bytes
    # 저장 기록을 삭제한 후 목록이 비었는지 확인합니다.
    repo.delete(saved.record_id)
    assert repo.list_records() == []


def test_factory_falls_back_to_local_when_supabase_unconfigured(tmp_path: Path) -> None:
    # Supabase 키가 없고 자동 백엔드를 선택한 설정을 구성합니다.
    settings = AppSettings(
        paths=AppPaths(gallery_dir=tmp_path),
        canvas=CanvasConfig(),
        challenge=ChallengeConfig(),
        storage_backend="auto",
        supabase=SupabaseConfig(url="", key=""),
        log_level="INFO",
    )
    # 팩토리 결과가 로컬 파일 저장소 구현체인지 확인합니다.
    repo = create_storage_repository(settings)
    assert isinstance(repo, LocalStorageRepository)
    assert repo.backend_name == "Local Filesystem"