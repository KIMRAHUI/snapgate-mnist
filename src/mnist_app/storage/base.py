"""그림 기록을 저장하는 저장소 계약을 Protocol로 정의합니다."""
from __future__ import annotations

# 구현체의 구조를 정적 검사하는 Protocol 타입입니다.
from typing import Protocol

from mnist_app.schemas import (
    AppMode,
    ChallengeEvaluation,
    GalleryRecord,
    PredictionResult,
)


class StorageRepository(Protocol):
    """그린 숫자와 예측 메타데이터를 저장하는 저장소 계약입니다."""
    # 현재 저장 백엔드의 사용자 표시 이름을 제공합니다.
    @property
    def backend_name(self) -> str: ...

    # 이미지와 예측/챌린지 데이터를 저장하고 생성된 기록을 반환합니다.
    def save(
        self,
        image_bytes: bytes,
        prediction: PredictionResult,
        mode: AppMode = "free",
        evaluation: ChallengeEvaluation | None = None,
    ) -> GalleryRecord: ...

    # 최근 저장 기록을 지정한 개수만큼 조회합니다.
    def list_records(self, limit: int = 30) -> list[GalleryRecord]: ...

    # 지정한 식별자의 저장 기록과 관련 이미지를 삭제합니다.
    def delete(self, record_id: str) -> None: ...
