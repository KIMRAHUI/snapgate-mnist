"""Supabase Storage와 PostgreSQL로 저장소 계약을 구현합니다."""
from __future__ import annotations

# 오류 기록, UUID 생성, UTC 시각과 Supabase 설정을 위한 의존성을 가져옵니다.
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from mnist_app.config import SupabaseConfig
from mnist_app.schemas import (
    AppMode,
    ChallengeEvaluation,
    GalleryRecord,
    PredictionResult,
)

# Supabase Storage 정리 실패를 남길 모듈 로거입니다.
logger = logging.getLogger(__name__)


class SupabaseStorageRepository:
    """Supabase Storage와 PostgreSQL 테이블로 PNG 이미지와 예측 기록을 저장합니다."""

    def __init__(self, config: SupabaseConfig, client: Any | None = None) -> None:
        # 테스트용 클라이언트가 없고 설정값도 없으면 초기화를 거부합니다.
        if not config.is_configured and client is None:
            raise ValueError(
                "Supabase URL and KEY must be configured to use SupabaseStorageRepository."
            )
        # 이후 작업에서 사용할 Supabase 설정을 저장합니다.
        self._config = config
        # 외부에서 주입한 테스트 클라이언트가 있으면 그대로 사용합니다.
        if client is not None:
            self._client = client
        else:
            # 실제 실행에서는 설정된 URL, 키, 전용 스키마 옵션으로 Supabase 클라이언트를 생성합니다.
            from supabase import ClientOptions, create_client

            self._client = create_client(
                config.url,
                config.key,
                options=ClientOptions(schema=config.schema),
            )

    @property
    def backend_name(self) -> str:
        # 연결된 버킷 이름을 포함해 저장소 종류를 표시합니다.
        return f"Supabase ({self._config.bucket})"

    def save(
        self,
        image_bytes: bytes,
        prediction: PredictionResult,
        mode: AppMode = "free",
        evaluation: ChallengeEvaluation | None = None,
    ) -> GalleryRecord:
        # 저장 레코드 키, 생성 시각, Storage 내 객체 경로를 정합니다.
        record_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(UTC).isoformat()
        object_path = f"drawings/{record_id}.png"
        # 설정된 버킷을 선택해 PNG 이미지를 업로드합니다.
        bucket = self._client.storage.from_(self._config.bucket)
        bucket.upload(
            path=object_path,
            file=image_bytes,
            file_options={"content-type": "image/png", "upsert": "true"},
        )
        # 갤러리 화면에 사용할 공개 이미지 주소를 가져옵니다.
        image_url = str(bucket.get_public_url(object_path))
        # 데이터베이스 테이블에 넣을 예측 및 선택적 챌린지 메타데이터를 구성합니다.
        row: dict[str, Any] = {
            "record_id": record_id,
            "created_at": created_at,
            "mode": mode,
            "model_key": prediction.model_key,
            "model_name": prediction.model_name,
            "predicted_digit": prediction.predicted_digit,
            "confidence": round(prediction.confidence, 6),
            "image_path": object_path,
            "image_url": image_url,
            "target_digit": evaluation.target_digit if evaluation else None,
            "challenge_passed": evaluation.passed if evaluation else None,
        }
        # 메타데이터 행을 설정된 Supabase 테이블에 삽입합니다.
        self._client.table(self._config.table).insert(row).execute()
        # 호출자에게 방금 저장한 도메인 레코드를 반환합니다.
        return GalleryRecord(
            record_id=record_id,
            created_at=created_at,
            mode=mode,
            model_key=prediction.model_key,
            model_name=prediction.model_name,
            predicted_digit=prediction.predicted_digit,
            confidence=prediction.confidence,
            image_bytes=image_bytes,
            image_url=image_url,
            target_digit=row["target_digit"],
            challenge_passed=row["challenge_passed"],
        )

    def list_records(self, limit: int = 30) -> list[GalleryRecord]:
        # 최신 생성 순으로 요청 개수만큼 Supabase 행을 조회합니다.
        response = (
            self._client.table(self._config.table)
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        # 응답 데이터가 비어 있으면 빈 행 목록으로 처리합니다.
        rows = response.data or []
        # 데이터베이스 행을 앱에서 쓰는 갤러리 객체로 변환합니다.
        return [
            GalleryRecord(
                record_id=str(row["record_id"]),
                created_at=str(row["created_at"]),
                mode=row.get("mode", "free"),
                model_key=str(row.get("model_key", "")),
                model_name=str(row.get("model_name", "Unknown")),
                predicted_digit=int(row["predicted_digit"]),
                confidence=float(row["confidence"]),
                image_url=row.get("image_url"),
                target_digit=row.get("target_digit"),
                challenge_passed=row.get("challenge_passed"),
            )
            for row in rows
        ]

    def delete(self, record_id: str) -> None:
        # 데이터베이스에서 대상 기록을 먼저 삭제합니다.
        self._client.table(self._config.table).delete().eq("record_id", record_id).execute()
        # 관련 Storage 객체도 삭제하고, 이 정리 실패는 로그로 남깁니다.
        try:
            self._client.storage.from_(self._config.bucket).remove([f"drawings/{record_id}.png"])
        except Exception as exc:
            logger.warning("Failed to remove object %s from Supabase storage: %s", record_id, exc)
