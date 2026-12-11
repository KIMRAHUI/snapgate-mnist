"""로컬 파일시스템과 JSON 메타데이터로 저장소 계약을 구현합니다."""
from __future__ import annotations

# JSON 직렬화, 로그, 고유 식별자와 UTC 시각 생성을 위한 모듈입니다.
import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# 저장소 데이터 클래스와 인터페이스에서 사용하는 타입을 가져옵니다.
from mnist_app.schemas import (
    AppMode,
    ChallengeEvaluation,
    GalleryRecord,
    PredictionResult,
)

# 로컬 메타데이터 접근 오류를 기록할 로거입니다.
logger = logging.getLogger(__name__)


class LocalStorageRepository:
    """로컬 파일시스템과 JSON 메타데이터로 PNG 이미지와 예측 기록을 저장합니다."""

    def __init__(self, base_dir: Path) -> None:
        # 갤러리 기본 경로, 이미지 하위 폴더와 JSON 파일 경로를 보관합니다.
        self._base_dir = base_dir
        self._images_dir = base_dir / "images"
        self._metadata_path = base_dir / "records.json"
        # 저장 대상 디렉터리를 만들고 메타데이터 파일이 없으면 빈 목록으로 초기화합니다.
        self._images_dir.mkdir(parents=True, exist_ok=True)
        if not self._metadata_path.exists():
            self._metadata_path.write_text("[]", encoding="utf-8")

    @property
    def backend_name(self) -> str:
        # UI에서 표시할 로컬 저장소 이름을 반환합니다.
        return "Local Filesystem"

    def _read_raw_records(self) -> list[dict[str, Any]]:
        # JSON 파일을 읽어 목록 형태의 원시 레코드만 반환합니다.
        try:
            data = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError) as exc:
            # 잘못된 JSON이나 파일 I/O 오류를 로깅하고 빈 목록을 반환합니다.
            logger.warning("Failed to read local metadata JSON: %s", exc)
            return []

    def _write_raw_records(self, records: list[dict[str, Any]]) -> None:
        # 원본 파일 손상을 줄이기 위해 먼저 임시 파일에 메타데이터를 기록합니다.
        tmp_path = self._metadata_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 임시 파일 쓰기가 끝난 후 실제 메타데이터 파일로 교체합니다.
        tmp_path.replace(self._metadata_path)

    def save(
        self,
        image_bytes: bytes,
        prediction: PredictionResult,
        mode: AppMode = "free",
        evaluation: ChallengeEvaluation | None = None,
    ) -> GalleryRecord:
        # 새 저장 항목의 식별자, 생성 시각, 이미지 경로를 만듭니다.
        record_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(UTC).isoformat()
        image_path = self._images_dir / f"{record_id}.png"
        # 전처리된 PNG 바이트를 이미지 파일로 저장합니다.
        image_path.write_bytes(image_bytes)
        # 예측 및 선택적 챌린지 결과를 JSON 직렬화 가능한 사전으로 구성합니다.
        entry: dict[str, Any] = {
            "record_id": record_id,
            "created_at": created_at,
            "mode": mode,
            "model_key": prediction.model_key,
            "model_name": prediction.model_name,
            "predicted_digit": prediction.predicted_digit,
            "confidence": round(prediction.confidence, 6),
            "target_digit": evaluation.target_digit if evaluation else None,
            "challenge_passed": evaluation.passed if evaluation else None,
        }
        # 기존 목록 맨 앞에 새 항목을 넣어 최신 기록을 우선 정렬합니다.
        records = self._read_raw_records()
        records.insert(0, entry)
        # 갱신된 전체 기록 목록을 원자적 교체 방식으로 기록합니다.
        self._write_raw_records(records)
        # 방금 저장한 항목을 호출자에게 바로 쓸 수 있는 도메인 객체로 돌려줍니다.
        return GalleryRecord(
            record_id=record_id,
            created_at=created_at,
            mode=mode,
            model_key=prediction.model_key,
            model_name=prediction.model_name,
            predicted_digit=prediction.predicted_digit,
            confidence=prediction.confidence,
            image_bytes=image_bytes,
            target_digit=entry["target_digit"],
            challenge_passed=entry["challenge_passed"],
        )

    def list_records(self, limit: int = 30) -> list[GalleryRecord]:
        # 요청 개수만큼 원시 기록을 읽고 반환용 결과 목록을 준비합니다.
        raw_records = self._read_raw_records()[:limit]
        results: list[GalleryRecord] = []
        # 각 메타데이터 항목에서 이미지 파일과 화면 표시용 레코드를 구성합니다.
        for item in raw_records:
            record_id = str(item["record_id"])
            image_path = self._images_dir / f"{record_id}.png"
            image_bytes = image_path.read_bytes() if image_path.exists() else None
            # 누락된 선택 필드에는 기본값을 적용해 호환 가능한 객체를 만듭니다.
            results.append(
                GalleryRecord(
                    record_id=record_id,
                    created_at=str(item["created_at"]),
                    mode=item.get("mode", "free"),
                    model_key=str(item.get("model_key", "")),
                    model_name=str(item.get("model_name", "Unknown")),
                    predicted_digit=int(item["predicted_digit"]),
                    confidence=float(item["confidence"]),
                    image_bytes=image_bytes,
                    target_digit=item.get("target_digit"),
                    challenge_passed=item.get("challenge_passed"),
                )
            )
        # 변환한 갤러리 레코드 목록을 반환합니다.
        return results

    def delete(self, record_id: str) -> None:
        # 지정된 식별자를 제외한 레코드만 남겨 메타데이터를 갱신합니다.
        records = [r for r in self._read_raw_records() if r.get("record_id") != record_id]
        self._write_raw_records(records)
        # 같은 식별자의 PNG 이미지가 있으면 함께 삭제합니다.
        image_path = self._images_dir / f"{record_id}.png"
        if image_path.exists():
            image_path.unlink(missing_ok=True)
