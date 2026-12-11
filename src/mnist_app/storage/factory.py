"""설정을 기준으로 로컬 또는 Supabase 저장소 구현체를 선택합니다."""
from __future__ import annotations

# 저장소 선택 과정을 기록할 로거와 설정/구현체 타입을 가져옵니다.
import logging

from mnist_app.config import AppSettings
from mnist_app.storage.base import StorageRepository
from mnist_app.storage.local import LocalStorageRepository
from mnist_app.storage.supabase import SupabaseStorageRepository

# 모듈 이름을 포함하는 팩토리 로거를 생성합니다.
logger = logging.getLogger(__name__)


def create_storage_repository(settings: AppSettings) -> StorageRepository:
    """설정을 기준으로 저장소를 생성하고 실패 시 로컬 저장소로 안전하게 전환합니다."""
    # 명시적으로 로컬을 요청하면 Supabase 설정을 고려하지 않습니다.
    if settings.storage_backend == "local":
        return LocalStorageRepository(settings.paths.gallery_dir)
    # 명시적으로 Supabase를 요청하면 Supabase 구현체를 사용합니다.
    if settings.storage_backend == "supabase":
        return SupabaseStorageRepository(settings.supabase)

    # auto mode: prefer Supabase when credentials exist, otherwise fallback locally
    # 자동 모드에서 Supabase 자격 증명이 있으면 먼저 연결을 초기화합니다.
    if settings.supabase.is_configured:
        try:
            return SupabaseStorageRepository(settings.supabase)
        except Exception as exc:
            # 초기화 실패 이유를 로그에 남기고 로컬 저장소를 계속 사용합니다.
            logger.warning(
                "Supabase initialization failed (%s); falling back to local storage.",
                exc,
            )
    # 자격 증명이 없거나 초기화가 실패하면 로컬 저장소로 동작합니다.
    return LocalStorageRepository(settings.paths.gallery_dir)
