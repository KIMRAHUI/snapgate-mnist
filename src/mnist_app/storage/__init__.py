"""로컬 및 Supabase 저장소를 지원하는 저장소 패키지입니다."""
# 앱에서 바로 사용할 저장소 계약과 팩토리, 두 구현체를 패키지 경로로 가져옵니다.
from mnist_app.storage.base import StorageRepository
from mnist_app.storage.factory import create_storage_repository
from mnist_app.storage.local import LocalStorageRepository
from mnist_app.storage.supabase import SupabaseStorageRepository

# 외부에서 import할 수 있는 공개 저장소 API를 제한해 명시합니다.
__all__ = [
    "StorageRepository",
    "LocalStorageRepository",
    "SupabaseStorageRepository",
    "create_storage_repository",
]
