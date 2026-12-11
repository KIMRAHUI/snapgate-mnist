from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

NormalizationMode = Literal["zero_one","mnist_standard"]
StorageBackendMode = Literal["auto","local","supabase"]

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Mission 16 커스텀 모델은 입력을 (픽셀값/255 - 0.1307) / 0.3081로 표준화
MNIST_MEAN: float = 0.1307
# 공식 mnist-12 모델은 이 값을 사용하지 않고 [0, 1] 범위 입력을 사용
MNIST_STD: float = 0.3081

@dataclass(frozen=True)
class ModelSpec:
    """지원되는 MNIST ONNX모델의 메타데이터 설명"""
    key: str
    display_name: str
    filename: str
    local_dir: Path
    normalization: NormalizationMode
    description: str
    download_url: str | None = None#최초사용시 내려받을 공식모델 주소
    
    @property
    def file_path(self) -> Path:
        return self.local_dir / self.filename
    

@dataclass(frozen=True)
class AppPaths:
    """애플리케이션이 사용하는 파일 및 폴더 경로 정의"""
    root: Path = PROJECT_ROOT
    models_downloaded: Path = PROJECT_ROOT / "models" / "downloaded"#다운로드한 공식 ONXX모델 보관
    models_custom: Path = PROJECT_ROOT / "models" / "custom"#직접만든 ONXX모델 보관
    gallery_dir: Path = PROJECT_ROOT / "data" / "gallery"#캡처한그림,예측정보 로컬로 저장할 갤러리폴더
    

@dataclass(frozen=True)
class CanvasConfig:
    """그리기 캔버스와 전처리 이미지의 크기 및 색상 설정"""
    canvas_size: int = 280
    default_stroke_width: int = 18
    stroke_color: str = "#FFFFFF"
    background_color: str = "#000000"
    model_image_size: int = 28#전처리되는 최종 이미지크기
    inner_box_size: int = 20#숫자를 중앙에 배치할 내부영역크기
    
@dataclass(frozen=True)
class ChallengeConfig:
    """사람 확인 목표 숫자 CAPTCHA 데모 설정"""
    default_threshold: float = 0.70
    min_threshold: float = 0.50
    max_threshold: float = 0.99
    auto_refresh_after_failures: int = 3#연속실패횟수 이 값 넘으면 새문제로 자동 변경
    
@dataclass(frozen=True)
class SupabaseConfig:
    """Supabase 저장소와 DB설정"""
    url: str
    key: str 
    bucket: str = "mnist-drawings"#스토리지버킷이름:사용자가 그린 이미지 저장
    schema: str = "mission17"#전용 Postgres 스키마 이름
    table: str = "mnist_predictions" #예측결과,메타데이터기록
    
    @property
    def is_configured(self) -> bool:
        """주소,키 모두 설정 -> 저장소 활성화"""
        return bool(self.url.strip() and self.key.strip())
    
@dataclass(frozen=True)
class UnsplashConfig:
    """Unsplash 이미지 탐색 API 설정"""
    access_key: str = ""
    default_per_page: int = 9

    @property
    def is_configured(self) -> bool:
        return bool(self.access_key.strip())


@dataclass(frozen=True)
class AppSettings:
    """애플리케이션 전체의 불변 설정 묶음"""
    paths: AppPaths#애플리케이션 전체에서 사용할 파일경로 묶음
    canvas: CanvasConfig #캔버스크기,색상설정
    challenge: ChallengeConfig#사람 확인 문제 통과기준, 새 문제 조건
    storage_backend: StorageBackendMode#예측 결과 저장소 사용할 백엔드 모드
    supabase: SupabaseConfig#수퍼베이스연결및 저장대상 설정
    log_level: str #애플리케이션 로그 출력 결정
    unsplash: UnsplashConfig = UnsplashConfig() #Unsplash API 설정
    admin_password: str = "admin1234" #관리자 인증 비밀번호 (.env ADMIN_PASSWORD로 재정의 가능)
    
def build_model_registry(paths: AppPaths) -> dict[str, ModelSpec]:   
    """지원하는 ONNX모델목록을 공식모데르,Mission16INT8모델로구성해반환"""
    return {
        "onnx_zoo_mnist12": ModelSpec(
            key="onnx_zoo_mnist12",
            display_name="ONNX Model Zoo · MNIST-12 (공식)",
            filename="mnist-12.onnx",
            local_dir=paths.models_downloaded,
            normalization="zero_one",
            description="GitHub ONNX Model Zoo 공식 모델 (최초 1회 다운로드 & 캐싱, [0, 1] 입력)",
            download_url=(
                "https://github.com/onnx/models/raw/main/validated/vision/"
                "classification/mnist/model/mnist-12.onnx"
            ),
        ),
        "mission16_int8": ModelSpec(
            key="mission16_int8",
            display_name="Mission 16 · 직접 학습 CNN (INT8 양자화)",
            filename="mission_16_mnist_cnn_int8.onnx",
            local_dir=paths.models_custom,
            normalization="mnist_standard",
            description=(
                "이전 과제(Mission 16)에서 직접 학습·양자화한 경량 모델 "
                "(428 KB, 정확도 98.81%, 표준화 입력)"
            ),
            download_url=None,
        ),
    }

def load_settings() -> AppSettings:
    """환경 변수에서 애플리케이션 설정 읽고 기본값 적용"""
    paths = AppPaths()

    # STORAGE_BACKEND가 지정되지 않았거나 지원하지 않는 값 -> 자동 선택
    raw_backend = os.getenv("STORAGE_BACKEND", "auto").strip().lower()
    storage_backend: StorageBackendMode = (
        raw_backend if raw_backend in ("auto", "local", "supabase") else "auto"  # type: ignore[assignment]
    )

    # 문제 통과 기준을 환경 변수로 받되, 숫자가 아니거나 범위를 벗어나면 기본값을 적용
    raw_threshold = os.getenv("CHALLENGE_CONFIDENCE_THRESHOLD", "0.70")
    try:
        threshold = float(raw_threshold)
    except ValueError:
        threshold = 0.70
    threshold = min(max(threshold, 0.50), 0.99)

    # Supabase 자격 증명과 저장 위치를 환경 변수에서 읽어 구성
    supabase = SupabaseConfig(
        url=os.getenv("SUPABASE_URL", "").strip(),
        key=os.getenv("SUPABASE_KEY", "").strip(),
        bucket=os.getenv("SUPABASE_BUCKET", "mnist-drawings").strip() or "mnist-drawings",
        schema=os.getenv("SUPABASE_SCHEMA", "mission17").strip() or "mission17",
        table=os.getenv("SUPABASE_TABLE", "mnist_predictions").strip() or "mnist_predictions",
    )

    unsplash = UnsplashConfig(
        access_key=os.getenv("UNSPLASH_ACCESS_KEY", "").strip(),
    )

    return AppSettings(
        paths=paths,
        canvas=CanvasConfig(),
        challenge=ChallengeConfig(default_threshold=threshold),
        storage_backend=storage_backend,
        supabase=supabase,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        unsplash=unsplash,
        admin_password=os.getenv("ADMIN_PASSWORD", "admin1234").strip() or "admin1234",
    )
 
 # 시작 시 한 번만 읽어 애플리케이션 전역에서 공유할 설정
SETTINGS: AppSettings = load_settings()
# 선택 가능한 두 ONNX 모델과 각 모델의 전처리 규칙을 미리 구성
MODEL_REGISTRY: dict[str, ModelSpec] = build_model_registry(SETTINGS.paths)   

    
    
    
    


    