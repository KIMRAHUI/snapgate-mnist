"""ONNX 모델 다운로드, 로컬 캐시,InferenceSession 생성 담당"""
from __future__ import annotations
import logging
from pathlib import Path
import httpx2  # Pydantic이 유지보수하는 httpx 포크 (OS 인증서 저장소 기반 검증, huggingface-hub와 공용)
import onnxruntime as ort
from mnist_app.config import ModelSpec

logger = logging.getLogger(__name__)

#↓보다 작은 파일은 정상 모델이 아닌 다운로드 오류로 판단
MIN_VALID_MODEL_BYTES = 1_024

def ensure_model_file(spec: ModelSpec, time_seconds:float = 60.0) -> Path:
    """ONNX 모델 파일이 로컬에 없으면 한번만 다운로드 -> 캐시"""
    target_path = spec.file_path
    # 적절한! 크기의 캐시파일 있으면 재 다운로드 없이 재사용
    if target_path.exists() and target_path.stat().st_size >= MIN_VALID_MODEL_BYTES:
        logger.debug("캐시된 모델 파일을 사용합니다: %s", target_path)
        return target_path
    # 다운로드 주소가 없는 커스텀 모델 -> 로컬 파일 없을때 오류 알림
    if not spec.download_url:
        raise FileNotFoundError(f"로컬 커스텀 모델 파일 찾을 수 없습니다: {target_path}")
    #캐시 디렉터리가 아직 없다면 파일을 저장할 폴더 만들기
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # 다운로드 중인 파일은 임시 확장자로 저장 -> 불완전한 캐시 노출 방지
    tmp_path = target_path.with_suffix(".onnx.tmp")
    logger.info("ONNX 모델 다운로드 중: '%s' (%s)", spec.key, spec.download_url)
    try:
        """리다이렉트허용,제한시간내 모델-> 스트리밍으로받음"""
        with httpx2.Client(follow_redirects=True,timeout=time_seconds) as client:
            with client.stream("GET",spec.download_url) as response:
                #HTTP 오류 응답 -> 예외로 처리해서 잘못된 모델 저장 방지
                response.raise_for_status()
                #응답전체->메모리에 올리지않음! 청크단위로 임시파일에 사용
                #한 청크당 65,536바이트(64 KiB, 약 64 KB)
                with tmp_path.open("wb") as fp:
                    for chunk in response.iter_bytes(chunk_size=65_536):
                        fp.write(chunk)
        # 저장한 임시 모델의 크기를 확인
        size_bytes = tmp_path.stat().st_size
        # 비정상적으로 작은 응답 : 모델 파일 채택X
        if size_bytes < MIN_VALID_MODEL_BYTES:
            raise RuntimeError(
                f"다운로드된 모델 파일이 비정상적으로 작습니다 ({size_bytes} bytes)."
            )
        # 검증된 임시 파일 -> 최종 캐시 경로로 이동합니다.
        tmp_path.replace(target_path)
        logger.info("ONNX 모델을 저장했습니다: %s (%.1f KB)", target_path, size_bytes / 1024)
        # 후속 추론 단계에서 사용할 모델 경로를 반환.
        return target_path
    except Exception:
        # 다운로드나 검증에 실패하면 남은 임시 파일을 정리.
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        # 원래 예외를 호출자에게 전달해 실패 원인을 숨기지 않음!.
        raise
                        

def load_onnx_session(spec: ModelSpec) -> ort.InferenceSession:
    """모델 바이트를 읽고 사용 가능한 경우 CUDA 우선 ONNX Runtime 세션을 로드"""
    # 모델 파일이 준비되어 있는지 확인하고 필요한 경우 다운로드
    model_path = ensure_model_file(spec)
    # ONNX Runtime에 파일 경로 대신 모델 바이트를 전달
    model_bytes = model_path.read_bytes()
    # CUDA가 사용 가능하면 우선 사용하고, 미지원 연산에는 CPU를 사용
    providers = []
    if "CUDAExecutionProvider" in ort.get_available_providers():
        # 설치된 CUDA/cuDNN 런타임 DLL을 ONNX Runtime이 찾도록 미리 로드
        ort.preload_dlls()
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    session = ort.InferenceSession(
        model_bytes,
        providers=providers,
    )
    logger.info(
        "ONNX 추론 세션을 불러왔습니다. 모델: '%s', 실행 프로바이더: %s",
        spec.key,
        session.get_providers(),
    )
    # 추론에 사용할 초기화된 세션을 반환합니다.
    return session
    
    