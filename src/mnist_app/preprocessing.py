"""캔버스 이미지를 MNIST 추론용 텐서로 변환하는 전처리 파이프라인"""
from __future__ import annotations
import io #바이트버퍼에 PNG만들고,배열계산
import numpy as np
from PIL import Image

#모델별 정규화 상수,캔버스 설정타입
from mnist_app.config import(
    MNIST_MEAN,
    MNIST_STD,
    CanvasConfig,
    NormalizationMode
)

#전처리 결과 전달하는 데이터 타입
from mnist_app.schemas import PreprocessedImage

#배경 잡음 전경으로 오인하지 않게 적용할 최소 밝기
FOREGROUND_THRESHOLD: int = 15

def _to_grayscale(image_array:np.ndarray) -> np.ndarray:
    """RGBA,RGB 또는 2차원 배열 높이X너비 형태 uint8 흑백이미지로 변환"""
    arr = np.asarray(image_array) #입력 -> Numpy배열로 통일해 차원별 처리 시작!
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float32)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    #나머지 배열 모향은 현재 지원하지않음! 알림!
    else:
        raise ValueError(f"전처리에서 지원하지 않는 이미지 형태입니다: {arr.shape}")
    return np.clip(gray,0.0,255.0).astype(np.uint8)

def _center_by_mass(canvas_28:np.ndarray) -> np.ndarray:
    """28X28 흑백 이미지의 질량 중심을 캔버스 중앙 근처로 이동"""
    #픽셀 밝기를 가중치로 사용해 이미지의 밝기 중심을 계산
    total_mass = float(canvas_28.sum())
    #전경이 없으면 이동계산 없이 원본 반환
    if total_mass <= 0.0:
        return canvas_28
    #각 좌표 밝기계산 -> 세로·가로 무게중심을 구하기
    ys, xs = np.indices(canvas_28.shape,dtype=np.float32) 
    cy = float((ys * canvas_28).sum() / total_mass)
    cx = float((xs * canvas_28).sum() / total_mass)
    #무게중심을 중앙픽셀로 옮길 정수 이동량
    shift_y = int(round(canvas_28.shape[0] / 2.0 - 0.5 - cy))
    shift_x = int(round(canvas_28.shape[1] / 2.0 - 0.5 - cx))
    # 과도한 이동으로 숫자가 사라지지 않게 최대 4픽셀로 제한
    shift_y = max(-4, min(4, shift_y))
    shift_x = max(-4, min(4, shift_x))
    #이미 중앙에 있으면 복사 없이 원본 반환
    if shift_y == 0 and shift_x == 0:
        return canvas_28
    #이동 후 빈공간 배경 밝기 0으로 채울 배열
    shifted = np.zeros_like(canvas_28)
    # 입력 이미지의 높이와 너비
    h,w = canvas_28.shape
    #이동 방향에 맞게 복사할 원본 영역,목적영역경계계산
    src_y0 = max(0, -shift_y)
    src_y1 = min(h, h - shift_y)
    dst_y0 = max(0, shift_y)
    dst_y1 = min(h, h + shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(w, w - shift_x)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(w, w + shift_x)
    # 잘리지 않는 원본 영역을 계산한 목적 위치로 복사
    shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas_28[src_y0:src_y1, src_x0:src_x1]
    # 중심 이동이 끝난 28×28 이미지를 반환
    return shifted

def preprocess_canvas_image(
    image_array: np.ndarray,
    normalization: NormalizationMode = "zero_one",
    canvas_config: CanvasConfig | None = None,
) -> PreprocessedImage:
    """캔버스 이미지를 (1, 1, 28, 28) float32 텐서와 28×28 미리보기로 변환"""
    #호출자가 지정하지 않은 경우 기본 캔버스 설정
    cfg = canvas_config or CanvasConfig()
    #결과 이미지, 숫자 바운딩 영역 기준 크기 설정에서!
    size = cfg.model_image_size
    inner = cfg.inner_box_size
    
    gray = _to_grayscale(image_array)
    mask = gray > FOREGROUND_THRESHOLD
    if not np.any(mask):
        empty_display = np.zeros((size,size), dtype=np.uint8)
        empty_tensor = np.zeros((1,1,size,size),dtype=np.float32)
        return PreprocessedImage(
            model_input = empty_tensor,
            display_image=empty_display,
            is_empty=True,
        )
    #전경 좌표에서 숫자를 포함하는 최소 바운딩 박스
    ys, xs = np.where(mask)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    #숫자영역잘라내기, 가로세로비율
    cropped = gray[y_min:y_max,x_min:x_max]
    crop_h,crop_w = cropped.shape
    # 가장 긴 변을 내부 영역 크기에 맞추는 균일 배율 계산
    scale = inner / max(crop_h, crop_w)
    # 원본 비율을 유지하며 최소 1픽셀 크기로 새 크기 정함
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))
    # 고품질 LANCZOS 필터로 숫자 이미지를 축소 또는 확대
    resized = np.asarray(
        Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    # 최종 크기의 검은 배경 캔버스를 준비
    canvas_28 = np.zeros((size, size), dtype=np.uint8)
    # 숫자를 내부 캔버스 중앙에 배치할 오프셋을 계산
    offset_y = (size - new_h) // 2
    offset_x = (size - new_w) // 2
    # 크기 조정한 숫자를 검은 배경 캔버스에 복사
    canvas_28[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    # 픽셀 질량 중심이 이미지 중심에 오도록 이동
    centered = _center_by_mass(canvas_28)
    # 밝기값을 0~1 범위의 실수로 변환
    scaled = centered.astype(np.float32) / 255.0
    # 모델 사양에 맞게 MNIST 표준화 또는 0~1 정규화 적용
    if normalization == "mnist_standard":
        normalized = (scaled - MNIST_MEAN) / MNIST_STD
    elif normalization == "zero_one":
        normalized = scaled
    else:
        raise ValueError(f"Unsupported normalization mode: {normalization}")
    # 배치 및 채널 차원을 추가해 ONNX 입력 규격으로 만듦
    model_input = normalized.reshape(1, 1, size, size).astype(np.float32)
    # 모델 입력, 화면 미리보기, 빈 이미지 여부함께 반환
    return PreprocessedImage(
        model_input=model_input,
        display_image=centered,
        is_empty=False,
    )
    
def encode_png_bytes(image_array: np.ndarray) -> bytes:
    """2차원 흑백 or 3차원 RGBA,RGB Numpy배열을 PNG바이트로 인코딩"""
    #PIL처리가능한 8비트형식으로 통일
    arr = np.array(image_array,dtype=np.uint8)
    #Numpy 배열에서 PIL이미지객체 만듦
    pil_image = Image.fromarray(arr)
    #PNG데이터 버퍼에 기록
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    #저장된 PNG 바이트 반환
    return buffer.getvalue()