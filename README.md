# SnapGate · AI 대화형 이미지 검색(CLIP) & 손글씨 사람 확인(MNIST ONNX) 서비스

자연어 대화로 원하는 분위기의 고화질 사진을 찾고, 다운로드 시 손글씨 숫자 인증(CAPTCHA)을 거쳐 원본 이미지를 내려받는 CV + NLP 하이브리드 웹 서비스입니다.

- **Repository**: `https://github.com/KIMRAHUI/snapgate-mnist`
- **Docker Hub (기본 경량판)**: `docker.io/kimrahui/snapgate-mnist:latest`
- **Docker Hub (CLIP 통합 최종판)**: `docker.io/kimrahui/snapgate-curator:latest`

---

## 1. 서비스 아키텍처 및 동작 흐름

```mermaid
flowchart LR
    A["사용자 자연어 대화 / 필터 탐색<br/>(AI 대화로 찾기 · 사진 둘러보기)"] --> B["NLP 의도 분석<br/>키워드·비율·색상·시각 프롬프트 추출"]
    B --> C["Unsplash API 4단계 완화 검색<br/>후보 고화질 사진 12장 수집"]
    C --> D["CLIP 멀티모달 재정렬<br/>openai/clip-vit-base-patch32<br/>코사인 유사도 Top-6"]
    D --> E["다운로드 클릭"]
    E --> F["사람 확인 모달 (@st.dialog)<br/>입력 캔버스 → 28x28 전처리 → ONNX 추론"]
    F -- 목표 일치 & 신뢰도 통과 --> G["원본 JPG 다운로드 잠금 해제"]
    F --> H["이미지 저장소<br/>Supabase (mission17) / Local Fallback"]
```

### 화면 구성
- **AI 대화로 찾기**: 자연어로 분위기·구도·색감을 입력하면 대화 맥락을 유지해 조건을 추출하고, Unsplash 후보 사진 12장을 CLIP 이미지-텍스트 코사인 유사도 순으로 정밀 재정렬해 Top-6와 매칭 점수(`CLIP %`)를 표시합니다.
- **사진 둘러보기**: 사이드바 필터(테마 카테고리, 사진 비율, 색상 톤, 정렬 기준)와 검색창으로 Unsplash 고화질 사진 피드를 탐색합니다.
- **다운로드 전 사람 확인 모달**: 어느 탭에서든 사진의 `다운로드`를 누르면 모달이 열리고, 제시된 숫자를 직접 그려 통과하면 원본 `.jpg` 다운로드 버튼이 활성화됩니다.
- **숨김 관리자 모드**: 사이드바 최하단 구분선 아래 투명 영역을 **3회 클릭**하면 비밀번호 입력창이 나타나며(`hmac.compare_digest` 검증, 기본값 `admin1234`, `.env` `ADMIN_PASSWORD`), 인증 후 AI 모델 전환 및 Supabase 인증 기록 갤러리(`전체 보기` / `자유 그리기` / `통과` / `실패` 필터 및 삭제)를 관리할 수 있습니다.
- **단독 실행 모드**: API 키 없이 컨테이너만 단독 실행하면 첫 화면에 손글씨 숫자 인식(입력 캔버스 · 28×28 전처리 · 0~9 확률 막대 차트) 및 로컬 이미지 저장소 화면이 바로 표시됩니다.

---

## 2. 사용 모델 및 파이프라인 비교

| 역할 | 모델 | 크기 / 실행 방식 | 특징 |
| :--- | :--- | :--- | :--- |
| **멀티모달 이미지 재정렬 (CV + NLP)** | `openai/clip-vit-base-patch32` | Hugging Face 로컬 CPU (`@st.cache_resource`) | 후보 사진 12장 병렬 임베딩 및 코사인 유사도 Top-6 정렬 |
| **대화 의도 분석 (NLP)** | `Qwen/Qwen2.5-7B-Instruct` + 한국어 규칙 Fallback | HF Inference API / 로컬 Fallback | 멀티턴 맥락 유지, JSON 필터(`query`, `orientation`, `color`) 추출 |
| **손글씨 인증 · 공식 모델 (CV)** | `ONNX Model Zoo · mnist-12.onnx` | GitHub 1회 다운로드 & 캐싱 (`25.5 KB`) | `[0.0, 1.0]` 정규화 입력 |
| **손글씨 인증 · 경량 모델 (CV)** | `Custom CNN · INT8 정적 양자화` | 번들 ONNX (`428.1 KB`) | `(x/255 - 0.1307) / 0.3081` 표준화, 정확도 `98.81%`, 단건 추론 `0.076 ms` |

---

## 3. 테스트 및 Docker 최적화 지표

### 단위 테스트 (`pytest`)
핵심 로직을 UI와 분리해 7개 모듈, 총 **29건의 단위 테스트**를 작성하고 전체 통과를 검증했습니다.

| 테스트 모듈 | 검증 항목 | 건수 |
| :--- | :--- | ---: |
| `tests/test_curator.py` | JSON 파싱, 한국어 의도·필터 추출, 멀티턴 맥락 유지, CLIP 코사인 유사도 정렬 | 6 |
| `tests/test_preprocessing.py` | 빈 캔버스 판별, 질량 중심 정렬, `[0, 1]`·표준화 정규화, PNG 인코딩 | 5 |
| `tests/test_inference.py` | Softmax 수치 안정성, Mock 추론, 텐서 shape 예외 처리 | 3 |
| `tests/test_model_manager.py` | 디스크 캐시 재사용, 커스텀 모델 예외, 프로바이더 분기, INT8 실제 추론 | 5 |
| `tests/test_challenge.py` | 직전 숫자 중복 방지, 임계값 통과/미달, 숫자 불일치, 범위 예외 | 5 |
| `tests/test_storage.py` | 로컬 저장소 CRUD, Supabase 미설정 시 자동 Fallback | 2 |
| `tests/test_unsplash.py` | 응답 메타데이터 파싱, 키 누락 검증, 필터 기본값 | 3 |
| **합계** | **`uv run pytest` 전체 통과** | **29 passed** |

### Docker 경량화
- 기본 MNIST 이미지: `onnxruntime-gpu[cuda,cudnn]` (`9.25 GB`) → `onnxruntime` CPU + `UV_NO_CACHE=1` (**`922.64 MB`**, **-90.0%**)
- CLIP 통합 이미지: `pyproject.toml`에 `pytorch-cpu` 전용 인덱스를 명시해 CUDA 번들 없이 경량 CPU PyTorch(`120 MB`)로 구성

---

## 4. 프로젝트 구조

```text
.
├── app.py                              # Streamlit 엔트리포인트 (로컬 .env / Docker / Cloud Secrets 공용)
├── pyproject.toml & uv.lock            # uv 의존성 (pytorch-cpu 인덱스 포함) 및 pytest 설정
├── requirements.txt                    # Streamlit Cloud 배포용 고정 의존성
├── Dockerfile & .dockerignore          # uv 기반 경량 컨테이너 빌드
├── .env.example                        # 환경변수 템플릿
├── models/custom/
│   └── mission_16_mnist_cnn_int8.onnx  # 자체 양자화 INT8 ONNX 모델 (428 KB)
├── src/
│   ├── curator_app/
│   │   ├── config.py                   # HF LLM & CLIP 설정
│   │   ├── schemas.py                  # SearchIntent, PhotoCandidate, RankedPhoto
│   │   ├── llm_parser.py               # 멀티턴 자연어 의도 파서 (+ 한국어 Fallback)
│   │   ├── unsplash_client.py          # 4단계 필터 완화 Unsplash 검색 클라이언트
│   │   └── clip_reranker.py            # CLIP 병렬 임베딩 & 코사인 유사도 재정렬
│   └── mnist_app/
│       ├── config.py & schemas.py      # ModelSpec, AppSettings, 도메인 데이터클래스
│       ├── model_manager.py            # ONNX 1회 다운로드 & 바이트 세션 로딩
│       ├── preprocessing.py            # Bounding Box 크롭 & 28x28 질량 중심 정렬
│       ├── inference.py                # ONNX Runtime 추론 & Softmax
│       ├── challenge.py                # 사람 확인 목표 숫자 출제 & 임계값 판정
│       ├── storage/                    # StorageRepository (Supabase / Local Fallback)
│       └── ui/                         # Streamlit UI, 미니멀 CSS, 다운로드 인증 모달
└── tests/                              # pytest 단위 테스트 29종
```

---

## 5. 실행 및 배포 방법

### 로컬 실행 (`uv`)
```powershell
uv sync
uv run pytest
uv run streamlit run app.py
```

### Docker 실행
```powershell
# 단독 실행 (API 키 없이 손글씨 인식 및 로컬 저장소 즉시 동작)
docker run --rm -p 8501:8501 kimrahui/snapgate-curator:latest

# Unsplash / Supabase / HF 키 연동 실행
docker run --rm -p 8501:8501 --env-file .env kimrahui/snapgate-curator:latest
```
실행 후 브라우저에서 `http://localhost:8501` 로 접속합니다.
