# SnapGate · AI 대화형 이미지 검색(CLIP) & 손글씨 사람 확인(MNIST ONNX) 서비스

자연어 대화로 원하는 분위기의 고화질 사진을 찾고, 다운로드 시 손글씨 숫자 인증(CAPTCHA)을 거쳐 원본 이미지를 내려받는 CV + NLP 하이브리드 웹 서비스입니다.

- **Live Demo (Streamlit Cloud)**: [https://snapgate-mnist-aqumwyehw8tzrwpm5bmdtb.streamlit.app/](https://snapgate-mnist-aqumwyehw8tzrwpm5bmdtb.streamlit.app/)
- **Repository**: `https://github.com/KIMRAHUI/snapgate-mnist`
- **Docker Hub (기본 경량판)**: `docker.io/kimrahui/snapgate-mnist:latest`
- **Docker Hub (CLIP 통합 최종판)**: `docker.io/kimrahui/snapgate-curator:latest`

---

## 1. 서비스 아키텍처 및 동작 흐름

```mermaid
flowchart LR
    A["사용자 자연어 대화 / 필터 탐색<br/>(AI 대화로 찾기 · 사진 둘러보기)"] --> B["NLP 의도 분석 (3단계 대체)<br/>① HF LLM 자동 선택 → ② 로컬 한→영 번역 → ③ 고유어 용어집<br/>검색어·비율·색상·CLIP 문장 추출"]
    B --> C["Unsplash API 4단계 완화 검색<br/>후보 고화질 사진 12장 수집"]
    C --> D["CLIP 멀티모달 재정렬<br/>openai/clip-vit-base-patch32<br/>코사인 유사도 Top-6"]
    D --> E["다운로드 클릭"]
    E --> F["사람 확인 모달 (@st.dialog)<br/>입력 캔버스 → 28x28 전처리 → ONNX 추론"]
    F -- 목표 일치 & 신뢰도 통과 --> G["원본 JPG 다운로드 잠금 해제"]
    F --> H["이미지 저장소<br/>Supabase (mission17) / Local Fallback"]
```

### 화면 구성
- **AI 대화로 찾기**: 자연어로 분위기·구도·색감을 입력하면 대화 맥락을 유지해 조건을 추출하고, Unsplash 후보 사진 12장을 CLIP 이미지-텍스트 코사인 유사도 순으로 정밀 재정렬해 Top-6와 `어울림 %`를 표시합니다. 화면 문구는 "사진을 찾고 있어요", "이런 사진을 찾았어요"처럼 기술 용어 없이 쉬운 말로 안내하고, 검색 방식 · 모델 · 실패 원인 같은 기술 정보는 관리자에게만 보여줍니다.
- **사진 둘러보기**: 사이드바 필터(테마 카테고리, 사진 비율, 색상 톤, 정렬 기준)와 검색창으로 Unsplash 고화질 사진 피드를 탐색합니다.
- **다운로드 전 사람 확인 모달**: 어느 탭에서든 사진의 `다운로드`를 누르면 모달이 열리고, 제시된 숫자를 직접 그려 통과하면 원본 `.jpg` 다운로드 버튼이 활성화됩니다.
- **숨김 관리자 모드**: 사이드바 최하단 구분선 아래 투명 영역을 **3회 클릭**하면 비밀번호 입력창이 나타나며(`hmac.compare_digest` 검증, 기본값 `admin1234`, `.env` `ADMIN_PASSWORD`), 인증 후 AI 모델 전환 및 Supabase 인증 기록 갤러리(`전체 보기` / `자유 그리기` / `통과` / `실패` 필터 및 삭제)를 관리할 수 있습니다. 관리자 인증은 URL이 아닌 서버 메모리에 만료 시각으로 저장되어 새로고침해도 **2시간 동안 유지**되며, `관리자 로그아웃` 시 즉시 해제됩니다.
- **새로고침 상태 유지**: 보고 있던 탭 · 사이드바 필터 · 검색어는 URL 쿼리 파라미터(`?tab=explore&cat=…`)에, AI 대화 기록은 서버 메모리에 대화 ID(`sid`)별로 저장해 새로고침 후에도 그대로 복원합니다. (서버 재시작 시 대화 기록 초기화, 최대 200개 대화 보관)
- **단독 실행 모드**: API 키 없이 컨테이너만 단독 실행하면 첫 화면에 손글씨 숫자 인식(입력 캔버스 · 28×28 전처리 · 0~9 확률 막대 차트) 및 로컬 이미지 저장소 화면이 바로 표시됩니다.

---

## 2. 사용 모델 및 파이프라인 비교

| 역할 | 모델 | 크기 / 실행 방식 | 특징 |
| :--- | :--- | :--- | :--- |
| **멀티모달 이미지 재정렬 (CV + NLP)** | `openai/clip-vit-base-patch32` | Hugging Face 로컬 CPU (`@st.cache_resource`) | 후보 사진 12장 병렬 임베딩 및 코사인 유사도 Top-6 정렬 |
| **대화 의도 분석 (NLP) ①** | HF Inference Providers 채팅 모델 (기본 `Qwen/Qwen2.5-7B-Instruct`, 미지원 시 라우터에서 제공 중인 모델 자동 선택) | HF Inference API | 멀티턴 맥락 유지, JSON 필터(`query`, `clip_prompt`, `orientation`, `color`) 추출 |
| **한→영 번역 대체 (NLP) ②** | `Helsinki-NLP/opus-mt-ko-en` (MarianMT) | 로컬 CPU, 최초 1회 다운로드 (약 300 MB) | LLM을 쓸 수 없을 때 사전 없이 자유 한국어 요청을 영어 검색어로 변환 |
| **고유어 용어집 ③** | 규칙 기반 (`_KO_KEYWORD_MAP`) | 코드 내장 | 떡볶이 · 포장마차 · 한옥 등 번역 모델이 오역하기 쉬운 한국 고유어 보정, 번역기도 없을 때 최종 대체 |
| **손글씨 인증 · 공식 모델 (CV)** | `ONNX Model Zoo · mnist-12.onnx` | GitHub 1회 다운로드 & 캐싱 (`25.5 KB`) | `[0.0, 1.0]` 정규화 입력 |
| **손글씨 인증 · 경량 모델 (CV)** | `Custom CNN · INT8 정적 양자화` | 번들 ONNX (`428.1 KB`) | `(x/255 - 0.1307) / 0.3081` 표준화, 정확도 `98.81%`, 단건 추론 `0.076 ms` |

### 대화 의도 분석 3단계 대체 구조 (`src/curator_app/llm_parser.py`)
1. **LLM 자동 선택**: 설정 모델이 제공 중단(`model_not_supported`) · 제공자 서버 오류(5xx)이면 `https://router.huggingface.co/v1/models`에서 현재 제공 중인 모델 목록을 받아 한국어에 강한 계열(Qwen3 → Qwen2.5 → Llama-3 → Gemma) 순으로 최대 4개까지 재시도하고, 성공한 모델은 기억해 다음 요청부터 먼저 사용합니다. 토큰 오류(401) · 크레딧 소진(402) · 권한(403) · 요청 한도(429)는 모델을 바꿔도 같으므로 즉시 다음 단계로 넘어갑니다.
2. **로컬 번역**: 요청형 표현("사진", "보여줘")과 오타 낱자모("ㄴ")를 지운 뒤 한국어를 영어로 번역해 검색어 · CLIP 문장을 만듭니다. 번역 결과의 낱글자 · 부적절한 단어는 제거하고, "세로로 바꿔줘"처럼 조건만 바꾸는 후속 요청은 번역 없이 이전 검색어를 유지합니다.
3. **고유어 용어집**: 용어집 단어가 있으면 오역을 막기 위해 우선 사용하고, 사진의 주인공(음식 · 명소 · 동물)을 검색어 맨 앞에 둡니다. 용어집이 문장을 모두 설명하면 번역을 덧붙이지 않습니다. (예: "길거리 떡볶이 포장 마차" → `tteokbokki korean street food stall`)

### HTTP 클라이언트
모델 다운로드 · Unsplash API · CLIP 썸네일 요청은 Pydantic이 유지보수하는 httpx 포크인 **`httpx2`**(OS 인증서 저장소 기반 검증)로 처리합니다. `huggingface-hub`가 이미 사용하는 라이브러리라 추가 설치가 없으며, `httpx`는 Supabase 클라이언트 의존성으로만 남아 있습니다.

---

## 3. 테스트 및 Docker 최적화 지표

### 단위 테스트 (`pytest`)
핵심 로직을 UI와 분리해 7개 모듈, 총 **44건의 단위 테스트**를 작성하고 전체 통과를 검증했습니다.

| 테스트 모듈 | 검증 항목 | 건수 |
| :--- | :--- | ---: |
| `tests/test_curator.py` | JSON 파싱, 한국어 의도·필터 추출, 멀티턴 맥락 유지, CLIP 코사인 유사도 정렬, LLM 모델 자동 전환 · 오류 분류, 로컬 번역 대체 · 번역 실패 시 용어집 전환, 오역 · 부적절 단어 · 오타 · 악센트(café) 처리 | 21 |
| `tests/test_preprocessing.py` | 빈 캔버스 판별, 질량 중심 정렬, `[0, 1]`·표준화 정규화, PNG 인코딩 | 5 |
| `tests/test_inference.py` | Softmax 수치 안정성, Mock 추론, 텐서 shape 예외 처리 | 3 |
| `tests/test_model_manager.py` | 디스크 캐시 재사용, 커스텀 모델 예외, 프로바이더 분기, INT8 실제 추론 | 5 |
| `tests/test_challenge.py` | 직전 숫자 중복 방지, 임계값 통과/미달, 숫자 불일치, 범위 예외 | 5 |
| `tests/test_storage.py` | 로컬 저장소 CRUD, Supabase 미설정 시 자동 Fallback | 2 |
| `tests/test_unsplash.py` | 응답 메타데이터 파싱, 키 누락 검증, 필터 기본값 | 3 |
| **합계** | **`uv run pytest` 전체 통과** | **44 passed** |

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
│   │   ├── llm_parser.py               # 멀티턴 의도 파서 (LLM 자동 선택 → 로컬 번역 → 용어집)
│   │   ├── local_translator.py         # 로컬 한→영 번역기 (opus-mt-ko-en) & 검색 키워드 정리
│   │   ├── unsplash_client.py          # 4단계 필터 완화 Unsplash 검색 클라이언트
│   │   ├── clip_reranker.py            # CLIP 병렬 임베딩 & 코사인 유사도 재정렬
│   │   └── ui/app.py                   # (보관용) 통합 이전 단독 큐레이터 화면, 전체 주석 처리
│   └── mnist_app/
│       ├── config.py & schemas.py      # ModelSpec, AppSettings, 도메인 데이터클래스
│       ├── model_manager.py            # ONNX 1회 다운로드 & 바이트 세션 로딩
│       ├── preprocessing.py            # Bounding Box 크롭 & 28x28 질량 중심 정렬
│       ├── inference.py                # ONNX Runtime 추론 & Softmax
│       ├── challenge.py                # 사람 확인 목표 숫자 출제 & 임계값 판정
│       ├── storage/                    # StorageRepository (Supabase / Local Fallback)
│       └── ui/                         # Streamlit UI, 미니멀 CSS, 다운로드 인증 모달, 새로고침 상태 유지
└── tests/                              # pytest 단위 테스트 44종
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
실행 후 브라우저에서 `http://localhost:8501` 로 접속합니다. 첫 AI 대화 요청 시 CLIP · 번역 모델을 내려받느라 1 ~ 2분 걸릴 수 있습니다.

> **보안상 API 키는 Docker 이미지에 넣지 않았습니다.** 이미지는 Docker Hub에 공개되어 누구나 내려받을 수 있고, 내려받은 사람은 이미지 안의 파일을 꺼내 볼 수 있기 때문입니다. 그래서 `.env`는 `.dockerignore` · `.gitignore`로 제외했고, 키 없이 실행하면 **단독 실행 모드**(손글씨 인식 + 사람 확인 + 저장 기록)로 열립니다.
> 사진 검색 탭(`AI 대화로 찾기` · `사진 둘러보기`)까지 확인하려면 [Unsplash 개발자 페이지](https://unsplash.com/developers)에서 무료 Access Key를 발급받아 `.env.example`을 복사한 `.env`에 `UNSPLASH_ACCESS_KEY`를 넣고 위의 `--env-file .env` 명령으로 실행하세요. `HF_TOKEN`은 없어도 로컬 번역 · 용어집으로 대체 검색이 동작합니다.

### Streamlit Community Cloud 배포
- **접속 주소**: [https://snapgate-mnist-aqumwyehw8tzrwpm5bmdtb.streamlit.app/](https://snapgate-mnist-aqumwyehw8tzrwpm5bmdtb.streamlit.app/)
- **구성**: 진입 파일 `app.py`, Python 3.12, `requirements.txt` 고정 의존성, API 키는 앱 **Secrets**(`st.secrets`)로 주입
- 무료 플랜 특성상 일정 시간 미사용 시 슬립 상태가 되며, 첫 접속 · 첫 AI 검색 시 기동 및 모델 로드에 1분 내외 걸릴 수 있습니다.

### 환경변수 (`.env`)
| 변수 | 설명 |
| :--- | :--- |
| `UNSPLASH_ACCESS_KEY` | Unsplash 사진 검색 (없으면 단독 실행 모드) |
| `HF_TOKEN` | Hugging Face Inference Providers 호출용 토큰 |
| `HF_CHAT_MODEL` | 우선 시도할 채팅 모델 (기본 `Qwen/Qwen2.5-7B-Instruct`, 미지원 시 자동 대체) |
| `TRANSLATOR_MODEL_ID` | LLM을 쓸 수 없을 때 사용할 로컬 번역 모델 (기본 `Helsinki-NLP/opus-mt-ko-en`) |
| `CLIP_MODEL_ID` | CLIP 재정렬 모델 (기본 `openai/clip-vit-base-patch32`) |
| `SUPABASE_URL`, `SUPABASE_KEY` | 인증 기록 저장소 (없으면 로컬 JSON 저장) |
| `ADMIN_PASSWORD` | 숨김 관리자 모드 비밀번호 (기본 `admin1234`, 평가 · 테스트용 공개) |

---

## 6. 알려진 한계
- **HF 무료 크레딧**: Hugging Face 무료 추론 크레딧이 소진되면(HTTP 402) LLM 대신 로컬 번역 · 용어집으로 동작하므로, "아까 거에서 더 어둡게" 같은 대화 맥락 이해는 제한됩니다.
- **한국 고유 콘텐츠 부족**: Unsplash는 해외 사진 서비스라 떡볶이 · 포장마차 같은 한국 고유 음식 · 장소 사진이 적습니다.
- **`어울림 %`는 확률이 아님**: CLIP 코사인 유사도 0.15 ~ 0.35 구간을 50 ~ 99%로 변환한 표시용 점수입니다.
- **키 비공개**: 보안상 API 키는 공개 이미지 · 저장소 · 제출 zip에 포함하지 않았습니다. 사진 검색 탭은 본인의 Unsplash 키를 넣어야 열리며, 키가 없으면 단독 실행 모드로 동작합니다.
- **대화 기록 보관**: 새로고침 복원용 대화 기록은 서버 메모리에만 있어 서버 · 컨테이너 재시작 시 초기화됩니다.
