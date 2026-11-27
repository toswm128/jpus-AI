# JPUS AI Search (prototype)

20개의 예시 게시글을 대상으로 E5+USearch (의미 검색), Kiwi+BM25 (키워드 검색), RRF (순위 통합), BGE CrossEncoder (재정렬), Ollama (검색어 재작성)를 FastAPI로 제공합니다.

## Prerequisites

- Python 3.10+
- Ollama 실행 중이며 `qwen3.5:4b` 다운로드 완료

## Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
```

## Run

```powershell
python -m uvicorn main:app --reload --port 8000
```

브라우저: http://localhost:8000/docs

요청 예시:

```json
{"query":"자바 NPE 왜 뜨냐","top_k":5,"candidate_k":10}
```

Ollama 연결에 실패하면 검색어 재작성을 생략하고 원본 검색어로 검색합니다. 처음 실행하면 SentenceTransformer와 CrossEncoder 모델을 다운로드하므로 다소 오래 걸릴 수 있습니다.

## Scope

- 학습용 프로토타입: 문서 20개 하드코딩
- 게시글 생성·수정·삭제, 검색 인덱스 파일 저장, DB 연동 미구현
- Reranker `score`는 확률이 아닌 순위 비교용 점수
