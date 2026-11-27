## 프로젝트 구조

```text
jpus-ai-refactored/
├── app/
│   ├── main.py                   # FastAPI 초기화·DI·라우터 등록
│   ├── dependencies.py           # 라우터에서 서비스 가져오기
│   ├── core/
│   │   ├── config.py             # 환경 설정
│   │   └── errors.py             # 도메인 예외
│   ├── api/
│   │   ├── index.py              # GET/POST/PUT/DELETE /index
│   │   └── search.py             # POST /search
│   ├── schemas/
│   │   ├── index.py              # 게시글 요청·응답 모델
│   │   └── search.py             # 검색 요청·응답 모델
│   ├── services/
│   │   ├── indexing_service.py   # CRUD, SQLite 저장, 검색 상태 교체
│   │   ├── search_service.py     # ANN+BM25 → RRF → Reranker
│   │   ├── embedding.py          # E5 문서/쿼리 임베딩
│   │   ├── query_rewriter.py     # Ollama 재작성 + 원본 fallback
│   │   └── reranker.py           # CrossEncoder 최종 순위
│   ├── search/
│   │   ├── tokenizer.py          # Kiwi 형태소 분석
│   │   ├── bm25.py               # BM25 키워드 검색
│   │   ├── vector_index.py       # USearch ANN
│   │   └── rrf.py                # RRF 결합 함수
│   └── repositories/
│       └── document.py           # SQLite 데이터 접근
├── tests/test_core.py            # 모델 다운로드 없는 기본 테스트
├── requirements.txt
└── .gitignore
```
