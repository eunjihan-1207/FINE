# 현재 상태 (2026-11-30 기준)

PR #2(`backend/rag-db` → `main`)의 설명은 병합 전 시점의 내용임. 이후 바뀐 사항을 이 문서에 정리함. 구현과 평가의 상세는 `eval/README.md` 참고.

## PR #2 설명과 달라진 점

| PR #2 설명 | 현재 |
|---|---|
| 같은 종목의 최근 7일 공시에서 조각 최대 5개 검색 | 7일 범위에서 30개를 검색한 뒤 사건의 후보 공시(`candidate_doc_ids`) 조각만 상위 5개 사용 |
| 검토 단계에서 FAIL이면 분석문을 내보내지 않음 | 조각 검색 방식은 분석문을 내보내고 검토 결과와 사유를 `review`에 표시. 기존 방식(baseline)은 그대로 차단 |
| 원인 유형 6종 | `filing`, `market`, `unknown` 3종 (labels와 같은 값) |
| 혜민님 담당 함수 연결과 통합 테스트 필요, 그 전에는 RAG 요청에 503 | `backend/rag.py` 연결 완료. 실제 DB, Ollama, Gemini로 실행 확인 |

## 구현된 것

- 데이터: 문장 조각 1,645개, 표 조각 453개 적재 (bge-m3, 1,024차원)
- 서버: `POST /events/{id}/analyze?mode=rag|baseline`
- 조각 검색 브리핑: 검색 → 후보 공시 선별 → 작성 → 수치 대조 → 검토. 근거가 없으면 모델 호출 없이 보류
- LangGraph 흐름 (`backend/graph.py`): 근거 없음, 수치 불일치, 한국어가 아닌 문장, 검토 FAIL에 따른 분기와 1회 재작성
- 화면 (`frontend/app.py`): 사건 선택, 수치 표, 주가 그래프, 브리핑, 근거 조각, 실행 경로, 공시 질문
- 평가 (`eval/`): 76건 본 평가, 질문 답변 42문항

LangGraph 흐름과 질문 기능은 화면과 `backend/rag_local.py`에서 사용함. 서버의 `mode=rag`는 `analysis.analyze_rag`를 사용함.

## 평가 요약 (gemini-3.5-flash-lite)

| 항목 | 기존 방식 | 조각 검색 |
|---|---|---|
| 공시에서 가져온 수치 (브리핑당 평균, 정답 공시 36건) | 0.31 | 3.83 |
| 공시 수치가 하나도 없는 브리핑 | 31/35 | 9/36 |
| 수치 일치 | 해당 없음 | 145/145 |
| 원인이 아닌 공시를 원인으로 든 경우 (40건) | 0 | 0 |

질문 답변: 답하지 않아야 할 질문 18/18, 수치 일치 35/35, 답이 있는 질문 12/24.

## 미구현 (중간발표 계획 대비)

뉴스 검색, BM25 결합과 reranker, 표 조각 검색, 날짜 단위 포트폴리오 화면, 범용 LLM과의 비교.

## 실행

```sh
python -m pip install -r frontend/requirements.txt -r backend/requirements-gemini.txt
python -m streamlit run frontend/app.py
```
