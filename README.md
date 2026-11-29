# FINE

SEC 13F·8-K 공시와 이벤트 전후 주가를 바탕으로 주가 급변 이벤트를 분석합니다.

## 로컬 실행

저장소 루트에서 Python 3.11 이상으로 가상 환경을 만들고 설정 파일을 복사합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
cp -n backend/.env.example backend/.env
```

`backend/.env`의 `DATABASE_URL`에 Supabase의 **Connect → Session pooler** 연결 문자열을 입력합니다. 비밀번호에 URL 예약 문자가 있으면 퍼센트 인코딩합니다. 셸에 설정한 환경변수는 파일보다 우선합니다. [Supabase 연결 안내](https://supabase.com/docs/guides/database/connecting-to-postgres)

`DATABASE_COLUMNS`의 예시 값을 실제 열 이름으로 바꿉니다. Supabase SQL Editor에서 다음 쿼리로 열 이름과 자료형을 확인할 수 있습니다. `public` 이외의 스키마를 쓰면 쿼리와 `DATABASE_SCHEMA`를 맞춥니다.

```sql
SELECT table_name, column_name, data_type, udt_name
FROM information_schema.columns
WHERE table_schema = 'public'
  AND table_name IN ('events', 'prices', 'filings')
ORDER BY table_name, ordinal_position;
```

`events.event_status`와 `events.candidate_doc_ids`는 그 이름으로 조회합니다. 이벤트 및 공시 ID는 문자열, 정수, UUID를 지원하고 `candidate_doc_ids`는 배열이나 배열을 담은 JSON 텍스트를 받습니다. 날짜는 PostgreSQL의 날짜 또는 타임스탬프 열을 지정합니다. 공시 발췌에 쓸 텍스트 열이 있으면 `DATABASE_COLUMNS`의 `filings`에 `excerpt` 키로 열 이름을 추가합니다.

Ollama에서 답변 생성 모델과 질문 임베딩 모델을 설치합니다. 답변 모델의 기본값은 `qwen2.5:7b`이고 `OLLAMA_MODEL`로 변경할 수 있습니다. 질문 임베딩은 청킹 결과와 동일한 `bge-m3`를 사용합니다. 다른 주소에서 실행 중이면 `OLLAMA_BASE_URL`을 맞춥니다. [Ollama API 문서](https://docs.ollama.com/api/embed)

```sh
ollama pull qwen2.5:7b
ollama pull bge-m3
```

Gemini를 쓸 때는 `python -m pip install -r backend/requirements-gemini.txt`를 실행하고 `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`을 설정합니다. 분석문 생성과 근거 검토는 설정한 제공자로 요청합니다. [Gemini API 문서](https://ai.google.dev/api/generate-content)

서버는 시작할 때 설정을 읽습니다. `backend/.env`를 수정한 뒤에는 서버를 다시 시작합니다.

```sh
python -m uvicorn backend.main:app --reload
```

## API 호출

```sh
curl -i http://127.0.0.1:8000/health
curl 'http://127.0.0.1:8000/events?ticker=AAPL&limit=10&offset=0'
curl -X POST 'http://127.0.0.1:8000/events/EVENT_ID/analyze?mode=baseline'
curl -X POST 'http://127.0.0.1:8000/events/EVENT_ID/analyze?mode=rag'
```

`/health`는 `SELECT 1`의 결과를 반환하며 DB에 연결할 수 없으면 서버 상태와 함께 HTTP 503을 반환합니다. `/events`는 계산을 마친 이벤트를 날짜 내림차순으로 반환합니다. `limit`의 기본값은 20이고 최댓값은 100입니다.

`EVENT_ID`에는 이벤트 목록의 `id`를 넣습니다. 분석은 이벤트 날짜까지 최근 주가 기록과 이후 주가 기록을 각각 최대 5개 사용합니다. 기본 모드는 `rag`입니다. `baseline`은 후보 공시에서 최대 5개를 사용하며 발췌는 공시당 1,000자로 제한합니다.

성공 응답은 이벤트(`event`), 주가(`prices`), 분석문(`analysis`), 근거 상태(`evidence_status`), 공시의 ID·제목·원문 링크(`filings`), 모델(`model`)을 담습니다. `mode`, `cause_type`, `evidence`도 포함합니다.

이벤트의 `ret`, `abn_ret`, `mkt_ret`는 API에서 이미 %로 변환한 값입니다. 화면과 프롬프트에서 다시 100을 곱하지 않습니다. `holding_weight`는 소수 비율이고 `contribution`과 `contrib_bp`는 같은 bp 값입니다. 예를 들어 DB 수익률 `0.087379`는 API에서 `8.7379`로, 기여도 `54.6`은 그대로 `54.6`으로 전달됩니다.

`baseline`은 기존 자유 서술형 분석을 유지합니다. 기존 근거 검토 요청에서 분석문과 공시 발췌를 함께 보고 `cause_type`도 추출하며, RAG와 같은 원인 유형 목록을 사용합니다. 공시 발췌가 없으면 `unknown`을 반환하고 공시 근거가 부족하다고 표시합니다. `evidence`는 빈 목록입니다.

이벤트가 없으면 HTTP 404를, 계산을 마치지 않았으면 HTTP 409를, 모델 호출이 실패하거나 `baseline`의 근거 검토가 실패하면 HTTP 502를 반환합니다. `rag`의 검토 결과는 응답의 `review`(`verdict`, `reason`)에 담고 분석문은 그대로 반환합니다.

## RAG 연결

혜민님이 작성하는 `backend/rag.py`에는 `build_query(event)`, `build_prompt(event, prices, chunks)`, `parse_answer(text, chunks, event)`가 필요합니다. `ANSWER_SCHEMA`(출력 JSON 스키마)와 `no_evidence_result(event)`가 있으면 함께 사용합니다. 백엔드는 RAG 요청을 받을 때 이 모듈을 읽습니다. 모듈이 준비되기 전에도 서버와 `baseline`은 동작하며, `rag` 요청에는 HTTP 503으로 연결 대기 사유를 반환합니다.

검색 함수는 `Database.search_chunks(ticker, reaction_date, qvec, k)`입니다. 질문 임베딩은 `backend.llm.embed(text)`로 생성하며, 앱 내부에서는 환경 설정과 함께 호출합니다. 임베딩은 1,024차원과 유한한 숫자를 검증한 뒤 길이 1로 정규화합니다.

`backend/rag.py`에 `select_chunks`가 있으면 조각을 `SEARCH_K`개 검색한 뒤 이벤트의 `candidate_doc_ids`에 속한 조각만 상위 5개로 남깁니다. 7일 범위의 조각을 그대로 쓰면 며칠 전 공시를 원인으로 드는 문제가 있었습니다. 근거와 수치는 `eval/README.md`에 있습니다.

검색은 v2 문장 조각 중 잡음 표시가 없는 조각을 대상으로 합니다. 같은 종목의 공시에서 사건 당일 뉴욕시간 09:30 이전, 7일 전 뉴욕시간 00:00 이후의 조각을 코사인 유사도 순으로 5개 반환합니다. 실제 `vector(1024)` 컬럼을 확인해 `embedding` 또는 `embedding_v2`를 선택합니다.

`chunks`는 `chunk_id`, `doc_id`, `document_key`, `section_title`, `content`, `source_url`, `score`를 담은 객체 목록입니다. `parse_answer`는 `cause_type`, `summary`, `cited_chunk_ids`를 담은 객체를 반환해야 합니다. 백엔드는 유형과 인용 ID를 검증하고, 같은 모델에 근거 검토를 요청합니다. 원인 유형은 `labels.cause_type`과 같은 `filing`, `market`, `unknown`입니다.

조각이 없으면 답변 생성 모델을 호출하지 않고 `analysis="확인된 공시 근거 없음"`, `cause_type="unknown"`, `evidence_status="insufficient"`를 반환합니다. 이때 모델은 `null`입니다. 조각이 있으면 `evidence`에 본문 앞 400자, 출처, 점수, 실제 인용 여부를 담습니다.

## v2 적재

청킹 브랜치의 CSV를 별도 폴더에 꺼내고 먼저 검증을 실행합니다. 아래 명령은 저장소 루트에서 실행합니다.

```sh
mkdir -p /tmp/fine-rag-source
git archive origin/chunking/hm chunking_hm | tar -x -C /tmp/fine-rag-source
python -m backend.import_v2 --source-dir /tmp/fine-rag-source/chunking_hm
```

기본 실행은 CSV와 DB를 읽고 적재 예정 건수를 출력합니다. SQL은 `backend/sql/rag_v2.sql`에서 검토합니다. 원격 변경을 승인받은 뒤에만 같은 명령에 `--apply`를 붙여 실행합니다.

적재는 공시 5건, 문장 조각 1,645개, 표 조각 453개를 검증합니다. 같은 ID와 내용이 있으면 건너뛰고, 같은 ID의 내용이 다르면 중단합니다. 기존 공시와 v1 행을 유지하며, 스키마 변경과 추가 적재를 한 트랜잭션에서 실행합니다.

CSV의 시간대 없는 `accepted_et`은 미국 동부시간으로 해석해 시간대가 있는 값으로 적재합니다. 기존 DB의 `accepted_et` 타입이 다르면 적재와 검색을 중단합니다. 임베딩 차원, 정규화, 잡음 표시의 boolean 변환, 부모 공시 존재 여부도 검증합니다.

## 테스트

```sh
python -m pytest backend/tests -q
```

테스트는 메모리 DB와 모의 LLM을 사용합니다.

## 화면과 평가

Streamlit 화면, 평가 방법과 결과는 `eval/README.md`에 정리했습니다.

```sh
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py
```
