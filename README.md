# FINE

미국 증권거래위원회(SEC)의 기관 보유 내역(13F), 주요 사건 공시(8-K), 이벤트 전후 주가를 바탕으로 **포트폴리오의 주가 급변 사건을 공시 근거와 함께 설명하는 프로젝트**입니다.

종목과 날짜를 선택하면 수익률과 포트폴리오 기여도를 확인하고, 관련 공시를 검색한 브리핑을 읽을 수 있습니다. 공시에서 근거를 찾지 못하면 공시를 원인으로 제시하지 않고 수익률 비교 등 확인된 수치만 안내합니다. 주가 변동의 인과관계를 확정하거나 투자 판단을 제공하는 도구는 아닙니다.

## 주요 기능

- 사건을 선택하면 보유 비중, 기여도, 당일 수익률과 시장 대비 초과 수익률을 표시합니다.
- 종목과 시장 지표인 IVV의 주가를 차트에서 비교합니다.
- 공시에서 관련 문장 조각을 찾는 RAG와 공시 앞부분을 사용하는 기존 방식인 baseline으로 브리핑을 생성합니다. RAG는 검색한 근거를 모델에 제공해 답변을 만드는 방식입니다.
- 분석문에 공시 인용을 붙이고, 사용한 발췌와 SEC 원문 링크를 표시합니다.
- 선택한 사건의 공시에 질문하면 관련 근거를 찾아 답하고, 근거가 없으면 답변을 보류합니다.

## 분석 흐름

화면의 RAG 브리핑은 다음 순서로 생성합니다. 보유 비중, 수익률과 기여도는 이미 계산된 `events` 값을 사용합니다.

```mermaid
flowchart LR
    A[사건 선택] --> B[bge-m3 질문 임베딩]
    B --> C[관련 공시 조각 검색]
    C --> D{후보 공시 근거가 있는가?}
    D -->|있음| E[브리핑 작성 · 수치 대조 · 근거 검토]
    D -->|없음| F[공시 원인 제시 보류]
    E --> G[분석문 · 인용 · 검토 결과 표시]
```

질문 임베딩은 검색 질문을 1,024차원의 숫자 벡터로 바꾼 값입니다. 로컬 모델 실행 도구인 Ollama의 `bge-m3`로 생성하고, Supabase PostgreSQL의 벡터 검색 확장인 pgvector로 유사한 문장을 검색합니다. 같은 종목의 공시 중 사건 당일 뉴욕시간 09:30 이전, 7일 전 뉴욕시간 00:00 이후의 조각 30개를 검색한 뒤 `candidate_doc_ids`에 속한 조각만 최대 5개 사용합니다.

화면은 공통 백엔드 함수를 직접 호출하며 FastAPI 서버를 따로 실행하지 않아도 됩니다. 화면과 명령행의 RAG 브리핑에는 LangGraph 흐름을 사용합니다. 출력 형식 오류, 수치 불일치, 한국어가 아닌 문장 또는 검토 실패가 있으면 사건당 최대 한 번 다시 작성합니다. 마지막 작성에서도 근거와 맞지 않는 수치가 든 문장은 제외하며, 최종 검토 결과와 사유는 화면에 표시합니다. HTTP API의 RAG는 별도의 `analysis.analyze_rag` 경로를 사용하므로 이 재작성 흐름과 구분됩니다.

## 평가 결과와 한계

저장된 평가에서는 같은 사건과 같은 모델로 baseline과 RAG를 비교했습니다. 본 평가는 76건이며, 이 중 정답 공시가 있는 사건은 36건입니다. 아래는 `gemini-3.5-flash-lite`의 결과입니다.

| 항목 | baseline | RAG |
|---|---|---|
| 브리핑당 공시 수치 수의 평균 | 0.31 | 3.83 |
| 인용 근거와 일치한 금액·비율 | 비교값 없음 | 145/145 |

평균은 정답 공시가 있는 사건 중 응답이 나온 baseline 35건과 RAG 36건을 대상으로 계산했습니다. **145/145는 인용한 금액·비율의 일치 결과이며, 주가 변동 원인을 100% 맞혔다는 뜻은 아닙니다.** 본 평가 수치는 LangGraph 재작성 흐름을 추가하기 전 결과입니다.

질문 답변 평가 42문항에서는 답하지 않아야 할 질문 18건을 모두 보류했고, 답한 문장의 금액·비율은 35/35가 근거와 일치했습니다. 다만 자동 기준으로 답이 있다고 분류한 질문 24건 중 실제 답한 것은 12건입니다. 수치가 같아도 질문의 기간과 어긋나는 답이나 번역 오류가 남을 수 있습니다.

평가의 `labels`는 자동 생성된 초안이며 사람이 확정한 정답이 아닙니다. 후보 공시 제한과 평가 기준이 연결되어 있어 검색 적중률이나 원인 유형 적중률만으로 성능을 판단하기 어렵습니다. `labels`는 평가에만 사용하며 분석 프롬프트에는 넣지 않습니다. 평가 방법, 모델별 비교와 문장 검토의 한계는 [평가 문서](eval/README.md)에 정리했습니다.

현재 검색 대상은 문장 조각입니다. 표 조각은 적재되어 있지만 검색에는 사용하지 않습니다. 뉴스 검색, 키워드 검색 결합, 검색 결과를 다시 정렬하는 reranker, 날짜별 포트폴리오 화면은 아직 구현하지 않았습니다.

## 로컬 실행

Python 3.11 이상, 프로젝트 데이터가 있는 Supabase DB, Ollama와 `bge-m3`가 필요합니다. 답변 생성에는 Ollama 모델 또는 Gemini API를 선택합니다. Gemini로 답변을 생성해도 질문 임베딩에는 로컬 `bge-m3`를 사용합니다. 저장소를 내려받는 것만으로 원격 DB 접근 권한이나 모델이 제공되지는 않습니다.

저장소 루트에서 가상 환경을 만들고 설정 파일을 복사합니다. 아래 명령은 macOS와 Linux 기준입니다. 이미 설정 파일이 있으면 덮어쓰지 않습니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r frontend/requirements.txt
cp -n backend/.env.example backend/.env
```

`backend/.env`에 아래 항목을 설정합니다. 예시 파일에는 가짜 연결 정보만 있으며, 실제 `.env`는 Git 추적에서 제외됩니다. 셸의 환경변수는 파일보다 우선합니다.

| 항목 | 설정 내용 |
|---|---|
| `DATABASE_URL` | Supabase의 **Connect → Session pooler** 연결 문자열을 입력합니다. |
| `DATABASE_SCHEMA` | 사용할 DB 스키마를 지정합니다. 기본값은 `public`입니다. |
| `DATABASE_COLUMNS` | 예시의 매핑을 실제 `events`, `prices`, `filings` 열 이름과 맞춥니다. |
| `OLLAMA_BASE_URL` | Ollama 주소를 지정합니다. 기본값은 `http://127.0.0.1:11434`입니다. |
| `LLM_PROVIDER` | `ollama` 또는 `gemini`를 지정합니다. 기본값은 `ollama`입니다. |
| `OLLAMA_MODEL` | Ollama로 답변을 생성할 모델을 지정합니다. 기본값은 `qwen2.5:7b`입니다. |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini를 사용할 때 키와 모델 이름을 설정합니다. |

`DATABASE_COLUMNS`는 기본 조회 열의 매핑입니다. 화면의 종목 목록에는 DB의 `search_path`에서 찾을 수 있는 `events` 테이블과 `ticker`, `event_status` 열이 필요합니다. RAG 검색도 `filings.doc_id`, `filings.ticker`, `filings.accepted_et`과 `text_chunks`의 고정 열 이름을 사용합니다. 스키마나 열 이름을 바꾸는 경우 이 조회 조건도 함께 확인해야 합니다.

DB 연결 문자열의 비밀번호에 URL 예약 문자가 있으면 퍼센트 인코딩합니다. DB 접근 정보는 프로젝트 관리자에게 별도로 받아 로컬 파일에 입력합니다. [Supabase 연결 안내](https://supabase.com/docs/guides/database/connecting-to-postgres)

Supabase SQL Editor에서 다음 읽기 전용 쿼리로 열 이름과 자료형을 확인할 수 있습니다. `public` 이외의 스키마를 쓰면 쿼리의 스키마 이름도 맞춥니다.

```sql
SELECT table_name, column_name, data_type, udt_name
FROM information_schema.columns
WHERE table_schema = 'public'
  AND table_name IN ('events', 'prices', 'filings')
ORDER BY table_name, ordinal_position;
```

`events.event_status`와 `events.candidate_doc_ids`는 그 이름으로 조회합니다. 이벤트 및 공시 ID는 문자열, 정수, UUID를 지원하고 `candidate_doc_ids`는 배열이나 배열을 담은 JSON 텍스트를 받습니다. 날짜는 PostgreSQL의 날짜 또는 타임스탬프 열을 지정합니다. 공시 발췌에 쓸 텍스트 열이 있으면 `DATABASE_COLUMNS`의 `filings`에 `excerpt` 키로 열 이름을 추가합니다.

Ollama를 설치한 뒤 실행하고, 별도 터미널에서 질문 임베딩 모델을 내려받습니다. 이미 Ollama 앱이나 서버가 실행 중이면 `ollama serve`를 다시 실행할 필요가 없습니다.

```sh
ollama serve
```

```sh
ollama pull bge-m3
```

Ollama로 답변도 생성하려면 `ollama pull qwen2.5:7b`를 실행합니다. 다른 모델을 사용할 때는 설치한 이름을 `OLLAMA_MODEL`에 설정합니다.

Gemini를 사용할 때는 추가 의존성을 설치하고 `.env`에 `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`을 설정합니다. 분석과 근거 검토는 선택한 제공자로 요청하며, Ollama 오류 시 Gemini로 자동 전환하지 않습니다.

```sh
python -m pip install -r backend/requirements-gemini.txt
```

화면을 실행하고 브라우저에서 `http://127.0.0.1:8501`을 엽니다.

```sh
python -m streamlit run frontend/app.py
```

왼쪽에서 종목과 사건 날짜를 고르고 **브리핑 모델**을 선택한 뒤 **브리핑 생성 (조각 검색)**을 누릅니다. 화면의 최초 선택은 Ollama이므로 Gemini를 쓰려면 **Gemini (API)**를 직접 선택합니다. **기존 방식으로 생성** 버튼으로 baseline을 실행할 수 있고, 아래 질문창에서 해당 공시의 실적·전망 등에 질문할 수 있습니다.

`.env`를 수정하면 실행 중인 화면과 API 서버를 다시 시작합니다. 이전 버전의 화면을 켜 둔 상태에서 코드를 업데이트했다면 Streamlit 서버를 재시작하고 화면을 새로 엽니다.

## HTTP API

화면과 별도로 FastAPI를 실행할 수 있습니다. API만 사용할 때는 `backend/requirements.txt`로 의존성을 설치할 수 있으며, RAG 분석에는 앞서 설명한 DB와 임베딩 모델이 필요합니다.

```sh
python -m uvicorn backend.main:app --reload
```

| 요청 | 동작 |
|---|---|
| `GET /health` | 서버 상태와 `SELECT 1`로 확인한 DB 연결 상태를 반환합니다. LLM은 호출하지 않습니다. |
| `GET /events` | 계산이 끝난 사건을 날짜 내림차순으로 반환하고 종목과 페이지 크기를 지정할 수 있습니다. |
| `POST /events/{event_id}/analyze` | `mode=rag` 또는 `mode=baseline`으로 분석합니다. 기본값은 `rag`입니다. |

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

조각이 없으면 답변 생성 모델을 호출하지 않고 `evidence_status="insufficient"`, `model=null`로 응답합니다. `cause_type`은 보통 `unknown`이며, 종목과 시장 수익률의 방향이 같고 초과 수익률의 절댓값이 종목 수익률 절댓값의 절반보다 작으면 `market`으로 분류합니다. 이는 이벤트 수치를 비교한 규칙이며 인과관계를 검증한 결과는 아닙니다. 검색 질문의 임베딩은 이 경우에도 실행합니다.

조각이 있으면 `evidence`에 본문 앞 400자, 출처, 점수와 실제 인용 여부를 담습니다. 원인 유형은 `filing`, `market`, `unknown`입니다.

## 코드 구성

| 경로 | 역할 |
|---|---|
| [`frontend/app.py`](frontend/app.py) | Streamlit 화면과 공시 질문 기능을 제공합니다. |
| [`backend/main.py`](backend/main.py) | 세 가지 HTTP API를 제공합니다. |
| [`backend/db.py`](backend/db.py) | 사건·주가·공시 조회와 pgvector 검색을 담당합니다. |
| [`backend/llm.py`](backend/llm.py) | Ollama·Gemini 호출과 `bge-m3` 임베딩을 담당합니다. |
| [`backend/rag.py`](backend/rag.py), [`backend/graph.py`](backend/graph.py) | 프롬프트, 응답 정리, 수치 대조와 LangGraph 흐름을 정의합니다. |
| [`backend/rag_local.py`](backend/rag_local.py) | 화면과 평가가 공통으로 사용하는 실행 함수를 제공합니다. |
| [`backend/tests/`](backend/tests/) | DB·모델을 대체한 자동 테스트를 포함합니다. |
| [`eval/README.md`](eval/README.md) | 평가 방법, 실험 결과와 한계를 설명합니다. |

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

테스트 도구를 설치한 뒤 저장소 루트에서 실행합니다.

```sh
python -m pip install pytest
python -m pytest backend/tests -q
```

테스트는 메모리 DB와 모의 응답을 사용하므로 실제 Supabase나 Gemini를 호출하지 않습니다. Streamlit·LangGraph 또는 Gemini SDK가 없으면 해당 선택 의존성의 테스트는 건너뜁니다. 실제 모델을 사용하는 평가 실행 방법은 [평가 문서](eval/README.md)에 별도로 정리했습니다.
