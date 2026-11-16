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

Ollama를 실행하고 설치한 모델 태그를 `OLLAMA_MODEL`에 입력합니다. 다른 주소에서 실행 중이면 `OLLAMA_BASE_URL`을 맞춥니다. [Ollama API 문서](https://docs.ollama.com/api/generate)

Gemini를 쓸 때는 `python -m pip install -r backend/requirements-gemini.txt`를 실행하고 `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`을 설정합니다. 분석문 생성과 근거 검토는 설정한 제공자로 요청합니다. [Gemini API 문서](https://ai.google.dev/api/generate-content)

서버는 시작할 때 설정을 읽습니다. `backend/.env`를 수정한 뒤에는 서버를 다시 시작합니다.

```sh
python -m uvicorn backend.main:app --reload
```

## API 호출

```sh
curl -i http://127.0.0.1:8000/health
curl 'http://127.0.0.1:8000/events?ticker=AAPL&limit=10&offset=0'
curl -X POST http://127.0.0.1:8000/events/EVENT_ID/analyze
```

`/health`는 `SELECT 1`의 결과를 반환하며 DB에 연결할 수 없으면 서버 상태와 함께 HTTP 503을 반환합니다. `/events`는 계산을 마친 이벤트를 날짜 내림차순으로 반환합니다. `limit`의 기본값은 20이고 최댓값은 100입니다.

`EVENT_ID`에는 이벤트 목록의 `id`를 넣습니다. 분석은 이벤트 날짜까지 최근 주가 기록과 이후 주가 기록을 각각 최대 5개 사용합니다. 공시는 후보 ID 순서대로 실제 조회된 행에서 최대 5개를 사용하며 발췌는 공시당 1,000자로 제한합니다.

성공 응답은 이벤트(`event`), 분석문(`analysis`), 근거 상태(`evidence_status`), 공시의 ID·제목·원문 링크(`filings`), 모델(`model`)을 담습니다. 발췌가 없으면 공시 근거가 부족하다고 표시합니다.

이벤트가 없으면 HTTP 404를, 계산을 마치지 않았으면 HTTP 409를, 모델 호출이나 근거 검토가 실패하면 HTTP 502를 반환합니다.

## 테스트

```sh
python -m pytest backend/tests -q
```

테스트는 메모리 DB와 모의 LLM을 사용합니다.
