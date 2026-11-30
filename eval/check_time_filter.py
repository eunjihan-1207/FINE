"""시점 차단 확인: 급변일 개장(09:30 ET) 이후에 접수된 공시가 검색에 들어오지 않는지 센다 (모델 호출 없음)

    python -m eval.check_time_filter

평가 대상 76건마다 같은 종목의 검색 대상 조각을 두 가지로 센다.
    차단 있음: 급변일 개장 전 7일 ~ 개장 직전 (실제 검색 조건)
    차단 없음: 급변일 개장 전 7일 ~ 개장 후 7일 (분석일 이후 자료까지 포함한 경우)
둘의 차이가 '차단하지 않았다면 섞여 들어왔을 미래 조각'이다.
"""
import csv
from pathlib import Path

from sqlalchemy import text

from backend import rag_local

EVAL_SET = Path(__file__).resolve().parents[1] / "dev_data" / "eval_set.csv"
SQL = text("""
    SELECT e.event_id,
           count(*) FILTER (WHERE f.accepted_et <  (CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York') AS before_open,
           count(*) FILTER (WHERE f.accepted_et >= (CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York') AS after_open,
           count(DISTINCT f.doc_id) FILTER (WHERE f.accepted_et >= (CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York') AS docs_after,
           min(f.accepted_et) FILTER (WHERE f.accepted_et >= (CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York') AS first_after
    FROM events e
    JOIN filings f ON f.ticker = e.ticker
    JOIN text_chunks c ON c.doc_id = f.doc_id AND c.chunk_version = 'v2' AND c.is_boilerplate = false
    WHERE e.event_id = ANY(:ids)
      AND f.accepted_et >= (CAST(e.reaction_date AS date) - interval '7 days') AT TIME ZONE 'America/New_York'
      AND f.accepted_et <  (CAST(e.reaction_date AS date) + interval '8 days') AT TIME ZONE 'America/New_York'
    GROUP BY e.event_id ORDER BY e.event_id
""")

with EVAL_SET.open(encoding="utf-8-sig") as f:
    ids = [r["event_id"] for r in csv.DictReader(f)]
_, db = rag_local._backend()
with db.engine.connect() as c:
    rows = [dict(r) for r in c.execute(SQL, {"ids": ids}).mappings()]
future = [r for r in rows if r["after_open"]]
print(f"평가 대상 {len(ids)}건 중 급변일 전후 7일 안에 같은 종목 공시 조각이 있는 사건: {len(rows)}건")
print(f"급변일 개장 이후 7일 안에 접수된 공시가 있는 사건: {len(future)}건 (공시 {sum(r['docs_after'] for r in future)}개, 조각 {sum(r['after_open'] for r in future)}개)")
print(f"차단 있음(실제 검색 조건)으로 검색 대상이 되는 조각: {sum(r['before_open'] for r in rows)}개")
print(f"차단 없음이면 추가로 섞이는 미래 조각: {sum(r['after_open'] for r in rows)}개 → 실제 검색에는 0개 포함")
print("\n예시 (급변일 이후 공시가 있는 사건 앞 8건)")
for r in future[:8]:
    print(f"  {r['event_id']} | 개장 전 조각 {r['before_open']}개 | 개장 후 조각 {r['after_open']}개 (공시 {r['docs_after']}개, 가장 이른 접수 {str(r['first_after'])[:16]})")
