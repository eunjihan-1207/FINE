"""평가 결과가 왜 그렇게 나왔는지 확인하는 진단 (읽기만 함)

    python -m eval.diagnose window                 # 사건별 후보 공시(candidate_doc_ids)와 7일 검색 범위 비교. 모델 호출 없음
    python -m eval.diagnose review gemini gemini-3.5-flash-lite 2026-08-27:NVDA 2026-01-13:JPM
                                                   # 검토 단계에서 탈락한 사건의 초안과 검토 답변을 그대로 출력 (사건당 2회 호출)
"""
import csv
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

from sqlalchemy import text

from backend import rag, rag_local
from backend.analysis import analyze_rag
from backend.llm import LLMError, embed, generate

EVAL_SET = Path(__file__).resolve().parents[1] / "dev_data" / "eval_set.csv"


def window() -> None:
    with EVAL_SET.open(encoding="utf-8-sig") as f:
        items = {r["event_id"]: r for r in csv.DictReader(f)}
    _, db = rag_local._backend()
    with db.engine.connect() as c:
        events = {r["event_id"]: r["candidate_doc_ids"] for r in c.execute(
            text("SELECT event_id, candidate_doc_ids FROM events WHERE event_id = ANY(:ids)"), {"ids": list(items)}).mappings()}
        docs = [dict(r) for r in c.execute(text("""
            SELECT e.event_id, f.doc_id,
                   extract(epoch FROM ((CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York' - f.accepted_et)) / 86400.0 AS gap_days
            FROM events e JOIN filings f ON f.ticker = e.ticker
            WHERE e.event_id = ANY(:ids)
              AND f.accepted_et <  (CAST(e.reaction_date AS date) + time '09:30') AT TIME ZONE 'America/New_York'
              AND f.accepted_et >= (CAST(e.reaction_date AS date) - interval '7 days') AT TIME ZONE 'America/New_York'
              AND EXISTS (SELECT 1 FROM text_chunks c WHERE c.doc_id = f.doc_id AND c.chunk_version = 'v2' AND c.is_boilerplate = false)
        """), {"ids": list(items)}).mappings()]
    for event_id, value in events.items():
        if isinstance(value, str):
            value = json.loads(value or "[]")
        events[event_id] = [str(v) for v in (value or [])]
    for group in ("pos", "hard_neg", "easy_neg"):
        ids = [i for i, r in items.items() if r["group"] == group]
        mine = [d for d in docs if d["event_id"] in ids]
        inside = [d for d in mine if d["doc_id"] in events.get(d["event_id"], [])]
        outside = [d for d in mine if d["doc_id"] not in events.get(d["event_id"], [])]
        gold_ok = sum(items[i]["cause_doc_id"] in events.get(i, []) for i in ids) if group == "pos" else None
        print(f"\n[{group}] 사건 {len(ids)}건")
        print(f"  후보 공시(candidate_doc_ids)가 있는 사건: {sum(bool(events.get(i)) for i in ids)}건")
        if gold_ok is not None:
            print(f"  정답 공시가 후보 공시 안에 있는 사건: {gold_ok}건")
        print(f"  7일 검색 범위에 들어오는 공시: {len(mine)}개 (후보 공시와 같은 것 {len(inside)}개, 후보에 없는 것 {len(outside)}개)")
        for name, rows in (("후보와 같은 공시", inside), ("후보에 없는 공시", outside)):
            if rows:
                gaps = sorted(float(d["gap_days"]) for d in rows)
                buckets = [sum(g < 1 for g in gaps), sum(1 <= g < 3 for g in gaps), sum(g >= 3 for g in gaps)]
                print(f"    {name}: 급변일 개장까지 1일 미만 {buckets[0]}개, 1~3일 {buckets[1]}개, 3~7일 {buckets[2]}개")


def review(provider: str, model: str, event_ids: list[str]) -> None:
    settings, db = rag_local._backend()
    settings = replace(settings, llm_provider=provider, **{"gemini_model" if provider == "gemini" else "ollama_model": model})
    for event_id in event_ids:
        event = db.event(event_id)
        event.pop("candidate_doc_ids")
        prices = db.prices(event["ticker"], event["date"])
        chunks = db.search_chunks(event["ticker"], event["date"], embed(rag.build_query(event), settings=settings), rag.TOP_K)
        log = []

        def traced(prompt, **kwargs):
            out = generate(settings, prompt, **kwargs)
            log.append(out.text)
            return out

        print(f"\n================ {event_id} (조각 {len(chunks)}개)")
        try:
            result = analyze_rag(event, prices, chunks, [], traced, rag)
            print("결과: 통과 |", result["cause_type"], "|", result["analysis"][:300])
        except LLMError as error:
            print("결과: 탈락 |", error)
        for n, out in enumerate(log, 1):
            print(f"--- 모델 답변 {n} ({'초안' if n < len(log) or len(log) == 1 else '검토'}) ---\n{out[:1200]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["window"]:
        window()
    elif sys.argv[1:2] == ["review"] and len(sys.argv) >= 5:
        review(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        raise SystemExit(__doc__)
