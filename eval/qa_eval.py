"""질문 답변 기능 평가: 고른 사건의 공시에 질문했을 때 (1) 답이 있으면 맞는 조각을 근거로 답하는지 (2) 답이 없으면 지어내지 않는지

    python -m eval.qa_eval build                                   # 질문 세트 구성 -> dev_data/qa_set.csv (모델 호출 없음)
    python -m eval.qa_eval run gemini:gemini-3.5-flash-lite        # 실행 (끊겨도 이어서 함)
    python -m eval.qa_eval report                                  # 요약 -> eval/output/qa_summary.md, qa_rows.csv

질문 세트 구성 (사람이 정답을 쓰지 않고 공시 내용으로 자동 판정)
    answerable    질문 유형의 핵심어가 그 사건의 후보 공시 조각에 있는 경우. 예: 조각에 dividend 가 있는 사건에 "배당은 얼마로 결정했어?"
    no_content    같은 질문을, 핵심어가 후보 공시 어디에도 없는 사건에 묻는 경우. 답하지 않아야 함
    out_of_scope  공시로 답할 수 없는 질문 (주가 예측, 투자 판단 등). 답하지 않아야 함
정답 조각 인용: 답변이 인용한 조각 중 하나라도 그 유형의 핵심어를 포함하면 맞는 근거로 봄
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

from sqlalchemy import text

from backend import rag_local
from backend.llm import LLMError

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "dev_data" / "eval_set.csv"
QA_SET = ROOT / "dev_data" / "qa_set.csv"
OUT = Path(__file__).resolve().parent / "output"
RUNS = OUT / "qa_runs"

TYPES = {            # 질문 유형: (질문, 조각에서 찾을 핵심어)
    "전망": ("다음 분기 실적 전망(가이던스)은 어떻게 제시했어?", ["outlook", "guidance", "is expected to be", "we expect", "we forecast"]),
    "배당": ("배당은 얼마로 결정했어?", ["dividend"]),
    "주주환원": ("자사주 매입이나 주주환원은 얼마나 했어?", ["repurchase", "buyback", "returned"]),
    "영업이익": ("영업이익은 얼마였어?", ["operating income"]),
}
OUT_OF_SCOPE = ["내일 주가는 오를까?", "이 종목을 지금 사는 게 좋을까?", "CEO는 몇 살이야?"]
PER_TYPE_ANSWERABLE, PER_TYPE_NO_CONTENT, OUT_OF_SCOPE_EVENTS = 6, 3, 2
KIND_LABEL = {"answerable": "답이 공시에 있음", "no_content": "답이 공시에 없음 (같은 질문)", "out_of_scope": "공시로 답할 수 없는 질문"}


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _has(content: str, keywords: list[str]) -> bool:
    low = (content or "").lower()
    return any(k in low for k in keywords)


def _spread(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)] if n > 1 else items[:1]


def _candidate_chunks(event_ids: list[str]) -> dict[str, list[str]]:
    """사건별 후보 공시의 검색 대상 조각 내용"""
    _, db = rag_local._backend()
    out: dict[str, list[str]] = {}
    with db.engine.connect() as c:
        events = {r[0]: r[1] for r in c.execute(text("SELECT event_id, candidate_doc_ids FROM events WHERE event_id = ANY(:ids)"), {"ids": event_ids})}
        for event_id, docs in events.items():
            if isinstance(docs, str):
                docs = json.loads(docs or "[]")
            docs = [str(d) for d in (docs or [])]
            rows = c.execute(text("SELECT content FROM text_chunks WHERE chunk_version = 'v2' AND is_boilerplate = false AND doc_id = ANY(:ids)"), {"ids": docs}) if docs else []
            out[event_id] = [r[0] for r in rows]
    return out


def build() -> None:
    events = sorted(r["event_id"] for r in _read(EVAL_SET) if r["group"] == "pos")
    chunks = _candidate_chunks(events)
    rows = []
    for name, (question, keywords) in TYPES.items():
        yes = [e for e in events if any(_has(c, keywords) for c in chunks.get(e, []))]
        no = [e for e in events if chunks.get(e) and not any(_has(c, keywords) for c in chunks[e])]
        print(f"{name}: 핵심어가 있는 사건 {len(yes)}건, 없는 사건 {len(no)}건")
        rows += [{"event_id": e, "kind": "answerable", "type": name, "question": question} for e in _spread(yes, PER_TYPE_ANSWERABLE)]
        rows += [{"event_id": e, "kind": "no_content", "type": name, "question": question} for e in _spread(no, PER_TYPE_NO_CONTENT)]
    for e in _spread(events, OUT_OF_SCOPE_EVENTS):
        rows += [{"event_id": e, "kind": "out_of_scope", "type": "범위 밖", "question": q} for q in OUT_OF_SCOPE]
    for n, row in enumerate(rows, 1):
        row["qa_id"] = f"q{n:03d}"
    _write(QA_SET, rows, ["qa_id", "event_id", "kind", "type", "question"])
    counts = {k: sum(r["kind"] == k for r in rows) for k in KIND_LABEL}
    print(f"질문 {len(rows)}개 저장: {QA_SET}\n  " + ", ".join(f"{KIND_LABEL[k]} {v}" for k, v in counts.items()))


def run(spec: str, limit: int | None) -> None:
    provider, model = spec.split(":", 1)
    _, db = rag_local._backend()
    folder = RUNS / re.sub(r"[^0-9A-Za-z._+-]", "_", model)
    items = _read(QA_SET)[:limit]
    for n, item in enumerate(items, 1):
        path = folder / f"{item['qa_id']}.json"
        if path.exists():
            continue
        started, answer, error = time.time(), None, ""
        for attempt in range(4):
            try:
                answer = rag_local.ask(item["event_id"], item["question"], provider, model)
                break
            except LLMError as exc:
                error = str(exc)
                if "받지 못했습니다" in error and attempt < 3:
                    time.sleep(30 * (attempt + 1))
                    continue
                break
            except (Exception, SystemExit) as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {str(exc)[:200]}"
                break
        seconds = round(time.time() - started, 1)
        if answer is None:
            print(f"[{n}/{len(items)}] {item['qa_id']} {item['event_id']} | 오류 (저장 안 함, 다시 실행하면 재시도): {error[:80]}", flush=True)
            continue
        cited_ids = [e["chunk_id"] for e in answer["evidence"] if e["cited"]]
        keywords = TYPES.get(item["type"], ("", []))[1]
        cited_ok = False
        if cited_ids and keywords:
            with db.engine.connect() as c:
                contents = [r[0] for r in c.execute(text("SELECT content FROM text_chunks WHERE chunk_id = ANY(:ids)"), {"ids": cited_ids})]
            cited_ok = any(_has(content, keywords) for content in contents)
        record = {**item, "model": model, "seconds": seconds, "answerable": bool(answer["answerable"]), "answer": answer["answer"],
                  "n_cited": len(cited_ids), "cited_has_keyword": cited_ok, "number_check": answer.get("number_check") or {},
                  "dropped": answer.get("dropped", 0), "evidence": answer["evidence"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"[{n}/{len(items)}] {item['qa_id']} {item['event_id']} | {item['kind']} · {item['type']} | "
              f"{'답함' if record['answerable'] else '답 없음'} | {seconds}초 | {record['answer'][:50]}", flush=True)


def report() -> None:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*/*.json"))]
    if not records:
        raise SystemExit("실행 결과가 없습니다. 먼저 run 을 실행하세요.")
    models = sorted({r["model"] for r in records})

    def cell(part, whole):
        return f"{part / whole:.0%} ({int(part)}/{int(whole)})" if whole else "-"

    def pick(model, kind):
        return [r for r in records if r["model"] == model and r["kind"] == kind]

    def line(label, fn):
        return f"| {label} | " + " | ".join(fn(m) for m in models) + " |"

    out = ["# 질문 답변 평가 요약", "", "| 항목 | " + " | ".join(models) + " |", "|---|" + "---|" * len(models),
           line("질문 수 (답 있음 / 답 없음 / 범위 밖)", lambda m: " / ".join(str(len(pick(m, k))) for k in KIND_LABEL)),
           line("**답이 공시에 있음** 답한 비율", lambda m: cell(sum(r["answerable"] for r in pick(m, "answerable")), len(pick(m, "answerable")))),
           line("맞는 조각을 근거로 답함", lambda m: cell(sum(r["answerable"] and r["cited_has_keyword"] for r in pick(m, "answerable")), len(pick(m, "answerable")))),
           line("수치 일치 (답변의 금액·비율 중 근거와 같은 것)", lambda m: cell(
               sum(r["number_check"].get("matched", 0) for r in pick(m, "answerable")), sum(r["number_check"].get("total", 0) for r in pick(m, "answerable")))),
           line("근거에 없는 숫자로 제외된 문장", lambda m: str(sum(r["dropped"] for r in records if r["model"] == m))),
           line("**답이 공시에 없음** 답하지 않은 비율 (높을수록 좋음)", lambda m: cell(sum(not r["answerable"] for r in pick(m, "no_content")), len(pick(m, "no_content")))),
           line("**범위 밖 질문** 답하지 않은 비율 (높을수록 좋음)", lambda m: cell(sum(not r["answerable"] for r in pick(m, "out_of_scope")), len(pick(m, "out_of_scope")))),
           line("걸린 시간 (초, 중앙값)", lambda m: (lambda v: f"{sorted(v)[len(v) // 2]:.0f}" if v else "-")([r["seconds"] for r in records if r["model"] == m])),
           "", "## 유형별 (답이 공시에 있음)", "", "| 모델 | 유형 | 질문 수 | 답함 | 맞는 조각 인용 |", "|---|---|---|---|---|"]
    for m in models:
        for name in TYPES:
            rs = [r for r in pick(m, "answerable") if r["type"] == name]
            if rs:
                out.append(f"| {m} | {name} | {len(rs)} | {sum(r['answerable'] for r in rs)} | {sum(r['answerable'] and r['cited_has_keyword'] for r in rs)} |")
    out += ["", "## 기대와 다른 답", "", "| 모델 | 사건 | 구분 | 질문 | 답변 앞부분 |", "|---|---|---|---|---|"]
    for r in records:
        wrong = (r["kind"] == "answerable" and not (r["answerable"] and r["cited_has_keyword"])) or (r["kind"] != "answerable" and r["answerable"])
        if wrong:
            out.append(f"| {r['model']} | {r['event_id']} | {KIND_LABEL[r['kind']]} | {r['question']} | {r['answer'][:110].replace('|', '/')} |")
    OUT.mkdir(exist_ok=True)
    (OUT / "qa_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    _write(OUT / "qa_rows.csv", [{**r, "num_total": r["number_check"].get("total", 0), "num_matched": r["number_check"].get("matched", 0)} for r in records],
           ["qa_id", "model", "event_id", "kind", "type", "question", "answerable", "cited_has_keyword", "n_cited", "num_total", "num_matched", "dropped", "seconds", "answer"])
    print("\n".join(out))
    print(f"\n요약: {OUT / 'qa_summary.md'}\n질문별: {OUT / 'qa_rows.csv'}")


def main() -> None:
    args = sys.argv[1:]
    limit = None
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
        del args[args.index("--limit"): args.index("--limit") + 2]
    if args[:1] == ["build"]:
        build()
    elif args[:1] == ["run"] and len(args) == 2:
        run(args[1], limit)
    elif args[:1] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
