"""답변 생성 모델 비교: 같은 사건, 같은 검색 결과에 대해 모델만 바꿔서 브리핑을 만들고 수치로 비교한다.

실행 (FINE-backend 폴더, venv 켠 상태):
    python -m eval.compare_models ollama gemini:모델이름
    python -m eval.compare_models ollama gemini:모델이름 --limit 10     (앞 10건만)

대상: 정답 공시가 있는 36건 (dev_data/gold_events.csv). 검색은 모델과 무관하게 같으므로 차이는 생성 단계에서만 난다.
결과: eval/output/compare_rows.csv (사건별), eval/output/compare_summary.md (요약 표)
중간에 끊겨도 다시 실행하면 이미 끝난 (사건, 모델)은 건너뛴다.
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

from backend import rag_local

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "dev_data" / "gold_events.csv"
OUT_DIR = Path(__file__).resolve().parent / "output"
ROWS = OUT_DIR / "compare_rows.csv"
SUMMARY = OUT_DIR / "compare_summary.md"
FIELDS = ["event_id", "model", "seconds", "error", "parsed", "gold_in_top5", "cause_type", "n_points",
          "cited_gold", "cited_other", "num_total", "num_matched", "analysis"]


def run_one(event_id: str, gold_doc: str, provider: str, model: str | None) -> dict:
    row = dict.fromkeys(FIELDS, "")
    row.update(event_id=event_id, model=model or provider)
    started = time.time()
    result = None
    for attempt in range(3):  # Gemini 무료 한도(분당 호출 수)에 걸리면 잠깐 쉬고 다시 시도
        try:
            result = rag_local.run(event_id, provider, model)
            break
        except (Exception, SystemExit) as error:  # noqa: BLE001
            row["error"] = f"{type(error).__name__}: {str(error)[:150]}"
            if attempt < 2:
                time.sleep(40)
    row["seconds"] = round(time.time() - started, 1)
    if result is None:
        return row
    cited = [item for item in result["evidence"] if item["cited"]]
    check = result.get("number_check") or {"total": 0, "matched": 0}
    row.update(error="", parsed=int(bool(result.get("parsed", True))),
               gold_in_top5=int(any(item["doc_id"] == gold_doc for item in result["evidence"])),
               cause_type=result["cause_type"], n_points=len(re.findall(r"\[\d+\]\.", result["analysis"])),
               cited_gold=sum(item["doc_id"] == gold_doc for item in cited),
               cited_other=sum(item["doc_id"] != gold_doc for item in cited),
               num_total=check["total"], num_matched=check["matched"], analysis=result["analysis"].replace("\n", " "))
    return row


def summarize(rows: list[dict]) -> str:
    def num(row, key):
        return float(row[key] or 0)

    def pct(part, whole):
        return f"{part / whole:.0%} ({int(part)}/{int(whole)})" if whole else "-"

    models = sorted({row["model"] for row in rows})
    lines = ["| 항목 | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    table = {
        "실행 건수": lambda r: str(len(r)),
        "오류 (호출 실패)": lambda r: str(sum(bool(x["error"]) for x in r)),
        "출력 형식 지킴 (JSON 해석 성공)": lambda r: pct(sum(num(x, "parsed") for x in r), len(r)),
        "원인 유형 적중 (정답은 전부 filing)": lambda r: pct(sum(x["cause_type"] == "filing" for x in r), len(r)),
        "정답 공시 인용 (정답이 5위 안에 있던 사건 중)": lambda r: pct(
            sum(num(x, "cited_gold") > 0 for x in r if num(x, "gold_in_top5")), sum(num(x, "gold_in_top5") for x in r)),
        "정답 아닌 공시만 인용": lambda r: str(sum(num(x, "cited_gold") == 0 and num(x, "cited_other") > 0 for x in r)),
        "브리핑 문장 수 평균": lambda r: f"{sum(num(x, 'n_points') for x in r) / len(r):.2f}" if r else "-",
        "수치 일치 (브리핑 숫자 중 근거와 맞는 것)": lambda r: pct(
            sum(num(x, "num_matched") for x in r), sum(num(x, "num_total") for x in r)),
        "사건당 걸린 시간 (초, 중앙값)": lambda r: f"{sorted(num(x, 'seconds') for x in r)[len(r) // 2]:.0f}" if r else "-",
    }
    for label, fn in table.items():
        lines.append(f"| {label} | " + " | ".join(fn([r for r in rows if r["model"] == m]) for m in models) + " |")
    return "\n".join(lines)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    if limit is not None:
        args = [a for a in args if a != str(limit)]
    if not args:
        raise SystemExit("사용법: python -m eval.compare_models ollama gemini:모델이름 [--limit 10]")
    specs = [(a.split(":", 1) + [None])[:2] for a in args]
    with GOLD.open(encoding="utf-8-sig") as f:
        gold = list(csv.DictReader(f))[:limit]
    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    if ROWS.exists():
        with ROWS.open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if not r["error"]]
    done = {(r["event_id"], r["model"]) for r in rows}
    settings = rag_local.Settings.from_environment()
    for n, item in enumerate(gold, 1):
        for provider, model in specs:
            name = model or (settings.ollama_model if provider == "ollama" else settings.gemini_model)
            if (item["event_id"], name) in done:
                continue
            row = run_one(item["event_id"], item["cause_doc_id"], provider, name)
            rows.append(row)
            print(f"[{n}/{len(gold)}] {item['event_id']} | {row['model']} | {row['seconds']}초 | "
                  f"문장 {row['n_points']} | 정답 인용 {row['cited_gold']} | {row['error']}", flush=True)
            with ROWS.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    summary = summarize([r for r in rows if r["event_id"] in {g["event_id"] for g in gold}])
    SUMMARY.write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary + f"\n\n사건별 결과: {ROWS}\n요약: {SUMMARY}")


if __name__ == "__main__":
    main()
