"""이전 설정(7일 검색 범위 + 검토 탈락 시 브리핑 차단)으로 돌린 RAG 결과에 이름표를 붙여 따로 보관한다.
실행: python -m eval.relabel      (여러 번 실행해도 됨)
"""
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "output" / "runs"
for folder in sorted(RUNS.glob("rag+*")):
    target = RUNS / folder.name.replace("rag+", "rag7d_gate+", 1)
    target.mkdir(exist_ok=True)
    moved = 0
    for path in folder.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("result") or {}).get("review") is not None or "review" in (record.get("result") or {}):
            continue                       # 새 설정으로 돌린 결과는 그대로 둠
        record["system"] = record["system"].replace("rag+", "rag7d_gate+", 1)
        (target / path.name).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        path.rename(path.with_suffix(".moved"))
        moved += 1
    print(f"{folder.name}: {moved}건을 {target.name} 로 옮김")
