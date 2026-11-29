"""사람 확인: 문장을 하나씩 보여 주고 1, 2, 3 을 입력받아 eval/output/human_check.csv 에 저장한다.
실행: python -m eval.human_check       (중간에 q 로 나가도 저장됨. 다시 실행하면 안 한 것부터 이어서 함)
"""
import csv
import textwrap
from pathlib import Path

PATH = Path(__file__).resolve().parent / "output" / "human_check.csv"
with PATH.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))


def save() -> None:
    with PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


print("기준  1 = 문장의 내용(누가, 무엇을, 숫자, 기간)이 근거에 다 있고 뜻이 같음")
print("      2 = 일부만 있거나, 근거보다 세게 표현했거나, 근거에 없는 말이 섞임")
print("      3 = 근거에 없거나 근거와 다름 (잘못 옮긴 번역, 다른 숫자)")
print("      q = 저장하고 나가기,  b = 바로 앞 문장 다시\n")
i = next((n for n, r in enumerate(rows) if r["사람 판정"].strip() not in ("1", "2", "3")), len(rows))
while i < len(rows):
    row = rows[i]
    evidence = row["근거"].split("[인용한 공시 조각]")[-1].strip()
    print("=" * 90)
    print(f"[{i + 1}/{len(rows)}] {row['id'].split('|')[0]}")
    print("\n--- 근거 (공시 원문 조각) ---")
    for line in evidence.splitlines():
        print(textwrap.fill(line, 100) if line.strip() else "")
    print("\n--- 브리핑 문장 ---")
    print(textwrap.fill(row["문장"], 100))
    answer = input("\n판정 (1 / 2 / 3 / q / b): ").strip().lower()
    if answer == "q":
        break
    if answer == "b":
        i = max(0, i - 1)
        continue
    if answer not in ("1", "2", "3"):
        print("1, 2, 3 중 하나를 입력하세요.")
        continue
    row["사람 판정"] = answer
    save()
    i += 1
save()
done = sum(r["사람 판정"].strip() in ("1", "2", "3") for r in rows)
print(f"\n저장됨: {done}/{len(rows)}개 완료. 다 했으면 python -m eval.run_eval report")
