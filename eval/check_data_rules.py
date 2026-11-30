"""사건·정답 데이터가 어떤 규칙으로 만들어졌는지 DB에서 확인 (읽기만 함, 모델 호출 없음)
    python -m eval.check_data_rules
"""
from sqlalchemy import text

from backend import rag_local

_, db = rag_local._backend()
Q = {
    "사건 수와 기간": "SELECT count(*), min(reaction_date), max(reaction_date), count(DISTINCT ticker) FROM events",
    "사건 상태": "SELECT event_status, count(*) FROM events GROUP BY 1 ORDER BY 2 DESC",
    "급변 기준(shock_rule)": "SELECT shock_rule, shock, count(*), round(min(abs(abn_ret))::numeric, 4), round(max(abs(abn_ret))::numeric, 4) FROM events GROUP BY 1, 2 ORDER BY 3 DESC",
    "분기별 사건 수": "SELECT quarter, count(*) FROM events GROUP BY 1 ORDER BY 1",
    "종목별 사건 수": "SELECT ticker, count(*) FROM events GROUP BY 1 ORDER BY 2 DESC",
    "정답 수": "SELECT count(*) FROM labels",
    "정답 유형과 메모": "SELECT cause_type, note, count(*) FROM labels GROUP BY 1, 2 ORDER BY 3 DESC",
    "정답 생성 방식과 검수 상태": "SELECT label_method, review_status, count(*) FROM labels GROUP BY 1, 2",
    "dev/test 기간": "SELECT l.split, count(*), min(e.reaction_date), max(e.reaction_date) FROM labels l JOIN events e USING (event_id) GROUP BY 1 ORDER BY 3",
    "정답이 없는 사건": "SELECT e.event_status, e.shock, count(*) FROM events e LEFT JOIN labels l USING (event_id) WHERE l.event_id IS NULL GROUP BY 1, 2",
    "공시 수와 기간": "SELECT count(*), min(accepted_et), max(accepted_et), count(DISTINCT ticker) FROM filings",
    "공시 종목별 수": "SELECT ticker, count(*) FROM filings GROUP BY 1 ORDER BY 2 DESC",
    "후보 공시 규칙 확인 (후보 공시의 반응일이 사건 날짜와 같은 비율)": """
        SELECT count(*) AS 후보_연결_수, count(*) FILTER (WHERE f.reaction_date = e.reaction_date AND f.ticker = e.ticker) AS 같은_종목_같은_반응일
        FROM events e CROSS JOIN LATERAL jsonb_array_elements_text(e.candidate_doc_ids::jsonb) AS d(doc_id) JOIN filings f ON f.doc_id = d.doc_id""",
    "같은 종목·같은 반응일 공시인데 후보에 없는 경우": """
        SELECT count(*) FROM events e JOIN filings f ON f.ticker = e.ticker AND f.reaction_date = e.reaction_date
        WHERE NOT (e.candidate_doc_ids::jsonb ? f.doc_id)""",
    "보유 내역(13F) 분기": "SELECT quarter, min(period), min(filed), count(*), round(sum(value_usd) / 1e9, 2) FROM holdings GROUP BY 1 ORDER BY 1",
}
with db.engine.connect() as c:
    for title, sql in Q.items():
        print(f"\n[{title}]")
        try:
            for row in c.execute(text(sql)):
                print("  ", " | ".join(str(v) for v in row))
        except Exception as error:  # noqa: BLE001
            print("   (조회 실패)", str(error).splitlines()[0][:160])
            c.rollback()
