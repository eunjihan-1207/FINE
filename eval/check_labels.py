"""DB에 정답(labels) 표가 있는지, 어떤 칸과 값이 있는지 확인 (읽기만 함)
실행: python -m eval.check_labels
"""
from sqlalchemy import text

from backend.config import Settings
from backend.db import Database

db = Database.from_url(Settings.from_environment())
with db.engine.connect() as c:
    tables = [r[0] for r in c.execute(text("select table_name from information_schema.tables where table_schema='public' order by 1"))]
    print("표 목록:", tables)
    for name in [t for t in tables if "label" in t]:
        cols = [r[0] for r in c.execute(text("select column_name from information_schema.columns where table_schema='public' and table_name=:t order by ordinal_position"), {"t": name})]
        print(f"\n[{name}] 칸:", cols)
        print("행 수:", c.execute(text(f'select count(*) from "{name}"')).scalar())
        if "cause_type" in cols:
            doc = "count(cause_doc_id)" if "cause_doc_id" in cols else "0"
            for r in c.execute(text(f'select cause_type, count(*), {doc} from "{name}" group by 1 order by 2 desc')):
                print("  원인 유형", r[0], "| 건수", r[1], "| 정답 공시 있음", r[2])
        for r in c.execute(text(f'select * from "{name}" limit 3')).mappings():
            print("  예:", {k: (str(v)[:60]) for k, v in r.items()})
