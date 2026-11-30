"""Validate a chunking_hm snapshot. Remote writes require an explicit --apply."""

import argparse
import csv
import json
import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from psycopg import Error as PsycopgError
from sqlalchemy import bindparam, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from backend.config import Settings
from backend.db import Database, DatabaseConfigurationError, DatabaseSchemaError, chunk_storage
from backend.vectors import checked_vector

ADDITIONAL_FILINGS = {
    "0001628280-26-001902", "0000059478-26-000043", "0000059478-26-000048",
    "0000059478-26-000077", "0001628280-26-064366",
}
JSON_FIELDS = {"tickers", "items", "category", "tables", "attachments",
               "periods", "column_headers", "row_data"}
INTEGER_FIELDS = {"chunk_index", "part_index"}
COUNTS = {"filings": 93, "text_chunks": 1645, "table_chunks": 453}
FILES = {
    "filings": "data/filings.csv",
    "text_chunks": "output/text_chunks_v2.csv",
    "table_chunks": "output/table_chunks_v2.csv",
}


def convert_row(row: dict[str, str], *, chunks: bool) -> dict:
    if chunks and not {"chunk_id", "doc_id", "document_key", "content", "source_url",
                       "embedding", "embedding_model", "chunk_version",
                       "is_boilerplate", "boilerplate_reason"} <= row.keys():
        raise ValueError("조각 CSV에 필수 컬럼이 빠져 있습니다.")
    result = {}
    for field, value in row.items():
        if field is None or value is None:
            raise ValueError("CSV 열 개수가 맞지 않습니다.")
        if field == "embedding":
            result[field] = checked_vector(json.loads(value), unit_length=True)
        elif field == "is_boilerplate":
            if value not in ("true", "false"):
                raise ValueError("is_boilerplate에는 true 또는 false가 필요합니다.")
            result[field] = value == "true"
        elif field in JSON_FIELDS:
            result[field] = json.loads(value) if value else None
        elif field in INTEGER_FIELDS:
            result[field] = int(value)
        elif field in ("filing_date", "reaction_date"):
            result[field] = date.fromisoformat(value) if value else None
        elif field == "accepted_et":
            parsed = datetime.fromisoformat(value) if value else None
            if parsed is not None and parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=ZoneInfo("America/New_York"))
            result[field] = parsed
        else:
            result[field] = value or None
    if chunks and (result.get("chunk_version") != "v2"
                   or result.get("embedding_model") != "ollama:bge-m3"
                   or not str(result.get("chunk_id") or "").endswith(":v2")
                   or not result.get("doc_id") or not result.get("content")):
        raise ValueError("조각의 버전, ID, 모델 또는 본문을 확인하세요.")
    return result


def load_dataset(source: Path) -> dict[str, list[dict]]:
    csv.field_size_limit(20_000_000)
    dataset = {}
    for table, filename in FILES.items():
        with (source / filename).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"{table} CSV의 헤더를 확인하세요.")
            rows = [convert_row(row, chunks=table != "filings") for row in reader]
        if len(rows) != COUNTS[table]:
            raise ValueError(f"{table} CSV 행 수가 합의된 {COUNTS[table]}건과 다릅니다.")
        id_field = "doc_id" if table == "filings" else "chunk_id"
        if not all(row.get(id_field) for row in rows):
            raise ValueError(f"{table} CSV에 ID가 없는 행이 있습니다.")
        if len({row[id_field] for row in rows}) != len(rows):
            raise ValueError(f"{table} CSV에 중복 ID가 있습니다.")
        dataset[table] = rows
    filings = {row["doc_id"] for row in dataset["filings"]}
    if not ADDITIONAL_FILINGS <= filings:
        raise ValueError("CSV에 추가 공시 5건이 모두 있어야 합니다.")
    for table in ("text_chunks", "table_chunks"):
        if any(row["doc_id"] not in filings for row in dataset[table]):
            raise ValueError(f"{table} CSV에 부모 공시가 없는 조각이 있습니다.")
    return dataset


def _same_value(expected, actual, field: str) -> bool:
    if field == "embedding":
        actual = json.loads(actual) if isinstance(actual, str) else actual
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-6)
                        for a, b in zip(expected, actual)))
    # The existing CSV represents empty strings as empty fields.
    return expected == actual or (expected is None and actual == "")


def check_existing(connection, table: str, rows: list[dict], embedding_column: str = "embedding") -> int:
    if not rows:
        return 0
    key = "doc_id" if table == "filings" else "chunk_id"
    quote = connection.dialect.identifier_preparer.quote
    fields = [
        f"{quote(embedding_column)}::text AS embedding" if field == "embedding" else quote(field)
        for field in rows[0]
    ]
    expected = {row[key]: row for row in rows}
    statement = text(
        f"SELECT {', '.join(fields)} FROM public.{quote(table)} WHERE {quote(key)} IN :ids"
    ).bindparams(bindparam("ids", expanding=True))
    existing = connection.execute(statement, {"ids": list(expected)}).mappings()
    count = 0
    for actual in existing:
        candidate = expected.get(actual[key])
        if candidate is None:
            continue
        for field in candidate:
            if not _same_value(candidate[field], actual[field], field):
                raise ValueError(f"{table}의 기존 행이 CSV와 다릅니다. 컬럼은 {field}입니다.")
        count += 1
    return count


def database_plan(connection, dataset: dict) -> dict:
    inspector = inspect(connection)
    names = set(inspector.get_table_names(schema="public"))
    db_ids = set(connection.execute(text("SELECT doc_id FROM public.filings")).scalars())
    missing = {row["doc_id"] for row in dataset["filings"]} - db_ids
    if not missing <= ADDITIONAL_FILINGS:
        raise ValueError("기존 공시 88건 중 일부가 DB에 없습니다. 적재를 중단합니다.")
    filings = [row for row in dataset["filings"] if row["doc_id"] in ADDITIONAL_FILINGS]
    accepted_type = connection.execute(text("""
        SELECT data_type FROM information_schema.columns
        WHERE table_schema='public' AND table_name='filings' AND column_name='accepted_et'
    """)).scalar_one()
    if accepted_type != "timestamp with time zone":
        raise ValueError("filings.accepted_et은 시간대가 있는 타임스탬프여야 합니다.")
    present = check_existing(connection, "filings", filings)
    plan = {"filings": {"existing_verified": present, "insert": 5 - present}}
    for name in ("text_chunks", "table_chunks"):
        if name not in names:
            plan[name] = {"create": True, "insert": len(dataset[name]), "existing_verified": 0}
            continue
        # A changed dimension is handled by the approved additive migration.
        try:
            storage = chunk_storage(connection, "public", name)
        except DatabaseSchemaError:
            plan[name] = {"embedding_v2_required": True, "rows_to_validate_after_migration": len(dataset[name])}
            continue
        fields = set(connection.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = :table
        """), {"table": name}).scalars())
        if not {"is_boilerplate", "boilerplate_reason"} <= fields:
            plan[name] = {"boilerplate_columns_required": True, "rows_to_validate_after_migration": len(dataset[name])}
            continue
        present = check_existing(connection, name, dataset[name], storage["column"])
        plan[name] = {"existing_verified": present, "insert": len(dataset[name]) - present,
                      "embedding_column": storage["column"]}
    return plan


def insert_rows(connection, table: str, rows: list[dict], storage: dict | None = None) -> None:
    key = "doc_id" if table == "filings" else "chunk_id"
    quote = connection.dialect.identifier_preparer.quote
    fields, binds = [], []
    for field in rows[0]:
        target = storage["column"] if field == "embedding" else field
        fields.append(quote(target))
        if field == "embedding":
            binds.append(f"CAST(:embedding AS {quote(storage['vector_schema'])}.vector(1024))")
        elif field in JSON_FIELDS:
            binds.append(f"CAST(:{field} AS jsonb)")
        else:
            binds.append(f":{field}")
    statement = text(f"""
        INSERT INTO public.{quote(table)} ({', '.join(fields)})
        VALUES ({', '.join(binds)})
        ON CONFLICT ({quote(key)}) DO NOTHING
    """)
    parameters = [{
        key: json.dumps(value, ensure_ascii=False, allow_nan=False)
        if key in JSON_FIELDS or key == "embedding" else value
        for key, value in row.items()
    } for row in rows]
    connection.execute(statement, parameters)


def execute_schema(connection) -> None:
    script = Path(__file__).with_name("sql").joinpath("rag_v2.sql").read_text()
    # PostgreSQL format('%I', ...) is literal SQL, not a psycopg placeholder.
    # Omit the parameter mapping and prepared statements for this multi-statement script.
    with connection.connection.driver_connection.cursor() as cursor:
        cursor.execute(script, prepare=False)


def apply_dataset(engine, dataset: dict) -> dict:
    # One transaction includes extension/table changes and inserts. A failure rolls back all of it.
    with engine.connect().execution_options(postgresql_readonly=False) as connection:
        with connection.begin():
            connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            connection.execute(text("SET LOCAL statement_timeout = '120s'"))
            connection.execute(text("SELECT pg_advisory_xact_lock(824138627)"))
            database_plan(connection, dataset)
            execute_schema(connection)
            filings = [row for row in dataset["filings"] if row["doc_id"] in ADDITIONAL_FILINGS]
            if check_existing(connection, "filings", filings) != len(filings):
                insert_rows(connection, "filings", filings)
            if check_existing(connection, "filings", filings) != 5:
                raise ValueError("공시 5건의 적재 검증이 실패했습니다.")
            for name in ("text_chunks", "table_chunks"):
                storage = chunk_storage(connection, "public", name)
                if check_existing(connection, name, dataset[name], storage["column"]) != len(dataset[name]):
                    insert_rows(connection, name, dataset[name], storage)
                if check_existing(connection, name, dataset[name], storage["column"]) != len(dataset[name]):
                    raise ValueError(f"{name} 적재 검증이 실패했습니다.")
                quote = connection.dialect.identifier_preparer.quote
                norm = connection.execute(text(f"""
                    SELECT min({quote(storage['vector_schema'])}.vector_norm({quote(storage['column'])})),
                           max({quote(storage['vector_schema'])}.vector_norm({quote(storage['column'])})),
                           count(*) FILTER (WHERE {quote(storage['column'])} IS NULL)
                    FROM public.{quote(name)} WHERE chunk_version = 'v2'
                """)).one()
                if norm[2] or norm[0] is None or not (0.99999 <= norm[0] <= norm[1] <= 1.00001):
                    raise ValueError(f"{name} 임베딩 저장 검증이 실패했습니다.")
            return database_plan(connection, dataset)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="chunking_hm directory")
    parser.add_argument("--apply", action="store_true", help="Execute approved remote schema and data changes")
    args = parser.parse_args()
    db = None
    try:
        dataset = load_dataset(args.source_dir)
        settings = Settings.from_environment()
        if settings.database_schema != "public":
            raise ValueError("이 적재 SQL은 실제 확인한 public 스키마 전용입니다.")
        db = Database.from_url(settings)
        with db.engine.connect() as connection:
            plan = database_plan(connection, dataset)
        print(json.dumps({"csv_validated": COUNTS, "database_plan": plan}, ensure_ascii=False))
        if args.apply:
            result = apply_dataset(db.engine, dataset)
            print(json.dumps({"committed": True, "verified": result}, ensure_ascii=False))
        else:
            print("Dry-run only. Review backend/sql/rag_v2.sql before approving --apply.")
        return 0
    except (ValueError, OSError, DatabaseSchemaError, DatabaseConfigurationError) as error:
        print("Validation failed:", str(error))
        return 1
    except (SQLAlchemyError, PsycopgError) as error:
        original = getattr(error, "orig", error)
        print("Database operation failed:", type(original).__name__,
              "SQLSTATE", getattr(original, "sqlstate", None))
        return 1
    finally:
        if db is not None:
            db.engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
