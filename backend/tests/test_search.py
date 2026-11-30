import json
from datetime import date
from unittest.mock import Mock

import pytest
from sqlalchemy.dialects import postgresql

from backend.config import Settings
from backend.db import Database, DatabaseSchemaError


def database_with_columns(columns, *, accepted_type="timestamp with time zone"):
    connection = Mock()
    connection.dialect = postgresql.dialect()
    schema_result = Mock()
    schema_result.mappings.return_value.all.return_value = columns
    type_result = Mock()
    type_result.scalar_one_or_none.return_value = accepted_type
    search_result = Mock()
    search_result.mappings.return_value = []
    connection.execute.side_effect = [schema_result, type_result, search_result]
    engine = Mock()
    engine.connect.return_value.__enter__ = Mock(return_value=connection)
    engine.connect.return_value.__exit__ = Mock(return_value=None)
    return Database(engine, Settings()), connection


@pytest.mark.parametrize("column", ["embedding", "embedding_v2"])
def test_search_binds_vectors_dates_ticker_and_limit(column):
    columns = [{"attname": column, "typname": "vector", "atttypmod": 1024, "type_schema": "extensions"}]
    if column == "embedding_v2":
        columns.append({"attname": "embedding", "typname": "vector", "atttypmod": 1536, "type_schema": "extensions"})
    database, connection = database_with_columns(columns)
    ticker = "ABC'; DROP TABLE filings; --"
    assert database.search_chunks(ticker, date(2026, 8, 27), [1.0] + [0.0] * 1023, 5) == []
    statement, bindings = connection.execute.call_args.args
    sql = str(statement)
    assert ticker not in sql
    assert bindings["ticker"] == ticker
    assert bindings["reaction_date"] == date(2026, 8, 27)
    assert len(json.loads(bindings["qvec"])) == 1024
    assert bindings["k"] == 5
    assert set(statement._bindparams) == {"qvec", "ticker", "reaction_date", "k"}
    assert f"c.{column}" in sql
    assert "OPERATOR(extensions.<=>)" in sql
    assert "CAST(:qvec AS extensions.vector(1024))" in sql
    assert "time '09:30'" in sql and "interval '7 days'" in sql
    assert "AT TIME ZONE 'America/New_York'" in sql
    assert "c.chunk_version = 'v2'" in sql and "c.is_boilerplate = false" in sql
    assert "table_chunks" not in sql


def test_naive_accepted_time_is_rejected():
    db, _ = database_with_columns(
        [{"attname": "embedding", "typname": "vector", "atttypmod": 1024, "type_schema": "public"}],
        accepted_type="timestamp without time zone",
    )
    with pytest.raises(DatabaseSchemaError, match="accepted_et"):
        db.search_chunks("ABC", date(2026, 8, 27), [1.0] + [0.0] * 1023, 5)


def test_mismatched_vector_dimension_is_rejected():
    db, _ = database_with_columns([
        {"attname": "embedding", "typname": "vector", "atttypmod": 1536, "type_schema": "public"},
    ])
    with pytest.raises(DatabaseSchemaError, match="1024"):
        db.search_chunks("ABC", date(2026, 8, 27), [1.0] + [0.0] * 1023, 5)
