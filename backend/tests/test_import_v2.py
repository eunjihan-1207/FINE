import math
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, text

from backend.import_v2 import _same_value, check_existing, convert_row, execute_schema, insert_rows


def test_naive_et_csv_times_become_correct_utc_instants_in_both_seasons():
    summer = convert_row({"accepted_et": "2026-08-26 16:21:19"}, chunks=False)
    winter = convert_row({"accepted_et": "2026-01-13 06:55:00"}, chunks=False)
    assert summer["accepted_et"] == datetime(2026, 8, 26, 20, 21, 19, tzinfo=timezone.utc)
    assert winter["accepted_et"] == datetime(2026, 1, 13, 11, 55, tzinfo=timezone.utc)


@pytest.mark.parametrize("value", ["yes", "TRUE", "", "0"])
def test_boolean_csv_is_strict(value):
    with pytest.raises(ValueError, match="is_boilerplate"):
        convert_row({"is_boilerplate": value}, chunks=False)


def test_json_and_empty_fields_are_typed():
    row = convert_row({"is_boilerplate": "false", "periods": '["Q1"]',
                       "row_data": '[["Revenue","100"]]', "chunk_index": "2",
                       "boilerplate_reason": ""}, chunks=False)
    assert row == {"is_boilerplate": False, "periods": ["Q1"],
                   "row_data": [["Revenue", "100"]], "chunk_index": 2,
                   "boilerplate_reason": None}


def test_repeated_load_compares_pgvector_float32_rounding():
    expected = [1 / math.sqrt(1024)] * 1024
    assert _same_value(expected, str(expected), "embedding")
    changed = expected.copy()
    changed[0] = 0.8
    assert not _same_value(expected, str(changed), "embedding")


def test_old_versions_cannot_enter_v2_import():
    with pytest.raises(ValueError):
        convert_row({"chunk_id": "old:v1", "chunk_version": "v1"}, chunks=True)


def test_retry_preserves_existing_filings_and_rejects_content_drift():
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.exec_driver_sql("ATTACH DATABASE ':memory:' AS public")
        connection.exec_driver_sql("CREATE TABLE public.filings (doc_id TEXT PRIMARY KEY, title TEXT)")
        connection.execute(text("INSERT INTO public.filings VALUES ('old', 'preserve')"))
        rows = [{"doc_id": "new", "title": "announcement"}]
        insert_rows(connection, "filings", rows)
        insert_rows(connection, "filings", rows)
        assert check_existing(connection, "filings", rows) == 1
        assert connection.execute(text("SELECT count(*) FROM public.filings")).scalar_one() == 2
        assert connection.execute(text("SELECT title FROM public.filings WHERE doc_id='old'")).scalar_one() == "preserve"
        with pytest.raises(ValueError, match="기존 행이 CSV와 다릅니다"):
            check_existing(connection, "filings", [{"doc_id": "new", "title": "changed"}])
    engine.dispose()


def test_postgres_format_placeholders_are_not_dbapi_parameters():
    connection = MagicMock()
    execute_schema(connection)
    call = connection.connection.driver_connection.cursor.return_value.__enter__.return_value.execute.call_args
    assert len(call.args) == 1
    assert "%I" in call.args[0]
    assert call.kwargs == {"prepare": False}
