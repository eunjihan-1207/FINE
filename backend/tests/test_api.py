import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.config import Settings
from backend.db import Database
from backend.llm import Generation
from backend.main import create_app, get_generate


@pytest.fixture
def api():
    # These names and rows belong only to the test database.
    columns = {
        "events": {
            "id": "event_key", "ticker": "symbol", "date": "anchor_day",
            "holding_weight": "weight_value", "contribution": "contribution_value",
        },
        "prices": {"ticker": "symbol", "date": "trade_day", "value": "closing_value"},
        "filings": {"id": "document_key", "title": "caption", "url": "source",
                    "excerpt": "body"},
    }
    settings = Settings(database_columns=json.dumps(columns), database_schema=None)
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    with engine.begin() as connection:
        connection.exec_driver_sql("""CREATE TABLE events (
            event_key INTEGER PRIMARY KEY, symbol TEXT, anchor_day DATE,
            event_status TEXT, candidate_doc_ids JSON, weight_value NUMERIC,
            contribution_value NUMERIC, unrelated_payload TEXT
        )""")
        connection.exec_driver_sql(
            "CREATE TABLE prices (symbol TEXT, trade_day DATE, closing_value NUMERIC)"
        )
        connection.exec_driver_sql("""CREATE TABLE filings (
            document_key TEXT PRIMARY KEY, caption TEXT, source TEXT, body TEXT
        )""")
        connection.exec_driver_sql(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "ABC", "2025-01-10", "ready", '["missing", "doc-1", "doc-1"]',
                 0.12, -0.03, "unrelated payload"),
                (2, "ABC", "2025-01-10", "pending", None, None, None, None),
                (3, "XYZ", "2025-01-10", "ready", '["missing"]', 0.08, 0.02, None),
            ],
        )
        connection.exec_driver_sql(
            "INSERT INTO prices VALUES (?, ?, ?)",
            [("ABC", "2025-01-09", 100), ("ABC", "2025-01-10", 95),
             ("ABC", "2025-01-13", 91), ("XYZ", "2025-01-13", 999)],
        )
        connection.exec_driver_sql(
            "INSERT INTO filings VALUES (?, ?, ?, ?)",
            ("doc-1", "ABC 8-K", "https://www.sec.gov/example",
             "An announcement. " + "x" * 1500 + " END OF FULL TEXT"),
        )
        for field in ("ret", "abn_ret", "mkt_ret"):
            connection.exec_driver_sql(f"ALTER TABLE events ADD COLUMN {field} NUMERIC")
        connection.exec_driver_sql(
            "UPDATE events SET ret = 0.087379, abn_ret = 0.080753, mkt_ret = 0.006626 WHERE event_key = 1"
        )
    database = Database(engine, settings)
    app = create_app(settings, database=database)
    generate = Mock(side_effect=[Generation("관측한 주가가 하락했습니다.", "test-model"),
                                 Generation('{"verdict":"PASS","cause_type":"unknown"}', "test-model")])
    app.dependency_overrides[get_generate] = lambda: generate
    with TestClient(app) as client:
        yield client, generate


def test_analyze_uses_prices_precomputed_metrics_and_existing_filings(api):
    client, generate = api
    response = client.post("/events/1/analyze?mode=baseline")
    assert response.status_code == 200
    data = response.json()
    assert data["event"]["holding_weight"] == 0.12
    assert data["event"]["contribution"] == -0.03
    assert data["event"]["ret"] == pytest.approx(8.7379)
    assert data["event"]["abn_ret"] == pytest.approx(8.0753)
    assert data["event"]["mkt_ret"] == pytest.approx(0.6626)
    assert data["mode"] == "baseline"
    assert data["cause_type"] == "unknown"
    assert len(data["prices"]) == 3
    assert data["model"] == "test-model"
    assert data["analysis"] == "관측한 주가가 하락했습니다."
    assert data["evidence_status"] == "available"
    assert data["filings"] == [{
        "id": "doc-1", "title": "ABC 8-K", "url": "https://www.sec.gov/example",
    }]
    prompt = generate.call_args_list[0].args[0]
    assert all(value in prompt for value in ("100.0", "95.0", "91.0", "An announcement."))
    assert all(value not in prompt for value in (
        "999", "missing", "END OF FULL TEXT", "unrelated payload",
    ))
    assert generate.call_count == 2


def test_unknown_event_does_not_call_llm(api):
    client, generate = api
    assert client.post("/events/999/analyze").status_code == 404
    generate.assert_not_called()


def test_pending_event_does_not_call_llm(api):
    client, generate = api
    response = client.post("/events/2/analyze")
    assert response.status_code == 409
    assert "pending" in response.json()["detail"]
    generate.assert_not_called()


def test_missing_filings_are_reported_without_attributing_a_cause(api):
    client, generate = api
    response = client.post("/events/3/analyze?mode=baseline")
    assert response.status_code == 200
    data = response.json()
    assert data["filings"] == []
    assert data["evidence_status"] == "insufficient"
    assert data["cause_type"] == "unknown"
    assert "확인 가능한 공시 근거가 부족하다" in data["analysis"]
    generation_prompt, review_prompt = [call.args[0] for call in generate.call_args_list]
    assert "가격 변동의 원인이나 가설을 제시하지 마세요" in generation_prompt
    assert "가격 변동의 원인이나 가설" in review_prompt


def test_health_and_ready_events_do_not_call_llm(api):
    client, generate = api
    assert client.get("/health").json() == {"server": "ok", "database": "ok"}
    assert [event["id"] for event in client.get("/events").json()] == ["1", "3"]
    assert [event["id"] for event in client.get("/events?ticker=abc&limit=1").json()] == ["1"]
    assert [event["id"] for event in client.get("/events?limit=1&offset=1").json()] == ["3"]
    assert client.get("/events?limit=101").status_code == 422
    for _ in range(2):
        event = client.get("/events?ticker=ABC").json()[0]
        assert event["ret"] == pytest.approx(8.7379)
        assert event["contribution"] == -0.03
    generate.assert_not_called()


def test_baseline_returns_extracted_cause_without_changing_analysis(api):
    client, generate = api
    draft = "실적 발표 내용이 주가 변동과 관련됐을 가능성이 있습니다."
    generate.side_effect = [
        Generation(draft, "test-model"),
        Generation('{"verdict":"PASS","cause_type":"earnings"}', "test-model"),
    ]
    response = client.post("/events/1/analyze?mode=baseline")
    assert response.status_code == 200
    assert response.json()["cause_type"] == "earnings"
    assert response.json()["analysis"] == draft
    assert generate.call_count == 2
    review_prompt = generate.call_args_list[1].args[0]
    assert draft in review_prompt
    assert "cause_type" in review_prompt


def test_baseline_without_evidence_keeps_unknown_even_if_model_classifies(api):
    client, generate = api
    generate.side_effect = [
        Generation("주가 변동을 관측했습니다.", "test-model"),
        Generation('{"verdict":"PASS","cause_type":"earnings"}', "test-model"),
    ]
    response = client.post("/events/3/analyze?mode=baseline")
    assert response.status_code == 200
    assert response.json()["cause_type"] == "unknown"
    assert response.json()["evidence_status"] == "insufficient"


@pytest.mark.parametrize("review", [
    "PASS",
    '["PASS", "earnings"]',
    '{"verdict":"PASS"}',
    '{"verdict":"PASS","cause_type":"made_up"}',
    '{"verdict":"FAIL","cause_type":"earnings"}',
])
def test_invalid_baseline_review_or_classification_is_rejected(api, review):
    client, generate = api
    generate.side_effect = [Generation("분석문", "test-model"), Generation(review, "test-model")]
    assert client.post("/events/1/analyze?mode=baseline").status_code == 502


def test_server_without_database_configuration():
    with TestClient(create_app(Settings())) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json() == {"server": "ok", "database": "not_configured"}


def test_invalid_db_url_does_not_echo_credentials():
    settings = Settings(database_url="not-a-url-with-a-fake-password")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["database"] == "configuration_error"
        response = client.get("/events")
        assert response.status_code == 503
        assert "fake-password" not in response.text


def test_failed_grounding_keeps_unverified_analysis_out_of_response(api):
    client, generate = api
    generate.side_effect = [Generation("검증되지 않은 원인입니다.", "test-model"),
                            Generation("FAIL", "test-model")]
    response = client.post("/events/1/analyze?mode=baseline")
    assert response.status_code == 502
    assert "검증되지 않은 원인입니다." not in response.text
