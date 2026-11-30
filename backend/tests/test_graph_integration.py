import json
from copy import deepcopy
from datetime import date
from unittest.mock import Mock

import pytest

pytest.importorskip("langgraph")

from backend.graph import run_graph
from backend.llm import Generation


@pytest.fixture
def pipeline():
    event = {
        "id": "2026-08-27:ABC", "ticker": "ABC", "date": date(2026, 8, 27),
        "event_status": "ready", "candidate_doc_ids": ["doc-1"],
        "holding_weight": 0.062489, "contribution": 54.6,
        "ret": 8.7379, "abn_ret": 8.0753, "mkt_ret": 0.6626,
    }
    chunk = {
        "chunk_id": "chunk-1", "doc_id": "doc-1", "document_key": "EX-99.1",
        "section_title": "Results", "source_url": "https://www.sec.gov/example",
        "content": "[ABC · EX-99.1]\nSecond quarter revenue was $96.2 billion.",
        "score": 0.9,
    }
    db = Mock()
    db.event.side_effect = lambda _: deepcopy(event)
    db.prices.return_value = []
    db.search_chunks.return_value = [chunk]
    db.filing_evidence.return_value = []
    embedding = Mock(return_value=[1.0] + [0.0] * 1023)
    return db, event, chunk, embedding


def answer(text="2분기 매출은 $96.2 billion입니다"):
    return Generation(json.dumps({
        "cause_type": "filing", "points": [{"text": text, "cite": 1}],
    }, ensure_ascii=False), "mock-model")


def review(verdict="PASS"):
    return Generation(json.dumps({
        "verdict": verdict, "reason": "기간을 확인하세요." if verdict == "FAIL" else "",
    }), "mock-model")


def test_graph_uses_actual_parser_and_returns_cited_evidence(pipeline):
    db, event, chunk, embedding = pipeline
    generate = Mock(side_effect=[answer(), review()])
    result = run_graph(db, embedding, generate, event["id"])
    assert result["cause_type"] == "filing"
    assert result["evidence"][0]["cited"] is True
    assert result["number_check"] == {"total": 1, "matched": 1}
    assert "+8.74%" in result["analysis"]
    assert result["review"]["verdict"] == "PASS"
    assert result["trace"][-1] == "완료"
    assert generate.call_count == 2


def test_graph_abstains_when_search_results_are_outside_candidates(pipeline):
    db, event, chunk, embedding = pipeline
    event["candidate_doc_ids"] = []
    generate = Mock()
    result = run_graph(db, embedding, generate, event["id"])
    assert result["evidence_status"] == "insufficient"
    assert result["cause_type"] == "unknown"
    assert result["model"] is None
    assert "확인된 공시 근거 없음" in result["analysis"]
    assert result["evidence"] == []
    generate.assert_not_called()


def test_graph_rewrites_a_failed_review_once_and_keeps_the_final_reason(pipeline):
    db, event, chunk, embedding = pipeline
    generate = Mock(side_effect=[answer(), review("FAIL"), answer(), review("FAIL")])
    result = run_graph(db, embedding, generate, event["id"])
    assert generate.call_count == 4
    assert result["review"]["verdict"] == "FAIL"
    assert result["review"]["reason"]
    assert any("검토 FAIL" in step for step in result["trace"])


def test_graph_drops_unverified_numbers_after_the_last_attempt(pipeline):
    db, event, chunk, embedding = pipeline
    generate = Mock(side_effect=[answer("매출은 $999 million입니다")] * 2)
    result = run_graph(db, embedding, generate, event["id"])
    assert generate.call_count == 2
    assert result["cause_type"] == "unknown"
    assert result["evidence"][0]["cited"] is False
    assert "$999" not in result["analysis"]


def test_graph_rejects_pending_events_before_embedding_or_retrieval(pipeline):
    db, event, chunk, embedding = pipeline
    event["event_status"] = "pending"
    generate = Mock()
    with pytest.raises(LookupError, match="pending"):
        run_graph(db, embedding, generate, event["id"])
    embedding.assert_not_called()
    db.search_chunks.assert_not_called()
    generate.assert_not_called()
