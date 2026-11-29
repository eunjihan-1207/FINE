import json
import math
import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.llm import Generation, LLMError, embed
from backend.main import create_app, get_database, get_embed, get_generate


@pytest.fixture
def rag_api(monkeypatch):
    functions = SimpleNamespace(
        build_query=Mock(return_value="ABC 주가가 급등한 원인은 무엇인가"),
        build_prompt=Mock(return_value="bounded evidence prompt"),
        parse_answer=Mock(return_value={
            "cause_type": "filing", "summary": "실적 공시에서 근거를 확인했습니다.",
            "cited_chunk_ids": ["chunk-1"],
        }),
    )
    monkeypatch.setitem(sys.modules, "backend.rag", functions)
    db = Mock()
    db.event.return_value = {
        "id": "event-1", "ticker": "ABC", "date": date(2026, 8, 27),
        "event_status": "ready", "candidate_doc_ids": ["unrelated"],
        "holding_weight": 0.062489, "contribution": 54.6, "contrib_bp": 54.6,
        "ret": 8.7379, "abn_ret": 8.0753, "mkt_ret": 0.6626,
    }
    db.prices.return_value = [{"date": date(2026, 8, 26), "value": 100}]
    db.search_chunks.return_value = [{
        "chunk_id": "chunk-1", "doc_id": "doc-1", "document_key": "EX-99.1",
        "section_title": "Outlook", "content": "evidence " * 100,
        "source_url": "https://www.sec.gov/example", "score": 0.8,
    }]
    from backend.db import Filing
    db.filing_evidence.return_value = [Filing("doc-1", "ABC 8-K", "https://www.sec.gov/example", "")]
    generate = Mock(side_effect=[Generation("draft JSON", "qwen2.5:7b"), Generation("PASS", "qwen2.5:7b")])
    embedding = Mock(return_value=[1.0] + [0.0] * 1023)
    app = create_app(Settings())
    app.dependency_overrides[get_database] = lambda: db
    app.dependency_overrides[get_embed] = lambda: embedding
    app.dependency_overrides[get_generate] = lambda: generate
    with TestClient(app) as client:
        yield client, db, functions, generate, embedding


def test_default_mode_searches_top_five_and_returns_citations(rag_api):
    client, db, functions, generate, embedding = rag_api
    result = client.post("/events/event-1/analyze")
    assert result.status_code == 200
    body = result.json()
    assert body["mode"] == "rag"
    assert body["cause_type"] == "filing"
    assert body["analysis"] == "실적 공시에서 근거를 확인했습니다."
    assert body["event"]["contribution"] == 54.6
    assert body["prices"][0]["value"] == 100
    assert body["evidence"][0]["cited"] is True
    assert len(body["evidence"][0]["excerpt"]) == 400
    db.search_chunks.assert_called_once_with("ABC", date(2026, 8, 27), embedding.return_value, 5)
    db.filing_evidence.assert_called_once_with(["doc-1"])
    assert generate.call_args_list[0].args[0] == "bounded evidence prompt"
    functions.build_query.assert_called_once()
    assert "candidate_doc_ids" not in functions.build_query.call_args.args[0]


def test_no_chunks_skips_prompt_generation_and_llm(rag_api):
    client, db, functions, generate, embedding = rag_api
    db.search_chunks.return_value = []
    result = client.post("/events/event-1/analyze")
    assert result.status_code == 200
    body = result.json()
    assert body["analysis"] == "확인된 공시 근거 없음"
    assert body["evidence_status"] == "insufficient"
    assert body["cause_type"] == "unknown"
    assert body["model"] is None
    assert body["evidence"] == body["filings"] == []
    functions.build_prompt.assert_not_called()
    functions.parse_answer.assert_not_called()
    generate.assert_not_called()


@pytest.mark.parametrize("answer", [
    {"cause_type": "made_up", "summary": "내용", "cited_chunk_ids": ["chunk-1"]},
    {"cause_type": "filing", "summary": "내용", "cited_chunk_ids": ["invented"]},
    {"cause_type": "filing", "summary": "내용", "cited_chunk_ids": []},
    {"cause_type": "filing", "summary": "", "cited_chunk_ids": ["chunk-1"]},
])
def test_invalid_parsed_answers_do_not_escape(rag_api, answer):
    client, db, functions, generate, embedding = rag_api
    functions.parse_answer.return_value = answer
    assert client.post("/events/event-1/analyze").status_code == 502
    assert generate.call_count == 1


def test_missing_teammate_module_returns_actionable_error(rag_api, monkeypatch):
    client, db, functions, generate, embedding = rag_api
    monkeypatch.setitem(sys.modules, "backend.rag", None)
    response = client.post("/events/event-1/analyze")
    assert response.status_code == 503
    assert "mode=baseline" in response.json()["detail"]
    embedding.assert_not_called()
    generate.assert_not_called()


def test_invalid_mode_is_rejected(rag_api):
    client, *_ = rag_api
    assert client.post("/events/event-1/analyze?mode=other").status_code == 422


def test_failed_review_is_reported_with_the_analysis(rag_api):
    client, db, functions, generate, embedding = rag_api
    generate.side_effect = [Generation("draft", "model"),
                            Generation('{"verdict":"FAIL","reason":"수치 불일치"}', "model")]
    result = client.post("/events/event-1/analyze")
    assert result.status_code == 200
    assert result.json()["review"] == {"verdict": "FAIL", "reason": "수치 불일치"}


def test_bge_embedding_is_normalized_even_for_gemini_generation(monkeypatch):
    def respond(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content) == {"model": "bge-m3", "input": ["question"]}
        return httpx.Response(200, json={"embeddings": [[3, 4] + [0] * 1022]})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("backend.llm.httpx.Client", lambda **_: client)
    result = embed("question", settings=Settings(llm_provider="gemini"))
    assert result[:2] == [0.6, 0.8]
    assert math.isclose(math.hypot(*result), 1)


@pytest.mark.parametrize("embedding", [[0] * 1024, [1], [float("inf")] + [0] * 1023, [True] + [0] * 1023])
def test_bad_embedding_is_rejected(monkeypatch, embedding):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, content=json.dumps({"embeddings": [embedding]})),
    ))
    monkeypatch.setattr("backend.llm.httpx.Client", lambda **_: client)
    with pytest.raises(LLMError):
        embed("question", settings=Settings())
