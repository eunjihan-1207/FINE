import json
from copy import deepcopy
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

st = pytest.importorskip("streamlit")
pytest.importorskip("langgraph")
from streamlit.testing.v1 import AppTest

from backend import rag_local
from backend.config import Settings
from backend.db import Database, Filing
from backend.llm import Generation

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"


@pytest.fixture
def screen(monkeypatch):
    event = {
        "id": "2026-08-27:NVDA", "ticker": "NVDA", "date": date(2026, 8, 27),
        "event_status": "ready", "candidate_doc_ids": ["doc-1"],
        "holding_weight": 0.062489, "contribution": 54.6,
        "ret": 8.7379, "abn_ret": 8.0753, "mkt_ret": 0.6626,
    }
    chunk = {
        "chunk_id": "chunk-1", "doc_id": "doc-1", "document_key": "EX-99.1",
        "section_title": "Results", "content": "Second quarter revenue was $96.2 billion.",
        "source_url": "https://www.sec.gov/example", "score": 0.9,
    }
    db = MagicMock()
    db.events.return_value = [event]
    db.event.side_effect = lambda _: deepcopy(event)
    db.prices.return_value = [
        {"date": date(2026, 8, 26), "value": 100},
        {"date": date(2026, 8, 27), "value": 108.7379},
    ]
    db.engine.connect.return_value.__enter__.return_value.execute.return_value = [("NVDA",)]
    db.search_chunks.return_value = [chunk]
    db.filing_evidence.return_value = [
        Filing("doc-1", "NVDA 8-K", "https://www.sec.gov/example", chunk["content"]),
    ]
    generation = Mock()
    monkeypatch.setattr(Settings, "from_environment", classmethod(lambda cls: cls()))
    monkeypatch.setattr(Database, "from_url", lambda _: db)
    monkeypatch.setattr(rag_local, "_backend", lambda: (Settings(), db))
    monkeypatch.setattr(rag_local, "generate", generation)
    monkeypatch.setattr(rag_local, "embed", lambda *args, **kwargs: [1.0] + [0.0] * 1023)
    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        yield generation
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()


def test_screen_renders_real_graph_briefing_and_citations(screen):
    screen.side_effect = [
        Generation(json.dumps({
            "cause_type": "filing",
            "points": [{"text": "2분기 매출은 $96.2 billion입니다", "cite": 1}],
        }, ensure_ascii=False), "mock-model"),
        Generation('{"verdict":"PASS","reason":""}', "mock-model"),
    ]
    app = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not app.exception
    app.button[0].click().run(timeout=15)
    assert not app.exception
    assert any("$96.2 billion" in item.value for item in app.info)
    assert any("인용됨" in item.label for item in app.expander)
    assert screen.call_count == 2


def test_screen_renders_baseline_from_the_shared_backend(screen):
    screen.side_effect = [
        Generation("실적 발표가 주가 변동과 관련됐을 가능성이 있습니다.", "mock-model"),
        Generation('{"verdict":"PASS","cause_type":"filing"}', "mock-model"),
    ]
    app = AppTest.from_file(APP_PATH).run(timeout=15)
    app.button[1].click().run(timeout=15)
    assert not app.exception
    assert any("기존 방식" in item.value for item in app.subheader)
    assert screen.call_count == 2
