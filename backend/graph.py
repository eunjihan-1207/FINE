"""브리핑 흐름을 LangGraph 로 구성한 것. 단계별 함수는 rag.py, analysis.py, db.py 의 것을 그대로 쓴다.

    사건 조회 → 공시 조각 검색 → (후보 공시 조각이 없으면) 보류 → 끝
                              → 브리핑 작성 → (출력 형식 오류 또는 수치 불일치면) 재작성 요청 → 브리핑 작성
                                            → (인용이 있으면) 검토 → (FAIL 이고 재작성 기회가 남았으면) 재작성 요청 → …
                                                                  → 끝

- 분기 1: 후보 공시의 조각이 없으면 모델을 부르지 않고 규칙으로 보류
- 분기 2: 모델 출력이 JSON 이 아니거나 브리핑의 숫자가 근거와 다르면 한 번 다시 쓰게 함.
          마지막 시도에서도 근거에 없는 숫자가 든 문장은 브리핑에서 뺌
- 분기 3: 검토 모델이 FAIL 을 주면 그 사유를 붙여 한 번 다시 쓰게 함 (예: 'Second quarter'를 '2주 차'로 옮긴 오역)
- 재작성은 사유와 관계없이 사건당 1회 (MAX_ATTEMPTS)
- 실행한 단계는 결과의 trace 에 순서대로 남김 (화면에 표시)

그림(mermaid) 출력: python -m backend.graph
"""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from backend import rag
from backend.analysis import review_rag

MAX_ATTEMPTS = 2          # 브리핑 작성 시도 횟수 (처음 1회 + 재작성 1회)


class State(TypedDict, total=False):
    event_id: str
    event: dict
    candidate_ids: Any
    prices: list
    query: str
    chunks: list
    filings: list
    answer: dict
    attempts: int
    feedback: str
    review: dict | None
    model: str | None
    trace: list
    result: dict


def build_graph(db, embed_text, generate_text):
    """db: backend.db.Database, embed_text(text) -> 벡터, generate_text(prompt, schema=...) -> Generation"""

    def detect(state: State) -> dict:
        event = db.event(state["event_id"])
        if event is None:
            raise LookupError(f"이벤트를 찾을 수 없음: {state['event_id']}")
        if event["event_status"] != "ready":
            raise LookupError(f"이벤트 계산이 완료되어야 분석할 수 있습니다. 현재 상태는 {event['event_status']}입니다.")
        candidate_ids = event.pop("candidate_doc_ids")
        return {"event": event, "candidate_ids": candidate_ids, "attempts": 0, "feedback": "",
                "prices": db.prices(event["ticker"], event["date"]), "trace": ["사건 조회"]}

    def retrieve(state: State) -> dict:
        event = state["event"]
        query = rag.build_query(event)
        found = db.search_chunks(event["ticker"], event["date"], embed_text(query), rag.SEARCH_K)
        chunks = rag.select_chunks(found, state["candidate_ids"])
        filings = db.filing_evidence(list(dict.fromkeys(chunk["doc_id"] for chunk in chunks)))
        step = f"공시 조각 검색 (7일 안 {len(found)}개 중 후보 공시 조각 {len(chunks)}개 선택)"
        return {"query": query, "chunks": chunks, "filings": filings, "trace": state["trace"] + [step]}

    def abstain(state: State) -> dict:
        return {"answer": rag.no_evidence_result(state["event"]), "model": None, "review": None,
                "trace": state["trace"] + ["근거 없음: 모델을 부르지 않고 보류"]}

    def write(state: State) -> dict:
        attempt = state["attempts"] + 1
        prompt = rag.build_prompt(state["event"], state["prices"], state["chunks"]) + state.get("feedback", "")
        draft = generate_text(prompt, schema=rag.ANSWER_SCHEMA)
        answer = rag.parse_answer(draft.text, state["chunks"], state["event"], drop_unverified=attempt >= MAX_ATTEMPTS)
        step = f"브리핑 작성 {attempt}차"
        if answer.get("dropped"):
            step += f" (근거에 없는 숫자가 든 문장 {answer['dropped']}개 제외)"
        return {"answer": answer, "model": draft.model, "attempts": attempt, "trace": state["trace"] + [step]}

    def needs_rewrite(state: State) -> str:
        answer, check = state["answer"], state["answer"]["number_check"]
        if state["attempts"] < MAX_ATTEMPTS and (not answer["parsed"] or check["matched"] < check["total"] or answer.get("untranslated")):
            return "rewrite"
        return "review" if answer["cited_chunk_ids"] else "finish"

    def rewrite(state: State) -> dict:
        verdict = state.get("review") or {}
        if verdict.get("verdict") == "FAIL":
            reason, note = "검토 FAIL", ("\n\n[다시 작성] 이전 답을 검토한 결과 다음 문제가 있었습니다: "
                                       f"{verdict.get('reason') or '근거와 맞지 않는 표현'}\n"
                                       "이 문제를 고쳐서 다시 쓰세요. 기간·대상·숫자는 발췌에 적힌 뜻 그대로 옮기세요.\n")
            return {"feedback": note, "review": None, "trace": state["trace"] + [f"재작성 요청: {reason}"]}
        if state["answer"]["parsed"] and state["answer"].get("untranslated"):
            return {"feedback": "\n\n[다시 작성] 이전 답에는 영어 원문을 그대로 옮긴 문장이 있었습니다. 모든 문장을 한국어로 쓰세요.\n",
                    "trace": state["trace"] + ["재작성 요청: 한국어가 아닌 문장"]}
        if not state["answer"]["parsed"]:
            reason, note = "출력 형식 오류", "\n\n[다시 작성] 이전 출력은 JSON 형식이 아니었습니다. 정해진 JSON 하나만 출력하세요.\n"
        else:
            reason, note = "수치 불일치", ("\n\n[다시 작성] 이전 답에는 발췌에 없는 숫자가 있었습니다. "
                                      "금액과 비율은 발췌에 적힌 표기 그대로만 쓰고, 확인되지 않는 숫자는 쓰지 마세요.\n")
        return {"feedback": note, "trace": state["trace"] + [f"재작성 요청: {reason}"]}

    def review(state: State) -> dict:
        verdict = review_rag(state["event"], state["prices"], state["chunks"], state["answer"], generate_text)
        return {"review": verdict, "trace": state["trace"] + [f"검토: {verdict['verdict']}"]}

    def after_review(state: State) -> str:
        failed = (state.get("review") or {}).get("verdict") == "FAIL"
        return "rewrite" if failed and state["attempts"] < MAX_ATTEMPTS else "finish"

    def finish(state: State) -> dict:
        answer, chunks = state["answer"], state.get("chunks") or []
        cited = set(answer["cited_chunk_ids"])
        result = {
            "event": state["event"], "prices": state["prices"], "mode": "rag", "query": state.get("query", ""),
            "evidence_status": "available" if chunks else "insufficient",
            "cause_type": answer["cause_type"], "analysis": answer["summary"],
            "evidence": [{
                "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"],
                "document_key": chunk["document_key"], "section_title": chunk["section_title"],
                "excerpt": chunk["content"][:400], "source_url": chunk["source_url"],
                "score": chunk["score"], "cited": chunk["chunk_id"] in cited,
            } for chunk in chunks],
            "filings": [{"id": f.id, "title": f.title, "url": f.url} for f in state.get("filings") or []] if chunks else [],
            "model": state.get("model"), "number_check": answer.get("number_check"), "parsed": answer.get("parsed", True),
            "review": state.get("review"), "trace": state["trace"] + ["완료"],
        }
        return {"result": result}

    graph = StateGraph(State)
    for name, node in (("detect", detect), ("retrieve", retrieve), ("abstain", abstain), ("write", write),
                       ("rewrite", rewrite), ("review", review), ("finish", finish)):
        graph.add_node(name, node)
    graph.add_edge(START, "detect")
    graph.add_edge("detect", "retrieve")
    graph.add_conditional_edges("retrieve", lambda state: "write" if state["chunks"] else "abstain", ["write", "abstain"])
    graph.add_conditional_edges("write", needs_rewrite, ["rewrite", "review", "finish"])
    graph.add_edge("rewrite", "write")
    graph.add_edge("abstain", "finish")
    graph.add_conditional_edges("review", after_review, ["rewrite", "finish"])
    graph.add_edge("finish", END)
    return graph.compile()


def run_graph(db, embed_text, generate_text, event_id: str) -> dict:
    return build_graph(db, embed_text, generate_text).invoke({"event_id": event_id})["result"]


if __name__ == "__main__":
    print(build_graph(None, None, None).get_graph().draw_mermaid())
