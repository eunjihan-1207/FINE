"""서버를 켜지 않고 분석 한 건을 돌리는 실행기. 화면(frontend/app.py)과 평가(eval/)가 같이 쓴다.

서버(main.py 의 analyze_event)와 같은 순서로 같은 함수를 부른다. 다른 점은 모델을 호출할 때마다 고를 수 있다는 것뿐이다.
    python -m backend.rag_local 2026-08-27:NVDA
    python -m backend.rag_local 2026-08-27:NVDA gemini gemini-flash-latest
    python -m backend.rag_local 2026-08-27:NVDA ollama qwen2.5:7b baseline
    python -m backend.rag_local --gemini-models
"""
import json
import sys
from dataclasses import replace
from functools import lru_cache, partial

from backend import rag
from backend.analysis import analyze, analyze_rag
from backend.config import Settings
from backend.db import Database
from backend.llm import embed, generate


@lru_cache(maxsize=1)
def _backend() -> tuple[Settings, Database]:
    settings = Settings.from_environment()
    return settings, Database.from_url(settings)


def list_gemini_models(settings: Settings) -> list[str]:
    """지금 API 키로 쓸 수 있는 Gemini 모델 이름 목록 (글 생성이 되는 것만). 키가 없으면 빈 목록"""
    if not settings.gemini_api_key:
        return []
    from google import genai
    with genai.Client(vertexai=False, api_key=settings.gemini_api_key) as client:
        names = []
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None) or []
            name = (model.name or "").removeprefix("models/")
            if "generateContent" in actions and "gemini" in name and not any(x in name for x in ("embedding", "tts", "image", "audio", "live")):
                names.append(name)
    return sorted(names)


def run(event_id: str, provider: str | None = None, model: str | None = None, mode: str = "rag") -> dict:
    """mode 는 'rag'(조각 검색) 또는 'baseline'(공시 앞 1,000자). provider 는 'ollama' 또는 'gemini' (없으면 .env 설정)
    mode 가 'rag7d' 이면 후보 공시로 좁히지 않고 7일 범위 그대로 검색한다 (평가에서 비교용)
    'rag' 는 backend/graph.py 의 LangGraph 흐름으로 실행한다 (langgraph 가 없으면 analyze_rag 를 직접 호출)"""
    settings, db = _backend()
    if provider:
        settings = replace(settings, llm_provider=provider)
    if model:
        settings = replace(settings, **{"gemini_model" if settings.llm_provider == "gemini" else "ollama_model": model})
    generate_text = partial(generate, settings)
    if mode == "rag":
        try:
            from backend.graph import run_graph          # LangGraph 가 설치돼 있으면 그래프로 실행
        except ImportError:
            run_graph = None
        if run_graph is not None:
            try:
                return run_graph(db, partial(embed, settings=settings), generate_text, event_id)
            except LookupError as error:
                raise SystemExit(str(error)) from None
    event = db.event(event_id)
    if event is None:
        raise SystemExit(f"이벤트를 찾을 수 없음: {event_id}")
    candidate_ids = event.pop("candidate_doc_ids")
    prices = db.prices(event["ticker"], event["date"])
    if mode == "baseline":
        return analyze(event, prices, db.filing_evidence(candidate_ids), generate_text)
    query = rag.build_query(event)
    vector = embed(query, settings=settings)
    if mode == "rag7d":
        chunks = db.search_chunks(event["ticker"], event["date"], vector, rag.TOP_K)
    else:
        chunks = rag.select_chunks(db.search_chunks(event["ticker"], event["date"], vector, rag.SEARCH_K), candidate_ids)
    filings = db.filing_evidence(list(dict.fromkeys(chunk["doc_id"] for chunk in chunks)))
    result = analyze_rag(event, prices, chunks, filings, generate_text, rag)
    result["query"] = query
    return result


def ask(event_id: str, question: str, provider: str | None = None, model: str | None = None) -> dict:
    """고른 사건의 후보 공시 조각에서 질문에 답한다. 조각이 없거나 답이 없으면 그렇게 말하고 지어내지 않는다"""
    settings, db = _backend()
    if provider:
        settings = replace(settings, llm_provider=provider)
    if model:
        settings = replace(settings, **{"gemini_model" if settings.llm_provider == "gemini" else "ollama_model": model})
    event = db.event(event_id)
    if event is None:
        raise SystemExit(f"이벤트를 찾을 수 없음: {event_id}")
    candidate_ids = event.pop("candidate_doc_ids")
    vector = embed(f"{event['ticker']} {question}", settings=settings)
    chunks = rag.select_chunks(db.search_chunks(event["ticker"], event["date"], vector, rag.SEARCH_K), candidate_ids)
    if not chunks:
        return {"question": question, "answerable": False, "model": None, "evidence": [], "number_check": {"total": 0, "matched": 0},
                "answer": "이 사건에는 급변일 개장 전에 새로 접수된 공시가 없어 답할 근거가 없습니다."}
    prompt = rag.build_qa_prompt(event, question, chunks)
    draft = generate(settings, prompt, schema=rag.QA_SCHEMA)
    parsed = rag.parse_qa(draft.text, chunks, event)
    if parsed["dropped"]:
        # 숫자가 인용한 조각과 달라 문장이 빠졌으면 한 번 다시 쓰게 함 (단위를 잘못 바꾼 경우가 많음: $89.0 billion -> 89.0억 달러)
        note = ("\n\n[다시 작성] 이전 답의 숫자가 인용한 발췌와 달랐습니다: " + " / ".join(parsed["dropped_texts"])[:400]
                + "\n금액은 발췌에 적힌 표기 그대로 옮기고, 그 숫자가 실제로 적힌 발췌 번호를 cite에 쓰세요.\n")
        draft = generate(settings, prompt + note, schema=rag.QA_SCHEMA)
        retried = rag.parse_qa(draft.text, chunks, event)
        if retried["answerable"] or not parsed["answerable"]:
            parsed = retried
    cited = set(parsed["cited_chunk_ids"])
    return {"question": question, "answerable": parsed["answerable"], "answer": parsed["answer"], "model": draft.model,
            "number_check": parsed["number_check"], "dropped": parsed["dropped"], "dropped_texts": parsed.get("dropped_texts", []),
            "evidence": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "document_key": c["document_key"],
                          "section_title": c["section_title"], "excerpt": rag.excerpt(c, 600), "source_url": c["source_url"],
                          "score": c["score"], "cited": c["chunk_id"] in cited} for c in chunks]}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("사용법: python -m backend.rag_local <event_id> [ollama|gemini] [모델 이름] [rag|baseline]\n"
                         "       python -m backend.rag_local --gemini-models      (쓸 수 있는 Gemini 모델 목록)")
    if sys.argv[1] == "--gemini-models":
        names = list_gemini_models(Settings.from_environment())
        print("\n".join(names) if names else "backend/.env 에 GEMINI_API_KEY 가 없습니다.")
        return
    if len(sys.argv) > 2 and sys.argv[2] == "--ask":          # python -m backend.rag_local <event_id> --ask "질문" [ollama|gemini] [모델]
        answer = ask(sys.argv[1], sys.argv[3], *sys.argv[4:6])
        print("\n[질문]", answer["question"], "\n\n[답변]\n" + answer["answer"], "\n\n[모델]", answer["model"], "| 수치 대조", answer["number_check"])
        for n, item in enumerate(answer["evidence"], 1):
            print(f"  [{n}] {'인용' if item['cited'] else '    '} {item['score']:.3f} | {item['document_key']} | {item['section_title'][:40]}")
        return
    result = run(sys.argv[1], *sys.argv[2:5])
    event = result["event"]
    print("\n[사건]", event["id"], "| 방식:", result["mode"], "| 질문:", result.get("query", "-"))
    for line in rag.event_facts(event): print("  ", line)
    print("\n[원인 유형]", result["cause_type"], "| 근거 상태:", result["evidence_status"], "| 모델:", result["model"])
    print("\n[브리핑]\n" + result["analysis"])
    if result.get("trace"): print("\n[실행 경로]\n  " + "\n  → ".join(result["trace"]))
    review = result.get("review") or {}
    if review: print("\n[검토]", review.get("verdict"), review.get("reason") or "")
    check = result.get("number_check") or {}
    if check.get("total"): print(f"\n[수치 대조] 브리핑의 숫자 {check['total']}개 중 {check['matched']}개가 인용 조각·사건 수치와 일치")
    print("\n[근거 조각]")
    for n, item in enumerate(result["evidence"], 1):
        mark = "인용" if item["cited"] else "    "
        print(f"  [{n}] {mark} {item['score']:.3f} | {item['document_key']} | {item['section_title'][:40]}")
        print("        " + item["excerpt"][:160].replace("\n", " "))
    print("\n" + json.dumps({k: result[k] for k in ("mode", "cause_type", "evidence_status", "model")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
