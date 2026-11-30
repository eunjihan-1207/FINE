from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.analysis import analyze, analyze_rag, rag_functions
from backend.config import Settings
from backend.db import Database, DatabaseConfigurationError, DatabaseSchemaError
from backend.llm import Generation, LLMConfigurationError, LLMError, embed, generate


def get_database(request: Request) -> Database:
    if request.app.state.database is None:
        raise HTTPException(
            503, request.app.state.database_error or "backend/.env에 DATABASE_URL을 설정하세요."
        )
    return request.app.state.database


def get_generate(request: Request) -> Callable[[str], Generation]:
    return partial(generate, request.app.state.settings)


def get_embed(request: Request) -> Callable[[str], list[float]]:
    return partial(embed, settings=request.app.state.settings)


def create_app(settings: Settings | None = None, *, database: Database | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings or Settings.from_environment()
        app.state.database = database
        app.state.database_error = None
        if database is None and app.state.settings.database_url:
            try:
                app.state.database = Database.from_url(app.state.settings)
            except DatabaseConfigurationError as error:
                app.state.database_error = str(error)
        try:
            yield
        finally:
            if app.state.database is not None:
                app.state.database.engine.dispose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(_request: Request, _error: SQLAlchemyError):
        return JSONResponse(status_code=503, content={"detail": "DB 조회에 실패했습니다."})

    @app.exception_handler(DatabaseSchemaError)
    async def invalid_database_schema(_request: Request, error: DatabaseSchemaError):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(LLMConfigurationError)
    async def invalid_llm_configuration(_request: Request, error: LLMConfigurationError):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(LLMError)
    async def invalid_llm_response(_request: Request, error: LLMError):
        return JSONResponse(status_code=502, content={"detail": str(error)})

    @app.get("/health")
    def health(request: Request):
        db = request.app.state.database
        if db is None:
            status = "configuration_error" if request.app.state.database_error else "not_configured"
        else:
            try:
                status = "ok" if db.ping() else "unavailable"
            except SQLAlchemyError:
                status = "unavailable"
        return JSONResponse(
            status_code=200 if status == "ok" else 503,
            content={"server": "ok", "database": status},
        )

    @app.get("/events")
    def events(
        db: Annotated[Database, Depends(get_database)],
        ticker: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return db.events(ticker, limit, offset)

    @app.post("/events/{event_id}/analyze")
    def analyze_event(
        event_id: str,
        db: Annotated[Database, Depends(get_database)],
        generate_text: Annotated[Callable[[str], Generation], Depends(get_generate)],
        embed_text: Annotated[Callable[[str], list[float]], Depends(get_embed)],
        mode: Literal["rag", "baseline"] = "rag",
    ):
        event = db.event(event_id)
        if event is None:
            raise HTTPException(404, "이벤트를 찾을 수 없습니다.")
        if event["event_status"] != "ready":
            raise HTTPException(
                409, f"이벤트 계산이 완료되어야 분석할 수 있습니다. 현재 상태는 {event['event_status']}입니다."
            )
        candidate_ids = event.pop("candidate_doc_ids")
        prices = db.prices(event["ticker"], event["date"])
        if mode == "rag":
            functions = rag_functions()
            query = functions.build_query(event)
            vector = embed_text(query)
            # rag.py 에 select_chunks 가 있으면 넉넉히 검색한 뒤 이 사건의 후보 공시 조각만 남김
            select = getattr(functions, "select_chunks", None)
            count = getattr(functions, "SEARCH_K", 5) if callable(select) else 5
            chunks = db.search_chunks(event["ticker"], event["date"], vector, count)
            if callable(select):
                chunks = select(chunks, candidate_ids)
            doc_ids = list(dict.fromkeys(chunk["doc_id"] for chunk in chunks))
            filings = db.filing_evidence(doc_ids)
            return analyze_rag(event, prices, chunks, filings, generate_text, functions)
        filings = db.filing_evidence(candidate_ids)
        return analyze(event, prices, filings, generate_text)

    return app


app = create_app()
