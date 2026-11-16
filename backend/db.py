import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from uuid import UUID

from sqlalchemy import Column, DateTime, Engine, MetaData, Table, create_engine
from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import ArgumentError, NoSuchTableError

from backend.config import Settings

PRICE_ROWS_PER_SIDE = 5
MAX_FILINGS = 5
MAX_EXCERPT_CHARS = 1000

REQUIRED_COLUMN_KEYS = {
    "events": ("id", "ticker", "date", "holding_weight", "contribution"),
    "prices": ("ticker", "date", "value"),
    "filings": ("id", "title", "url"),
}
KNOWN_EVENT_COLUMNS = ("event_status", "candidate_doc_ids")


class DatabaseConfigurationError(Exception):
    pass


class DatabaseSchemaError(Exception):
    pass


@dataclass(frozen=True)
class Filing:
    id: str
    title: str
    url: str
    excerpt: str


def _id_value(column: Column, value: object) -> str | int | UUID:
    if type(value) not in (str, int, UUID):
        raise ValueError("Invalid ID")
    try:
        kind = column.type.python_type
    except NotImplementedError:
        raise DatabaseSchemaError("ID 컬럼의 자료형을 해석할 수 없습니다.") from None
    if kind is str:
        return str(value)
    if kind is int:
        number = int(str(value))
        if not -(2**63) <= number < 2**63:
            raise ValueError("Invalid integer ID")
        return number
    if kind is UUID:
        return UUID(str(value))
    raise DatabaseSchemaError("ID 컬럼은 문자열, 정수 또는 UUID여야 합니다.")


class Database:
    def __init__(self, engine: Engine, settings: Settings):
        self.engine = engine
        self.settings = settings

    @classmethod
    def from_url(cls, settings: Settings) -> "Database":
        try:
            url = make_url(settings.database_url)
            if url.drivername not in ("postgres", "postgresql", "postgresql+psycopg"):
                raise ValueError
            engine = create_engine(
                url.set(drivername="postgresql+psycopg"),
                connect_args={"connect_timeout": 5},
                execution_options={"postgresql_readonly": True},
                pool_pre_ping=True,
                hide_parameters=True,
            )
        except (ArgumentError, ValueError):
            raise DatabaseConfigurationError("DATABASE_URL 설정을 확인하세요.") from None
        return cls(engine, settings)

    def ping(self) -> bool:
        with self.engine.connect() as connection:
            return connection.execute(text("SELECT 1")).scalar_one() == 1

    def _columns(self, connection: Connection, name: str) -> dict[str, Column]:
        try:
            mapping = json.loads(self.settings.database_columns)[name]
        except (KeyError, TypeError, ValueError):
            raise DatabaseSchemaError(f"DATABASE_COLUMNS에 {name} 컬럼을 지정하세요.") from None
        if not isinstance(mapping, dict):
            raise DatabaseSchemaError(f"DATABASE_COLUMNS의 {name} 항목은 객체여야 합니다.")
        fields = REQUIRED_COLUMN_KEYS[name]
        if name == "filings" and "excerpt" in mapping:
            fields += ("excerpt",)
        try:
            table = Table(
                name, MetaData(), schema=self.settings.database_schema,
                autoload_with=connection, resolve_fks=False,
            )
        except NoSuchTableError:
            raise DatabaseSchemaError(f"DB에서 {name} 테이블을 찾을 수 없습니다.") from None
        columns = {}
        for field in fields:
            column_name = mapping.get(field)
            if not isinstance(column_name, str) or column_name not in table.c:
                raise DatabaseSchemaError(f"DATABASE_COLUMNS의 {name}.{field}를 확인하세요.")
            columns[field] = table.c[column_name]
        if name == "events":
            for field in KNOWN_EVENT_COLUMNS:
                if field not in table.c:
                    raise DatabaseSchemaError(f"DB에서 events.{field} 컬럼을 찾을 수 없습니다.")
                columns[field] = table.c[field]
        return columns

    def events(self, ticker: str | None, limit: int, offset: int) -> list[dict]:
        with self.engine.connect() as connection:
            columns = self._columns(connection, "events")
            statement = (
                select(*(column.label(key) for key, column in columns.items()
                         if key != "candidate_doc_ids"))
                .where(columns["event_status"] == "ready")
                .order_by(columns["date"].desc(), columns["id"])
                .limit(limit).offset(offset)
            )
            if ticker is not None:
                statement = statement.where(func.upper(columns["ticker"]) == ticker.upper())
            return [_public_event(dict(row)) for row in connection.execute(statement).mappings()]

    def event(self, event_id: str) -> dict | None:
        with self.engine.connect() as connection:
            columns = self._columns(connection, "events")
            try:
                key = _id_value(columns["id"], event_id)
            except ValueError:
                return None
            statement = select(*(column.label(key) for key, column in columns.items())).where(
                columns["id"] == key
            )
            row = connection.execute(statement).mappings().one_or_none()
            return _public_event(dict(row)) if row is not None else None

    def prices(self, ticker: str, event_date: date | datetime) -> list[dict]:
        if not isinstance(ticker, str) or not isinstance(event_date, date):
            raise DatabaseSchemaError("이벤트의 티커와 날짜 값을 확인하세요.")
        day = event_date.date() if isinstance(event_date, datetime) else event_date
        with self.engine.connect() as connection:
            columns = self._columns(connection, "prices")
            trade_date = columns["date"]
            if isinstance(trade_date.type, DateTime):
                cutoff = datetime.combine(day + timedelta(days=1), datetime.min.time())
                before, after = trade_date < cutoff, trade_date >= cutoff
            else:
                before, after = trade_date <= day, trade_date > day
            quote = select(trade_date.label("date"), columns["value"].label("value")).where(
                columns["ticker"] == ticker, columns["value"].is_not(None)
            ).limit(PRICE_ROWS_PER_SIDE)
            earlier = connection.execute(quote.where(before).order_by(trade_date.desc())).mappings()
            rows = list(earlier)
            rows.reverse()
            rows.extend(connection.execute(quote.where(after).order_by(trade_date)).mappings())
            return [dict(row) for row in rows]

    def filing_evidence(self, candidate_doc_ids: object) -> list[Filing]:
        """Fetch display metadata and bounded document excerpts for this event."""
        if isinstance(candidate_doc_ids, str):
            try:
                candidate_doc_ids = json.loads(candidate_doc_ids)
            except ValueError:
                raise DatabaseSchemaError("candidate_doc_ids에 ID 배열이 필요합니다.") from None
        if candidate_doc_ids is None or candidate_doc_ids == []:
            return []
        if not isinstance(candidate_doc_ids, (list, tuple)):
            raise DatabaseSchemaError("candidate_doc_ids에 ID 배열이 필요합니다.")
        with self.engine.connect() as connection:
            columns = self._columns(connection, "filings")
            try:
                ids = list(dict.fromkeys(_id_value(columns["id"], key)
                                         for key in candidate_doc_ids))
            except ValueError:
                raise DatabaseSchemaError("candidate_doc_ids의 ID 자료형을 확인하세요.") from None
            fields = [columns[key].label(key) for key in REQUIRED_COLUMN_KEYS["filings"]]
            if "excerpt" in columns:
                fields.append(func.substr(columns["excerpt"], 1, MAX_EXCERPT_CHARS).label("excerpt"))
            statement = select(*fields).where(columns["id"].in_(ids))
            rows = {row["id"]: row for row in connection.execute(statement).mappings()}
        evidence = []
        for key in ids:
            row = rows.get(key)
            if row is None or not row["title"] or not row["url"]:
                continue
            evidence.append(Filing(str(key), row["title"], row["url"],
                                   (row.get("excerpt") or "").strip()))
            if len(evidence) == MAX_FILINGS:
                break
        return evidence


def _public_event(row: dict) -> dict:
    row["id"] = str(row["id"])
    return row
