"""KIC 포트폴리오 급변 원인 브리핑 화면 (Streamlit)

실행 (FINE-backend 폴더에서):
    python -m streamlit run frontend/app.py

서버(API)와 같은 backend 함수(DB 조각 검색, 분석)를 직접 부른다. 서버를 따로 켜지 않아도 된다.
화면에서 모델(Ollama, Gemini)을 바꿔 볼 수 있게 하려고 API 대신 함수를 부르는 방식으로 둠.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import text

from backend import rag_local
from backend.config import Settings
from backend.db import Database
from backend.llm import LLMError

CAUSE_LABEL = {"filing": "공시", "market": "시장 전체 움직임", "unknown": "확인된 근거 없음"}

st.set_page_config(page_title="급변 원인 브리핑", layout="wide")

# 글꼴: Pretendard. 사건 수치는 머리행이 진한 표로 표시
st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp summary, .stApp a,
.stApp div[data-testid="stMarkdownContainer"], .stApp div[data-testid="stMetricValue"], .stApp div[data-baseweb="select"] {
    font-family: 'Pretendard', -apple-system, 'Apple SD Gothic Neo', sans-serif !important;
}
table.facts { width: 100%; border-collapse: collapse; margin: 0.4rem 0 1.2rem 0; border: none; }
table.facts th { background: #2b5876; color: #ffffff; font-size: 1.05rem; font-weight: 700; text-align: center;
                 padding: 0.55rem 0.4rem; border: none; }
table.facts td { background: #f1f1f1; color: #333333; font-size: 1.15rem; font-weight: 400; text-align: center;
                 padding: 0.6rem 0.4rem; border: none; }
table.facts, table.facts th, table.facts td { font-family: 'Pretendard', -apple-system, 'Apple SD Gothic Neo', sans-serif !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_backend():
    settings = Settings.from_environment()
    return settings, Database.from_url(settings)


@st.cache_data(ttl=600)
def list_tickers() -> list[str]:
    _, db = get_backend()
    with db.engine.connect() as connection:
        rows = connection.execute(text("SELECT DISTINCT ticker FROM events WHERE event_status = 'ready' ORDER BY ticker"))
        return [row[0] for row in rows]


@st.cache_data(ttl=600)
def list_events(ticker: str | None, limit: int) -> list[dict]:
    _, db = get_backend()
    return db.events(ticker, limit, 0)


@st.cache_data(ttl=3600)
def gemini_models() -> list[str]:
    settings, _ = get_backend()
    try:
        return rag_local.list_gemini_models(settings)
    except Exception:
        return []


def analyze_rag(event_id: str, provider: str, model: str) -> dict:
    return rag_local.run(event_id, provider, model)


def analyze_baseline(event_id: str, provider: str, model: str) -> dict:
    return rag_local.run(event_id, provider, model, mode="baseline")


def pct(value, scale: float = 1.0) -> str:
    """수익률은 DB 함수가 이미 %로 준다. 보유 비중만 비율이라 scale=100"""
    return "-" if value is None else f"{float(value) * scale:+.2f}%"


# ---------------------------------------------------------------- 왼쪽: 사건 고르기
st.sidebar.title("급변 사건")
try:
    tickers = list_tickers()
except Exception as error:
    st.error(f"DB에 연결하지 못했습니다. backend/.env 를 확인하세요.\n\n{error}")
    st.stop()
choice = st.sidebar.selectbox("종목", ["전체"] + tickers)
limit = st.sidebar.slider("표시할 사건 수", 10, 100, 30, step=10)
events = list_events(None if choice == "전체" else choice, limit)
if not events:
    st.sidebar.info("표시할 사건이 없습니다.")
    st.stop()
labels = {e["id"]: f"{e['date']} · {e['ticker']} · {float(e['contribution']):+.1f}bp" for e in events}
event_id = st.sidebar.radio("사건 (최근순, 기여도)", list(labels), format_func=labels.get)

# 브리핑을 쓸 모델 고르기 (두 방식 모두에 적용)
settings, _ = get_backend()
st.sidebar.divider()
providers = ["ollama"] + (["gemini"] if gemini_models() else [])
provider = st.sidebar.selectbox("브리핑 모델", providers, format_func={"ollama": "Ollama (내 컴퓨터)", "gemini": "Gemini (API)"}.get)
if provider == "gemini":
    names = gemini_models()
    default = names.index(settings.gemini_model) if settings.gemini_model in names else 0
    model_name = st.sidebar.selectbox("Gemini 모델", names, index=default)
else:
    model_name = settings.ollama_model
    st.sidebar.caption(f"모델: {model_name}")
if len(providers) == 1:
    st.sidebar.caption("Gemini 를 쓰려면 backend/.env 에 GEMINI_API_KEY 를 넣고 다시 실행")

# ---------------------------------------------------------------- 오른쪽: 사건 정보
_, db = get_backend()
event = db.event(event_id)
prices = db.prices(event["ticker"], event["date"])

st.title(f"{event['ticker']} · {event['date']}")
facts = [("보유 비중", pct(event.get("holding_weight"), 100).lstrip("+")),
         ("포트폴리오 기여도", f"{float(event['contribution']):+.1f}bp"),
         ("당일 수익률", pct(event.get("ret"))),
         ("시장(IVV) 수익률", pct(event.get("mkt_ret"))),
         ("초과 수익률", pct(event.get("abn_ret")))]
st.markdown(
    '<table class="facts"><tr>' + "".join(f"<th>{name}</th>" for name, _ in facts) + "</tr><tr>"
    + "".join(f"<td>{value}</td>" for _, value in facts) + "</tr></table>",
    unsafe_allow_html=True)

MARKET = "IVV"                                   # 시장 비교용 (S&P 500 ETF)
COLORS = ["#3aa39b", "#8e9fc5"]                  # 종목, 시장


def price_chart(ticker: str, day, own: list[dict], market: list[dict]):
    """리포트 그림 형식: 가운데 굵은 제목, 위쪽 범례, 종목(좌)·시장(우) 두 축, 급변일 점선"""
    names = [f"{ticker}(좌)"] + ([f"{MARKET}(우)"] if market else [])
    short = lambda d: str(d)[5:10].replace("-", "/")              # 2026-08-27 -> 08/27 (축 글씨가 겹치지 않게)
    rows = [{"date": short(p["date"]), "value": float(p["value"]), "series": names[0]} for p in own]
    rows += [{"date": short(p["date"]), "value": float(p["value"]), "series": names[-1]} for p in market]
    frame = pd.DataFrame(rows)
    color = alt.Color("series:N", scale=alt.Scale(domain=names, range=COLORS[:len(names)]),
                      legend=alt.Legend(orient="top", title=None, direction="horizontal", symbolType="stroke",
                                        symbolStrokeWidth=3, symbolSize=400, labelFontSize=13))
    x = alt.X("date:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12, ticks=True, domainColor="#333"))
    layers = []
    for n, name in enumerate(names):
        axis = alt.Axis(title=None, labelFontSize=12, format=",.0f", grid=(n == 0), gridColor="#ececec",
                        orient="left" if n == 0 else "right", domain=False, ticks=False)
        layers.append(alt.Chart(frame[frame["series"] == name]).mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=28)).encode(
            x=x, y=alt.Y("value:Q", scale=alt.Scale(zero=False), axis=axis), color=color, tooltip=["series", "date", "value"]))
    lines = alt.layer(*layers).resolve_scale(y="independent")
    mark = alt.Chart(pd.DataFrame({"date": [short(day)]})).mark_rule(strokeDash=[4, 4], color="#888").encode(x="date:N")
    title = f"〈그림〉 {ticker} 주가 추이" + (f": 시장({MARKET})과 비교" if market else "")
    return (lines + mark).properties(height=340, title=alt.TitleParams(title, anchor="middle", fontSize=17, fontWeight="bold", dy=-4)) \
        .configure(font="Pretendard, -apple-system, 'Apple SD Gothic Neo', sans-serif").configure_view(stroke=None)


if prices:
    try:
        market_prices = db.prices(MARKET, event["date"]) if event["ticker"] != MARKET else []
    except Exception:
        market_prices = []
    st.altair_chart(price_chart(event["ticker"], event["date"], prices, market_prices), use_container_width=True)
    st.caption("자료: 팀 DB prices (수정 종가). 점선은 급변일")

# ---------------------------------------------------------------- 분석 실행
results = st.session_state.setdefault("results", {})
left, right = st.columns(2)
st.caption(f"선택한 모델: {model_name}")
run_rag = left.button("브리핑 생성 (조각 검색)", type="primary", use_container_width=True)
run_base = right.button("기존 방식으로 생성 (공시 앞 1,000자)", use_container_width=True)

if run_rag:
    with st.spinner("공시 조각을 검색하고 브리핑을 쓰는 중입니다 (1~2분)"):
        try:
            results[("rag", event_id, model_name)] = analyze_rag(event_id, provider, model_name)
        except LLMError as error:
            st.warning(f"브리핑을 내보내지 않았습니다. ({error})")
        except Exception as error:
            st.error(f"브리핑 생성 실패: {error}")
if run_base:
    with st.spinner("기존 방식으로 분석 중입니다 (1~3분)"):
        try:
            results[("baseline", event_id, model_name)] = analyze_baseline(event_id, provider, model_name)
        except LLMError as error:
            st.warning(f"기존 방식: 검토 단계를 통과하지 못했습니다. ({error})")
        except Exception as error:
            st.error(f"기존 방식 실패: {error}")

rag_result = results.get(("rag", event_id, model_name))
base_result = results.get(("baseline", event_id, model_name))

if rag_result:
    st.subheader("브리핑 (조각 검색)")
    cause = rag_result["cause_type"]
    st.markdown(f"**원인 유형: {CAUSE_LABEL.get(cause, cause)}**  ·  모델: {rag_result.get('model') or '사용 안 함 (규칙으로 보류)'}")
    if not rag_result.get("parsed", True):
        st.warning("모델 출력을 해석하지 못해 원인을 제시하지 않습니다. 버튼을 다시 눌러 보세요.")
    (st.info if cause == "filing" else st.warning)(rag_result["analysis"])
    review = rag_result.get("review") or {}
    if review.get("verdict") == "FAIL":
        st.warning(f"검토 모델이 문제를 제기했습니다: {review.get('reason') or '사유 없음'}")
    elif review.get("verdict") == "PASS":
        st.caption("검토 모델 확인: 통과")
    check = rag_result.get("number_check") or {}
    if check.get("total"):
        st.caption(f"수치 대조: 브리핑에 나온 숫자 {check['total']}개 중 {check['matched']}개가 인용한 조각·사건 수치와 일치")
    if rag_result.get("trace"):
        st.caption("실행 경로 (LangGraph): " + " → ".join(rag_result["trace"]))
    evidence = rag_result["evidence"]
    st.markdown(f"**근거 조각 {len(evidence)}개** (검색 질문: {rag_result.get('query', '')})")
    if not evidence:
        st.caption("급변일 개장 전에 새로 접수된 공시가 없습니다.")
    for number, item in enumerate(evidence, 1):
        mark = "인용됨 · " if item["cited"] else ""
        title = f"[{number}] {mark}{item['document_key']} · {item['section_title'][:60]} · 유사도 {item['score']:.3f}"
        with st.expander(title, expanded=item["cited"]):
            st.write(item["excerpt"])
            st.markdown(f"[SEC 원문]({item['source_url']})  ·  공시 {item['doc_id']}")

# ---------------------------------------------------------------- 이 사건의 공시에 질문하기
st.subheader("이 사건의 공시에 질문하기")
st.caption("고른 사건의 급변일 직전 공시에서만 답을 찾습니다. 공시에 없는 내용은 답하지 않습니다.")
history = st.session_state.setdefault("qa", {}).setdefault(event_id, [])
with st.form("ask", clear_on_submit=True):
    question = st.text_input("질문", placeholder="예: 다음 분기 매출 전망은? / 데이터 센터 매출은 얼마였어? / 자사주 매입은 얼마나 했어?")
    asked = st.form_submit_button("질문하기")
if asked and question.strip():
    with st.spinner("공시에서 답을 찾는 중입니다"):
        try:
            history.append(rag_local.ask(event_id, question.strip(), provider, model_name))
        except Exception as error:
            st.error(f"답변 실패: {error}")
for item in reversed(history):
    st.markdown(f"**Q. {item['question']}**")
    (st.info if item["answerable"] else st.warning)(item["answer"])
    check = item.get("number_check") or {}
    notes = []
    if check.get("total"):
        notes.append(f"수치 대조: {check['total']}개 중 {check['matched']}개 일치")
    if item.get("dropped"):
        notes.append(f"근거에 없는 숫자가 든 문장 {item['dropped']}개 제외")
    if item.get("model"):
        notes.append(f"모델: {item['model']}")
    if notes:
        st.caption("  ·  ".join(notes))
    if item.get("dropped_texts"):
        with st.expander("제외된 문장 (인용한 조각에 없는 숫자가 들어 있음)"):
            for line in item["dropped_texts"]:
                st.write(line)
    for number, chunk in enumerate(item["evidence"], 1):
        if chunk["cited"]:
            with st.expander(f"[{number}] {chunk['document_key']} · {chunk['section_title'][:60]}"):
                st.write(chunk["excerpt"])
                st.markdown(f"[SEC 원문]({chunk['source_url']})  ·  공시 {chunk['doc_id']}")

if base_result:
    st.subheader("기존 방식 (공시 앞 1,000자)")
    base_cause = base_result.get("cause_type", "unknown")
    st.markdown(f"**원인 유형: {CAUSE_LABEL.get(base_cause, base_cause)}**  ·  근거 상태: {base_result['evidence_status']}  ·  모델: {base_result.get('model')}")
    st.write(base_result["analysis"])
    for filing in base_result.get("filings", []):
        st.markdown(f"- [{filing['title']}]({filing['url']})  ·  공시 {filing['id']}")

other = sorted({key[2] for key in results if key[1] == event_id and key[2] != model_name})
if other:
    st.caption(f"이 사건은 다른 모델({', '.join(other)})로 만든 결과도 있습니다. 왼쪽에서 모델을 바꾸면 볼 수 있습니다.")
if not rag_result and not base_result:
    st.caption("위 버튼을 누르면 이 사건의 브리핑을 만듭니다.")
