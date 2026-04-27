import asyncio
import os
import json
import logging
import signal
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("us_stock_agent")

env_path = Path(__file__).parent.parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)

for key in ["GROQ_API_KEY", "ANTHROPIC_API_KEY"]:
    val = os.getenv(key)
    if val:
        os.environ[key] = val

try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

import yfinance as yf
import plotly.express as px
import pandas as pd
from agno.agent import Agent
from agno.team import Team
from agno.models.groq import Groq
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools

# ── Timeout helper ────────────────────────────────────────────────────────────
YFINANCE_TIMEOUT = 10  # seconds per ticker fetch

@contextmanager
def _timeout(seconds: int, label: str = ""):
    """SIGALRM-based timeout (Unix only). Falls through silently on Windows."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError(f"yfinance call timed out after {seconds}s{' (' + label + ')' if label else ''}")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _safe_ticker_fast_info(ticker: str):
    """Return (last_price, previous_close) with timeout and error handling."""
    try:
        with _timeout(YFINANCE_TIMEOUT, ticker):
            info = yf.Ticker(ticker).fast_info
            return info.last_price or 0, info.previous_close or 0
    except Exception as exc:
        logger.warning("fast_info failed for %s: %s", ticker, exc)
        return 0, 0


def _safe_ticker_info(ticker: str) -> dict:
    """Return ticker.info dict with timeout and error handling."""
    try:
        with _timeout(YFINANCE_TIMEOUT, ticker):
            return yf.Ticker(ticker).info or {}
    except Exception as exc:
        logger.warning("ticker.info failed for %s: %s", ticker, exc)
        return {}

PORTFOLIO_FILE = Path(__file__).parent / "portfolio.json"

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FREQ_DAYS = {"Weekly": 7, "Biweekly": 14, "Monthly": 30}


def load_portfolio():
    if PORTFOLIO_FILE.exists():
        return json.loads(PORTFOLIO_FILE.read_text())
    return {}

def save_portfolio(portfolio):
    PORTFOLIO_FILE.write_text(json.dumps(portfolio, indent=2))

def apply_recurring(portfolio):
    today = date.today()
    today_day = today.strftime("%A")
    applied = []
    for ticker, pos in portfolio.items():
        r = pos.get("recurring")
        if not r:
            continue
        if r["day"] != today_day:
            continue
        last = date.fromisoformat(r["last_applied"]) if r["last_applied"] else None
        min_gap = timedelta(days=FREQ_DAYS[r["frequency"]])
        if last is not None and today < last + min_gap:
            continue
        try:
            price, _ = _safe_ticker_fast_info(ticker)
            if price <= 0:
                logger.warning("apply_recurring: skipping %s — could not fetch price", ticker)
                continue
            new_shares = r["amount"] / price
            old_shares = pos["shares"]
            old_avg = pos["buy_price"]
            total = old_shares + new_shares
            new_avg = (old_shares * old_avg + new_shares * price) / total
            pos["shares"] = round(total, 6)
            pos["buy_price"] = round(new_avg, 4)
            r["last_applied"] = today.isoformat()
            applied.append(f"${r['amount']:.0f} in {ticker} @ ${price:.2f} (+{new_shares:.4f} shares)")
        except Exception as exc:
            logger.error("apply_recurring failed for %s: %s", ticker, exc)
    return portfolio, applied


st.set_page_config(page_title="US Investment Dashboard", page_icon="📈", layout="wide")

# ── Init & auto-apply recurring on startup ────────────────────────────────────
if "portfolio" not in st.session_state:
    portfolio = load_portfolio()
    portfolio, applied = apply_recurring(portfolio)
    if applied:
        save_portfolio(portfolio)
    st.session_state.portfolio = portfolio
    st.session_state.recurring_log = applied


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("My Portfolio")

    ticker = st.text_input("Ticker", placeholder="e.g. AAPL").upper().strip()
    shares = st.number_input("Shares", min_value=0.0, step=1.0)
    buy_price = st.number_input("Avg Buy Price ($)", min_value=0.0, step=0.01)

    is_recurring = st.checkbox("Recurring Investment")
    amount, frequency, day = None, None, None
    if is_recurring:
        amount = st.number_input("Amount per period ($)", min_value=1.0, step=10.0)
        frequency = st.selectbox("Frequency", list(FREQ_DAYS.keys()))
        day = st.selectbox("Day of week", DAYS)

    if st.button("Add Position", use_container_width=True) and ticker:
        entry = {"shares": shares, "buy_price": buy_price}
        if is_recurring:
            entry["recurring"] = {
                "amount": amount,
                "frequency": frequency,
                "day": day,
                "last_applied": None,
            }
        st.session_state.portfolio[ticker] = entry
        save_portfolio(st.session_state.portfolio)
        st.success(f"{ticker} added" + (" with recurring plan" if is_recurring else ""))

    if st.session_state.portfolio:
        st.subheader("Positions")
        to_remove = None
        for t, pos in st.session_state.portfolio.items():
            col1, col2 = st.columns([3, 1])
            r = pos.get("recurring")
            label = f"**{t}** — {pos['shares']:.4f} @ ${pos['buy_price']:.2f}"
            if r:
                label += f"\n🔁 ${r['amount']:.0f} {r['frequency']} · {r['day']}"
            col1.markdown(label)
            if col2.button("✕", key=f"rm_{t}"):
                to_remove = t
        if to_remove:
            del st.session_state.portfolio[to_remove]
            save_portfolio(st.session_state.portfolio)
            st.rerun()


# ── Dashboard metrics ──────────────────────────────────────────────────────────
def fetch_portfolio_metrics(portfolio):
    total_value, total_cost, total_prev = 0.0, 0.0, 0.0
    for ticker, pos in portfolio.items():
        price, prev = _safe_ticker_fast_info(ticker)
        if prev == 0:
            prev = price
        total_value += price * pos["shares"]
        total_cost += pos["buy_price"] * pos["shares"]
        total_prev += prev * pos["shares"]
    gain = total_value - total_cost
    gain_pct = (gain / total_cost * 100) if total_cost else 0
    day_pct = ((total_value - total_prev) / total_prev * 100) if total_prev else 0
    return total_value, day_pct, gain, gain_pct


@st.cache_data(ttl=3600)
def fetch_etf_holdings(ticker):
    try:
        with _timeout(YFINANCE_TIMEOUT, ticker):
            holdings = yf.Ticker(ticker).funds_data.top_holdings
        if holdings is not None and not holdings.empty:
            result = {}
            for symbol, row in holdings.iterrows():
                pct = row.get("holdingPercent", 0)
                if symbol and pct:
                    result[str(symbol)] = float(pct)
            return result
    except Exception as exc:
        logger.warning("fetch_etf_holdings failed for %s: %s", ticker, exc)
    return {}


WATCHLIST = [
    "JPM", "V", "MA", "BRK-B", "UNH", "JNJ", "COST", "HD", "AVGO", "CRM",
    "LLY", "ABBV", "PG", "KO", "DIS", "PYPL", "SNOW", "PLTR", "ARM", "TSM",
    "ADBE", "QCOM", "TXN", "MU", "INTC", "BAC", "GS", "XOM", "CVX", "NEE",
]

@st.cache_data(ttl=604800)
def fetch_opportunities(held_tickers):
    candidates = [t for t in WATCHLIST if t not in held_tickers]
    results = []
    for ticker in candidates:
        try:
            info = _safe_ticker_info(ticker)
            if not info:
                continue
            current = info.get("currentPrice") or info.get("regularMarketPrice") or 0
            target = info.get("targetMeanPrice") or 0
            if not current or not target:
                continue
            upside = (target - current) / current * 100
            results.append({
                "ticker": ticker,
                "name": info.get("shortName", ticker),
                "current": current,
                "target": target,
                "upside": upside,
                "analysts": info.get("numberOfAnalystOpinions") or 0,
                "recommendation": info.get("recommendationKey", "").replace("_", " ").title(),
            })
        except Exception as exc:
            logger.warning("fetch_opportunities failed for %s: %s", ticker, exc)
            continue
    results.sort(key=lambda x: x["upside"], reverse=True)
    return results[:5]


THEMATIC_STOCKS = [
    {
        "ticker": "SMCI",
        "theme": "🤖 AI Infrastructure",
        "rationale": "As Nvidia sells more AI chips, Super Micro Computer builds the servers that house them. Every hyperscaler expanding AI capacity is a direct SMCI customer.",
    },
    {
        "ticker": "ANET",
        "theme": "🌐 AI Networking",
        "rationale": "Arista Networks powers the high-speed networking inside AI data centers. Meta, Microsoft, and Google all rely on Arista switches to move data between GPUs.",
    },
    {
        "ticker": "KTOS",
        "theme": "🛡️ Defense & Drones",
        "rationale": "Kratos Defense builds autonomous drone systems and hypersonic targets. With rising global conflict and record defense budgets, unmanned systems spending is accelerating fast.",
    },
]

@st.cache_data(ttl=604800)
def fetch_thematic_data():
    results = []
    for s in THEMATIC_STOCKS:
        try:
            info = _safe_ticker_info(s["ticker"])
            current = info.get("currentPrice") or info.get("regularMarketPrice") or 0
            target = info.get("targetMeanPrice") or 0
            upside = ((target - current) / current * 100) if current else 0
            results.append({**s, "current": current, "target": target, "upside": upside,
                            "analysts": info.get("numberOfAnalystOpinions") or 0,
                            "name": info.get("shortName", s["ticker"])})
        except Exception as exc:
            logger.warning("fetch_thematic_data failed for %s: %s", s["ticker"], exc)
            results.append({**s, "current": 0, "target": 0, "upside": 0, "analysts": 0, "name": s["ticker"]})
    return results


ETF_SECTOR_MAP = {
    "realestate": "Real Estate", "consumer_cyclical": "Consumer Cyclical",
    "basic_materials": "Basic Materials", "consumer_defensive": "Consumer Defensive",
    "technology": "Technology", "communication_services": "Communication",
    "financial_services": "Financial Services", "utilities": "Utilities",
    "industrials": "Industrials", "energy": "Energy", "healthcare": "Healthcare",
}

@st.cache_data(ttl=3600)
def fetch_sector_data(tickers_tuple):
    rows = []
    for ticker in tickers_tuple:
        try:
            info = _safe_ticker_info(ticker)
            is_etf = info.get("quoteType", "") == "ETF"
            if is_etf:
                try:
                    with _timeout(YFINANCE_TIMEOUT, ticker):
                        weights = yf.Ticker(ticker).funds_data.sector_weightings
                    weights = {ETF_SECTOR_MAP.get(k, k): v for k, v in weights.items() if v > 0}
                except Exception as exc:
                    logger.warning("sector_weightings failed for ETF %s: %s", ticker, exc)
                    weights = {}
                rows.append({"ticker": ticker, "is_etf": True, "weights": weights, "sector": None})
            else:
                sector = info.get("industry") or "Other"
                rows.append({"ticker": ticker, "is_etf": False, "weights": {}, "sector": sector})
        except Exception as exc:
            logger.warning("fetch_sector_data failed for %s: %s", ticker, exc)
            rows.append({"ticker": ticker, "is_etf": False, "weights": {}, "sector": "Other"})
    return rows


st.markdown("<style>.block-container{padding-top:1rem;}</style>", unsafe_allow_html=True)
st.title("📈 Saurabh's Portfolio")

if st.session_state.get("recurring_log"):
    st.success("Auto-invested today: " + " | ".join(st.session_state.recurring_log))

if st.session_state.portfolio:
    try:
        total_value, day_pct, gain, gain_pct = fetch_portfolio_metrics(st.session_state.portfolio)
    except Exception as _exc:
        logger.error("fetch_portfolio_metrics failed: %s", _exc)
        total_value, day_pct, gain, gain_pct = 0.0, 0.0, 0.0, 0.0
        st.error(f"⚠️ Could not fetch live portfolio prices: {_exc}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio Value", f"${total_value:,.2f}")
    c2.metric("Today's Change", f"{day_pct:+.2f}%", delta=f"{day_pct:+.2f}%")
    c3.metric("Overall Gain", f"${gain:+,.2f}", delta=f"{gain_pct:+.2f}%")

    try:
        st.subheader("Portfolio Diversity by Industry")
        with st.spinner("Loading sector data..."):
            sector_rows = fetch_sector_data(tuple(st.session_state.portfolio.keys()))

        sector_values = {}
        for row in sector_rows:
            ticker = row["ticker"]
            pos = st.session_state.portfolio[ticker]
            price, _ = _safe_ticker_fast_info(ticker)
            if price <= 0:
                price = pos["buy_price"]
            value = price * pos["shares"]

            if row["is_etf"] and row["weights"]:
                for sector, weight in row["weights"].items():
                    sector_values[sector] = sector_values.get(sector, 0) + value * weight
            else:
                sector = row["sector"] or "Other"
                sector_values[sector] = sector_values.get(sector, 0) + value

        SHORT = {
            "Auto Manufacturers": "Auto", "Internet Retail": "Retail", "Semiconductors": "Chips",
            "Software—Application": "Software", "Software—Infrastructure": "Software",
            "Consumer Electronics": "Electronics", "Entertainment": "Entertainment",
            "Discount Stores": "Retail", "Specialty Retail": "Retail",
            "Internet Content & Information": "Internet", "Asset Management": "Finance",
            "Financial Services": "Finance", "Banks—Diversified": "Banking",
            "Drug Manufacturers": "Pharma", "Biotechnology": "Biotech",
            "Oil & Gas E&P": "Energy", "Oil & Gas Integrated": "Energy",
            "Aerospace & Defense": "Defense", "Telecom Services": "Telecom",
            "Real Estate": "Real Estate", "Other": "Other",
            "Technology": "Tech", "Healthcare": "Health", "Industrials": "Industrial",
            "Consumer Cyclical": "Cyclical", "Consumer Defensive": "Defensive",
            "Communication": "Comms", "Basic Materials": "Materials",
            "Utilities": "Utilities",
        }

        if sector_values:
            df = pd.DataFrame({"Sector": list(sector_values.keys()), "Value": list(sector_values.values())})
            total = df["Value"].sum()
            df["pct"] = df["Value"] / total * 100
            df["short"] = df["Sector"].apply(lambda s: SHORT.get(s, s.split("—")[0].split(" ")[0]))
            df["label"] = df.apply(
                lambda r: f"{r['short']}\n{r['pct']:.1f}%" if r["pct"] >= 5 else f"{r['pct']:.1f}%", axis=1
            )
            fig = px.pie(df, names="Sector", values="Value", hole=0.4)
            fig.update_traces(
                text=df["label"],
                textinfo="text",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>%{percent}<br>$%{value:,.0f}<extra></extra>",
            )
            fig.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20), height=300)
        else:
            fig = None
    except Exception as _exc:
        logger.error("Sector chart failed: %s", _exc)
        st.warning(f"⚠️ Could not load sector breakdown: {_exc}")
        fig = None

    try:
        # ── Top 5 positions table (ETFs split into underlying stocks) ────────────
        aggregated = {}  # ticker -> {"value": float, "cost": float}

        for ticker, pos in st.session_state.portfolio.items():
            price, _ = _safe_ticker_fast_info(ticker)
            if price <= 0:
                price = pos["buy_price"]
            val = price * pos["shares"]
            cost = pos["buy_price"] * pos["shares"]

            info = _safe_ticker_info(ticker)
            is_etf = info.get("quoteType", "") == "ETF"

            if is_etf:
                holdings = fetch_etf_holdings(ticker)
                allocated = 0.0
                for underlying, weight in holdings.items():
                    alloc_val = val * weight
                    allocated += alloc_val
                    if underlying not in aggregated:
                        aggregated[underlying] = {"value": 0.0, "cost": None}
                    aggregated[underlying]["value"] += alloc_val
                remainder = val - allocated
                if remainder > 0:
                    aggregated.setdefault("Other (ETF)", {"value": 0.0, "cost": None})
                    aggregated["Other (ETF)"]["value"] += remainder
            else:
                if ticker not in aggregated:
                    aggregated[ticker] = {"value": 0.0, "cost": 0.0}
                aggregated[ticker]["value"] += val
                if aggregated[ticker]["cost"] is not None:
                    aggregated[ticker]["cost"] = (aggregated[ticker].get("cost") or 0) + cost

        port_total = sum(v["value"] for v in aggregated.values())
        sorted_positions = sorted(aggregated.items(), key=lambda x: x[1]["value"], reverse=True)
        top5 = sorted_positions[:5]

        top5_df = pd.DataFrame([{
            "Ticker": t,
            "Value": f"${v['value']:,.0f}",
            "Gain %": f"{((v['value'] - v['cost']) / v['cost'] * 100):+.1f}%" if v["cost"] else "—",
            "% of Portfolio": f"{v['value'] / port_total * 100:.1f}%",
        } for t, v in top5])

        col_chart, col_table = st.columns([1, 1])
        if fig is not None:
            col_chart.plotly_chart(fig, use_container_width=True)
        with col_table:
            st.subheader("Top 5 Positions")
            st.dataframe(top5_df, hide_index=True, use_container_width=True)
    except Exception as _exc:
        logger.error("Top-5 positions table failed: %s", _exc)
        st.warning(f"⚠️ Could not build positions table: {_exc}")

    try:
        st.subheader("Top Investment Opportunities")
        held = set(st.session_state.portfolio.keys())
        with st.spinner("Fetching analyst targets..."):
            opps = fetch_opportunities(tuple(held))
        if opps:
            cols = st.columns(5)
            for col, o in zip(cols, opps):
                with col:
                    st.markdown(f"**{o['ticker']}**")
                    st.caption(o["name"])
                    st.metric("Current", f"${o['current']:,.2f}")
                    st.metric("Target", f"${o['target']:,.2f}", delta=f"{o['upside']:+.1f}%")
                    st.caption(f"{o['recommendation']} · {o['analysts']} analysts")
    except Exception as _exc:
        logger.error("Opportunities section failed: %s", _exc)
        st.warning(f"⚠️ Could not load investment opportunities: {_exc}")

    try:
        st.subheader("Discover Underrated Stocks")
        with st.spinner("Loading thematic picks..."):
            thematic = fetch_thematic_data()
        t1, t2, t3 = st.columns(3)
        for col, s in zip([t1, t2, t3], thematic):
            with col:
                st.markdown(f"{s['theme']}")
                st.markdown(f"**{s['ticker']}** — {s['name']}")
                st.metric("Current", f"${s['current']:,.2f}" if s["current"] else "N/A")
                st.metric("Analyst Target", f"${s['target']:,.2f}" if s["target"] else "N/A",
                          delta=f"{s['upside']:+.1f}%" if s["target"] else None)
                st.caption(s["rationale"])
    except Exception as _exc:
        logger.error("Thematic stocks section failed: %s", _exc)
        st.warning(f"⚠️ Could not load thematic picks: {_exc}")

else:
    st.info("Add positions in the sidebar to see your portfolio summary.")

st.divider()


# ── Agent team ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_team():
    if not os.environ.get("GROQ_API_KEY"):
        logger.warning("GROQ_API_KEY not set — AI team disabled")
        return None

    try:
        stock_analyst = Agent(
            name="US Stock Analyst",
            role="Research US-listed stocks, provide market analysis and buy/hold/sell recommendations",
            model=Groq(id="llama-3.3-70b-versatile"),
            tools=[
                DuckDuckGoTools(),
                YFinanceTools(
                    enable_stock_price=True,
                    enable_analyst_recommendations=True,
                    enable_company_info=True,
                    enable_company_news=True,
                ),
            ],
            instructions=[
                "You specialize exclusively in US-listed stocks (NYSE and NASDAQ).",
                "For every stock analysis include: current price, 52-week range, P/E ratio, market cap, analyst consensus, and recent news.",
                "Always display numerical/financial data in markdown tables.",
                "Use bullet points for qualitative analysis (catalysts, risks, news summary).",
                "End every recommendation with a clear Buy / Hold / Sell verdict and a Risk Level: Low / Medium / High.",
                "When comparing multiple stocks, use a side-by-side comparison table.",
                "If asked about non-US stocks, politely decline and redirect to US-listed equivalents.",
            ],
            markdown=True,
        )

        portfolio_manager = Agent(
            name="Portfolio Manager",
            role="Track the user's personal stock portfolio, calculate P&L and performance metrics",
            model=Groq(id="llama-3.3-70b-versatile"),
            tools=[
                YFinanceTools(
                    enable_stock_price=True,
                    enable_company_info=True,
                ),
            ],
            instructions=[
                "You manage the user's personal US stock portfolio.",
                "Always fetch live prices and compute: Current Value, P&L ($), P&L (%), and Portfolio Allocation (%).",
                "Display the full portfolio in a table: Ticker | Shares | Avg Buy | Current Price | Value | P&L $ | P&L %",
                "Always show a summary row: Total Portfolio Value, Total Gain/Loss ($), Total Gain/Loss (%).",
                "Highlight the best and worst performing positions.",
                "If any position has moved ±5% or more, flag it with a note.",
            ],
            markdown=True,
        )

        team = Team(
            name="US Investment Team",
            model=Groq(id="llama-3.3-70b-versatile"),
            members=[stock_analyst, portfolio_manager],
            instructions=[
                "Route stock research, market trends, and recommendation queries to the US Stock Analyst.",
                "Route portfolio tracking, P&L, holdings, and performance queries to the Portfolio Manager.",
                "For investment decisions on stocks already in the portfolio, use both agents together.",
            ],
            markdown=True,
        )
        logger.info("AI team loaded successfully")
        return team
    except Exception as exc:
        logger.error("load_team failed: %s", exc)
        return None


team = load_team()

if team is None:
    _groq_key_missing = not os.environ.get("GROQ_API_KEY")
    st.warning(
        "⚠️ **GROQ_API_KEY is not set.** "
        "The AI assistant is disabled. "
        "Please add your `GROQ_API_KEY` as an environment variable and restart the app."
        if _groq_key_missing else
        "⚠️ **AI team failed to initialise.** "
        "Check the Railway logs for details. The dashboard will still work without the AI assistant.",
        icon="🔑",
    )


# ── Chat ──────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def build_prompt(user_prompt):
    portfolio = st.session_state.get("portfolio", {})
    lines = []
    if portfolio:
        lines.append("The user's current portfolio positions are:")
        for ticker, pos in portfolio.items():
            r = pos.get("recurring")
            line = f"  - {ticker}: {pos['shares']:.4f} shares, avg buy price ${pos['buy_price']:.2f}"
            if r:
                line += f" (recurring: ${r['amount']:.0f} {r['frequency']} every {r['day']})"
            lines.append(line)
        lines.append("")
    lines.append(f"User question: {user_prompt}")
    return "\n".join(lines)


if team is None:
    st.chat_input("Ask about stocks or your portfolio...", disabled=True)
elif prompt := st.chat_input("Ask about stocks or your portfolio..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = team.run(build_prompt(prompt))
                reply = response.content if response.content else "No response received."
            except Exception as exc:
                logger.error("team.run failed: %s", exc)
                reply = f"⚠️ The AI assistant encountered an error: {exc}"
                st.error(reply)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
