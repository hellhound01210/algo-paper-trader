import html
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from orvwb_bot import (
    IST,
    LEDGER_FILE,
    MAX_SHARE_PRICE,
    MAX_WATCHLIST_STOCKS,
    MIN_SHARE_PRICE,
    SCREENER_FILE,
    WATCHLIST,
    _extract_error_code,
    fetch_5m_candles,
    get_angel_session,
    load_token_map,
    resolve_token,
    simulate_orvwb_v6,
)

LOOKBACK_DAYS = 99
STAGE1_TOP_N = 35
MIN_TRADES_99D = 8  # Curbs low-sample lucky flukes

# Full Liquid NSE Institutional Universe (corrected symbols: TMPV, HINDPETRO; excludes >₹15k SHREECEM)
INSTITUTIONAL_UNIVERSE = [
    # Commodities, Exchanges & Capital Markets
    "MCX", "CDSL", "BSE", "ANGELONE", "CAMS", "KFINTECH", "IEX", "MANAPPURAM", "MUTHOOTFIN",
    # Metals & Mining
    "VEDL", "JINDALSTEL", "TATASTEEL", "HINDALCO", "JSWSTEEL", "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO",
    # Banking & PSU Grinders
    "SBIN", "ICICIBANK", "HDFCBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB",
    "CANBK", "UNIONBANK", "IDFCFIRSTB", "FEDERALBNK", "AUBANK", "BANDHANBNK", "RBLBANK", "KARURVYSYA",
    # NBFCs, Insurance & Asset Management
    "BAJAJFINSV", "BAJFINANCE", "CHOLAFIN", "HDFCAMC", "SHRIRAMFIN", "PFC", "RECLTD",
    "IRFC", "HUDCO", "LICHSGFIN", "LTF", "M&MFIN", "POONAWALLA", "SBICARD", "SBILIFE", "HDFCLIFE", "ICICIPRULI",
    # Defense, Aerospace & Heavy Engineering
    "HAL", "BEL", "BHEL", "MAZDOCK", "COCHINSHIP", "BDL", "PARAS", "DATAPATTNS", "BEML",
    # Energy, Power & Oil/Gas (HPCL -> HINDPETRO)
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "COALINDIA", "TATAPOWER", "ADANIPOWER", "ADANIGREEN",
    "ADANIENSOL", "JSWENERGY", "NHPC", "SJVN", "TORNTPOWER", "CESC", "BPCL", "HINDPETRO", "IOC", "GAIL", "PETRONET", "IGL",
    # Retail, Consumer & New-Age Tech
    "TRENT", "ETERNAL", "NYKAA", "PAYTM", "POLICYBZR", "DELHIVERY", "TITAN", "DMART", "INDHOTEL",
    "JUBLFOOD", "DEVYANI", "VBL", "GODREJCP", "DABUR", "MARICO", "COLPAL", "ITC", "HINDUNILVR", "NESTLEIND", "TATACONSUM",
    # EMS, Cables & Industrials
    "DIXON", "KAYNES", "AMBER", "SYRMA", "POLYCAB", "KEI", "HAVELLS", "VOLTAS", "BLUESTARCO",
    "CUMMINSIND", "SIEMENS", "ABB", "CGPOWER", "THERMAX", "ASTRAL", "SUPREMEIND", "PIIND",
    # Infrastructure, Ports & Real Estate
    "LT", "ADANIENT", "ADANIPORTS", "DLF", "GODREJPROP", "LODHA", "PRESTIGE", "OBEROIRLTY",
    "PHOENIXLTD", "NCC", "IRCON", "RVNL", "IRB", "GMRAIRPORT", "CONCOR", "ULTRACEMCO", "AMBUJACEM",
    # Automobiles & EV Supply Chain (TATAMOTORS -> TMPV)
    "TMPV", "M&M", "MARUTI", "BAJAJ-AUTO", "TVSMOTOR", "EICHERMOT", "HEROMOTOCO",
    "ASHOKLEY", "BHARATFORG", "SONACOMS", "MOTHERSON", "EXIDEIND", "ARE&M", "BALKRISIND", "APOLLOTYRE",
    # IT, Software & Telecom
    "BHARTIARTL", "INDUSTOWER", "TATACOMM", "PERSISTENT", "COFORGE", "TCS", "INFY",
    "HCLTECH", "WIPRO", "TECHM", "LTIM", "MPHASIS", "KPITTECH", "TATAELXSI", "OFSS", "CYIENT",
    # Pharma & Healthcare
    "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA", "BIOCON", "ZYDUSLIFE",
    "TORNTPHARM", "ALKEM", "LAURUSLABS", "GRANULES", "APOLLOHOSP", "MAXHEALTH", "FORTIS", "SYNGENE",
]
INSTITUTIONAL_UNIVERSE = list(dict.fromkeys(INSTITUTIONAL_UNIVERSE))


def fetch_daily_regime_score(smart_api, scrip_df: pd.DataFrame, symbol: str, today_str: str) -> dict:
    """Stage 1 (NSE-only): 1-Day candle scan with incomplete-day strip & proper rate-limit retries."""
    token = resolve_token(scrip_df, {"symbol": symbol, "exchange": "NSE", "token": None})
    if not token:
        return {}

    now_ist = datetime.now(IST)
    from_dt = now_ist - timedelta(days=45)
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": "ONE_DAY",
        "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
        "todate": now_ist.strftime("%Y-%m-%d 15:30"),
    }

    for attempt in range(4):
        try:
            time.sleep(0.85 + attempt * 1.0)
            res = smart_api.getCandleData(params)
            if res and res.get("status") and res.get("data"):
                df = pd.DataFrame(
                    res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                )
                df["Timestamp"] = pd.to_datetime(df["Timestamp"])
                if now_ist.weekday() < 5 and now_ist.strftime("%H:%M") < "15:35":
                    df = df[df["Timestamp"].dt.strftime("%Y-%m-%d") < today_str]
                if len(df) < 12:
                    return {}

                c = df["Close"].astype(float)
                h = df["High"].astype(float)
                l = df["Low"].astype(float)
                o = df["Open"].astype(float)
                v = df["Volume"].astype(float)

                last_px = float(c.iloc[-1])
                if last_px < MIN_SHARE_PRICE or last_px > MAX_SHARE_PRICE:
                    return {}

                turnover_cr = float((c * v).tail(20).mean() / 1e7)
                if turnover_cr < 25.0:
                    return {}

                range_pct = float(((h - l) / c.clip(lower=1.0) * 100.0).tail(20).mean())
                body_eff = float(((c - o).abs() / (h - l).clip(lower=0.05)).tail(20).mean())
                regime_score = round(range_pct * (0.5 + body_eff) * np.log1p(max(turnover_cr, 1.0)), 2)

                return {
                    "Symbol": symbol,
                    "Daily_Range_Pct": round(range_pct, 2),
                    "Body_Eff": round(body_eff, 2),
                    "Turnover_Cr": round(turnover_cr, 1),
                    "Regime_Score": regime_score,
                }
            err_code = _extract_error_code(res)
            if err_code in ("AB1004", "AB1010", "AB1021", "AB2001"):
                time.sleep(3.0 + attempt * 1.8)
            else:
                time.sleep(1.5)
        except Exception:
            time.sleep(2.0)
    return {}


def send_screener_telegram(df_ranked: pd.DataFrame, scanned_count: int):
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id or df_ranked.empty:
        return

    active_set = {f"{x['symbol']}.{x['exchange']}" for x in WATCHLIST}
    qualified = df_ranked[df_ranked["Quality_Gate"] == "PASS"].head(MAX_WATCHLIST_STOCKS)

    lines = ["🛰️ <b>ORVWB v6 Two-Stage Audited 99d Screener (NSE-Only, ₹50k Gate)</b>"]
    lines.append(f"• <b>Universe Scanned:</b> {scanned_count} NSE F&amp;O Stocks → Top {len(df_ranked)} Deep-Audited")
    lines.append(f"<b>Top {len(qualified)} Leaders (Cap: {MAX_WATCHLIST_STOCKS} | 50k PF ≥ 1.50 | WR ≥ 52.5% | N ≥ {MIN_TRADES_99D}):</b>")
    for idx, (_, r) in enumerate(qualified.iterrows(), 1):
        badge = "✅" if r["Ticker"] in active_set else "🆕"
        lines.append(
            f"{idx}. {badge} <code>{html.escape(str(r['Ticker']))}</code>: "
            f"99d ₹{r['Total_Net_PnL_INR']:,.0f} | 45d ₹{r['Recent_45d_PnL_INR']:,.0f} | "
            f"PF: {r['Profit_Factor']:.2f} | WR: {r['Win_Rate_Pct']:.1f}% (N={int(r['Trades_99d'])})"
        )

    new_challengers = [str(r["Ticker"]) for _, r in qualified.iterrows() if r["Ticker"] not in active_set]
    if new_challengers:
        lines.append(f"\n🔄 <b>Challengers Ready:</b> <code>{html.escape(', '.join(new_challengers))}</code>")
    else:
        lines.append(f"\n🔒 <b>Roster Status:</b> All {len(qualified)} active tickers remain optimal.")

    msg = "\n".join(lines)
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": msg, "parse_mode": "HTML"}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except Exception as e:
        print(f"Screener Telegram alert skipped: {e}")


def run_screener():
    print(f"=== Stage 1: Scanning {len(INSTITUTIONAL_UNIVERSE)} NSE Institutional Stocks (Daily Regime Filter) ===")
    smart_api = get_angel_session()
    scrip_df = load_token_map()
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    cutoff_99d = (now_ist - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    cutoff_45d = (now_ist - timedelta(days=45)).strftime("%Y-%m-%d")
    cutoff_30d = (now_ist - timedelta(days=30)).strftime("%Y-%m-%d")
    is_intraday_run = (now_ist.weekday() < 5) and (now_ist.strftime("%H:%M") < "15:05")

    stage1_rows = []
    for idx, sym in enumerate(INSTITUTIONAL_UNIVERSE, 1):
        info = fetch_daily_regime_score(smart_api, scrip_df, sym, today_str=today_str)
        if info:
            stage1_rows.append(info)
        if idx % 30 == 0 or idx == len(INSTITUTIONAL_UNIVERSE):
            print(f"  Stage 1 progress: {idx}/{len(INSTITUTIONAL_UNIVERSE)} ({len(stage1_rows)} liquid NSE candidates)")

    stage1_df = pd.DataFrame(stage1_rows)
    active_symbols = [x["symbol"] for x in WATCHLIST]

    if not stage1_df.empty:
        stage1_df.sort_values(by="Regime_Score", ascending=False, inplace=True)
        top_symbols = stage1_df.head(STAGE1_TOP_N)["Symbol"].tolist()
        finalist_symbols = list(dict.fromkeys(active_symbols + top_symbols))
        print(f"Stage 1 Complete: Selected {len(finalist_symbols)} finalists from {len(stage1_df)} liquid NSE stocks.")
    else:
        finalist_symbols = list(dict.fromkeys(active_symbols + INSTITUTIONAL_UNIVERSE[:STAGE1_TOP_N]))

    print(f"\n=== Stage 2: 99-Day 5m ORVWB v6 Audit on {len(finalist_symbols)} NSE Finalists (₹50k 1x Parity) ===")
    ledger_fallback = pd.read_csv(LEDGER_FILE) if os.path.exists(LEDGER_FILE) else pd.DataFrame()
    if not ledger_fallback.empty and "Date" in ledger_fallback.columns:
        ledger_fallback = ledger_fallback[ledger_fallback["Date"].astype(str) >= cutoff_99d].copy()

    rows = []
    for sym in finalist_symbols:
        exch = "NSE"
        ticker_name = f"{sym}.{exch}"
        token = resolve_token(scrip_df, {"symbol": sym, "exchange": exch, "token": None})
        trades = []
        if token:
            candles = fetch_5m_candles(smart_api, exch, token, days_back=LOOKBACK_DAYS, drop_unclosed=True)
            if not candles.empty:
                trades = simulate_orvwb_v6(candles, sym, exch)

        tdf = pd.DataFrame(trades) if trades else pd.DataFrame()

        if tdf.empty and not ledger_fallback.empty and ticker_name in ledger_fallback["Ticker"].values:
            print(f"⚠️ Using 99d-window Ledger fallback for throttled ticker: {ticker_name}")
            tdf = ledger_fallback[ledger_fallback["Ticker"] == ticker_name].copy()

        if tdf.empty:
            continue

        tdf = tdf[~tdf["Status"].astype(str).str.startswith("OPEN")].copy()
        if is_intraday_run:
            tdf = tdf[tdf["Date"].astype(str) < today_str].copy()

        sort_keys = [c for c in ("Date", "Entry_Time") if c in tdf.columns]
        if sort_keys:
            tdf = tdf.sort_values(by=sort_keys).reset_index(drop=True)

        # NaN-safe ₹50k 1x evaluation (with clean fallback to Net_PnL_INR on legacy ledger rows)
        if "Net_PnL_50k_1x" in tdf.columns:
            tdf["_pnl_eval"] = pd.to_numeric(tdf["Net_PnL_50k_1x"], errors="coerce").fillna(
                pd.to_numeric(tdf["Net_PnL_INR"], errors="coerce")
            )
        else:
            tdf["_pnl_eval"] = pd.to_numeric(tdf["Net_PnL_INR"], errors="coerce")

        tdf = tdf.dropna(subset=["_pnl_eval"])
        if len(tdf) < MIN_TRADES_99D:
            continue

        last_entry_px = float(tdf["Entry_Price"].iloc[-1])
        if last_entry_px < MIN_SHARE_PRICE or last_entry_px > MAX_SHARE_PRICE:
            continue

        pnl_s = tdf["_pnl_eval"].astype(float)
        wins = float(pnl_s[pnl_s > 0].sum())
        losses = float(abs(pnl_s[pnl_s <= 0].sum()))
        pf = round(min(wins / losses, 5.0), 2) if losses > 0 else 5.0
        wr = round((pnl_s > 0).mean() * 100.0, 1)
        mean_r = round(float(pd.to_numeric(tdf["Result_R"], errors="coerce").mean()), 2)
        net_pnl = round(float(pnl_s.sum()), 2)

        pnl_45d = round(float(tdf[tdf["Date"].astype(str) >= cutoff_45d]["_pnl_eval"].astype(float).sum()), 2)
        pnl_30d = round(float(tdf[tdf["Date"].astype(str) >= cutoff_30d]["_pnl_eval"].astype(float).sum()), 2)

        composite_score = round(0.50 * net_pnl + 0.30 * (pnl_45d * 1.6) + 0.20 * (pnl_30d * 2.2), 2)
        quality_pass = (
            (pf >= 1.50)
            and (wr >= 52.5)
            and (net_pnl > 1000.0)
            and (pnl_45d > 0.0)
            and (pnl_30d >= 0.0)
        )

        print(
            f"{ticker_name} -> N={len(tdf)} | 99d(50k): ₹{net_pnl:,.0f} | 45d: ₹{pnl_45d:,.0f} | "
            f"30d: ₹{pnl_30d:,.0f} | PF: {pf:.2f} | WR: {wr:.1f}% | Gate: {'PASS' if quality_pass else 'REJECT'}"
        )
        rows.append({
            "Symbol": sym,
            "Ticker": ticker_name,
            "Quality_Gate": "PASS" if quality_pass else "REJECT",
            "Trades_99d": len(tdf),
            "Win_Rate_Pct": wr,
            "Profit_Factor": pf,
            "Mean_R": mean_r,
            "Recent_30d_PnL_INR": pnl_30d,
            "Recent_45d_PnL_INR": pnl_45d,
            "Total_Net_PnL_INR": net_pnl,
            "Composite_Score_INR": composite_score,
        })

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df["Gate_Rank"] = (res_df["Quality_Gate"] == "PASS").astype(int)
        res_df.sort_values(
            by=["Gate_Rank", "Composite_Score_INR", "Profit_Factor", "Recent_45d_PnL_INR"],
            ascending=[False, False, False, False],
            inplace=True,
        )
        dedup_df = res_df.drop_duplicates(subset=["Symbol"], keep="first").copy()
        dedup_df.drop(columns=["Symbol", "Gate_Rank"], inplace=True)
        dedup_df.to_csv(SCREENER_FILE, index=False)
        send_screener_telegram(dedup_df, len(INSTITUTIONAL_UNIVERSE))
        print(f"Saved {SCREENER_FILE} with {len(dedup_df)} audited NSE companies!")
    else:
        print("⚠️ No symbols qualified for screener output; preserving existing CSV if present.")


if __name__ == "__main__":
    run_screener()
