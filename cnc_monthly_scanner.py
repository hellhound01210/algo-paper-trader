#!/usr/bin/env python3
"""
cnc_monthly_scanner.py — Live Monthly CNC Rebalance Scanner (B_VOLADJ_MOM10_LIQ)
================================================================================
Production monthly signal generator for the 13-year stress-tested champion:
  - Regime Filter : NIFTYBEES > 200-day SMA -> Risk-On (Equities), else 100% LIQUIDBEES
  - Score         : (0.5 * 6m_ret + 0.5 * 12m_ret) / 6m_ann_vol (skipping last 5 trading days)
  - Eligibility   : Close > 200-day SMA, blended return > 0, ann_vol > 5%
  - Turnover Guard: Hold Top 10, keep existing holdings inside Top 20 (hold_buffer_rank=20)
  - Sizing        : Inverse-volatility weighted (vol floor 10%), 0.5% cash buffer for CNC costs
  - Delivery      : Console report + Telegram alert (TELEGRAM_BOT_TOKEN & TELEGRAM_ID)

Usage:
  python3 cnc_monthly_scanner.py --capital 500000 --holdings "CANBK,EICHERMOT,HINDALCO"
  python3 cnc_monthly_scanner.py --capital 500000 --only-if-month-end
  python3 cnc_monthly_scanner.py --self-test
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import logging
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cnc_scanner")

BENCHMARK = "NIFTYBEES"
LIQUID_ETF = "LIQUIDBEES"
ETFS = {BENCHMARK, LIQUID_ETF}

TOP_N = 10
HOLD_BUFFER_RANK = 20
VOL_FLOOR = 0.10
CASH_BUFFER = 0.995

# Liquid NSE Large + Midcap Universe (96 active core symbols)
UNIVERSE = [
    "ABB", "ADANIENT", "ADANIGREEN", "ADANIPORTS", "ADANIPOWER", "AMBUJACEM",
    "APOLLOHOSP", "ASIANPAINT", "ATGL", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV",
    "BAJAJHLDNG", "BAJFINANCE", "BANKBARODA", "BEL", "BERGEPAINT", "BHARTIARTL",
    "BOSCHLTD", "BPCL", "BRITANNIA", "CANBK", "CHOLAFIN", "CIPLA",
    "COALINDIA", "COLPAL", "DABUR", "DIVISLAB", "DLF", "DMART",
    "DRREDDY", "EICHERMOT", "ETERNAL", "GAIL", "GODREJCP", "GRASIM",
    "HAL", "HAVELLS", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "ICICIGI", "ICICIPRULI", "INDIGO",
    "INDUSINDBK", "INFY", "IOC", "IRCTC", "ITC", "JINDALSTEL",
    "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LICI", "LT",
    "M&M", "MARICO", "MARUTI", "MOTHERSON", "NAUKRI", "NESTLEIND",
    "NTPC", "ONGC", "PFC", "PIDILITIND", "PNB", "POWERGRID",
    "RECLTD", "RELIANCE", "SBICARD", "SBILIFE", "SBIN", "SHREECEM",
    "SHRIRAMFIN", "SIEMENS", "SRF", "SUNPHARMA", "TATACONSUM", "TATAPOWER",
    "TATASTEEL", "TCS", "TECHM", "TITAN", "TORNTPHARM", "TRENT",
    "TVSMOTOR", "ULTRACEMCO", "UNITDSPR", "VBL", "VEDL", "WIPRO", "ZYDUSLIFE",
]


def is_last_weekday_of_month(day: Optional[dt.date] = None) -> bool:
    """Return True if `day` (IST date by default) is the last Mon-Fri weekday of its month."""
    if day is None:
        ist_now = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5, minutes=30)
        day = ist_now.date()
    last_dom = calendar.monthrange(day.year, day.month)[1]
    last_wd = dt.date(day.year, day.month, last_dom)
    while last_wd.weekday() >= 5:  # Sat=5, Sun=6
        last_wd -= dt.timedelta(days=1)
    return day == last_wd


def repair_close_series(c_ser: pd.Series) -> pd.Series:
    """Two-pass corporate-action & isolated spike guard for Yahoo Finance .NS Close data."""
    c = c_ser.astype("float64").copy()

    # Pass 1: Isolated 1..5-day spike-and-revert glitches
    roll_med = c.rolling(11, center=True, min_periods=3).median()
    ratio = c / roll_med
    glitch_mask = (ratio > 2.2) | (ratio < 0.45)
    if glitch_mask.any():
        for idx in np.where(glitch_mask.values)[0]:
            med_val = float(roll_med.iloc[idx])
            if np.isfinite(med_val) and med_val > 0:
                c.iloc[idx] = med_val

    # Pass 2: Permanent unadjusted split step
    vals = c.values
    for i in range(1, len(vals)):
        prev_c, cur_c = vals[i - 1], vals[i]
        if not (np.isfinite(prev_c) and np.isfinite(cur_c) and prev_c > 0 and cur_c > 0):
            continue
        r = (cur_c / prev_c) - 1.0
        if r > 1.50 or r < -0.55:
            fwd = vals[i : min(len(vals), i + 4)]
            if np.nanmedian(fwd) > 0 and abs((np.nanmedian(fwd) / cur_c) - 1.0) < 0.25:
                vals[:i] *= cur_c / prev_c

    return pd.Series(vals, index=c.index)


def fetch_daily_closes(symbols: List[str], lookback_days: int = 430) -> pd.DataFrame:
    """Download auto-adjusted daily Close prices from Yahoo Finance (.NS)."""
    import yfinance as yf

    all_syms = sorted(set(symbols) | ETFS)
    tickers = [f"{s}.NS" for s in all_syms]
    start_dt = (dt.date.today() - dt.timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    logger.info("Downloading daily closes for %d NSE symbols from %s...", len(tickers), start_dt)

    raw = yf.download(
        tickers,
        start=start_dt,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="ticker",
    )

    closes: Dict[str, pd.Series] = {}
    for sym in all_syms:
        tkr = f"{sym}.NS"
        try:
            sub = raw[tkr] if isinstance(raw.columns, pd.MultiIndex) else raw
            if "Close" not in sub:
                continue
            c = pd.to_numeric(sub["Close"], errors="coerce").dropna()
            if len(c) < 260:
                continue
            c_clean = repair_close_series(c)
            ret = c_clean.pct_change()
            if (ret > 1.50).any() or (ret < -0.60).any():
                logger.warning("Skipping %s due to unrepaired price anomaly.", sym)
                continue
            closes[sym] = c_clean
        except Exception:
            continue

    close_df = pd.DataFrame(closes).sort_index().ffill()
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    if BENCHMARK not in close_df.columns:
        raise RuntimeError(f"Required benchmark {BENCHMARK} missing from downloaded data.")
    return close_df


def load_holdings(cli_holdings: str, holdings_file: Path) -> List[str]:
    """Load current portfolio holdings from CLI flag (priority) or JSON file."""
    if cli_holdings.strip():
        return sorted({s.strip().upper() for s in cli_holdings.split(",") if s.strip()})
    if holdings_file.exists():
        try:
            data = json.loads(holdings_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return sorted({str(s).strip().upper() for s in data if str(s).strip()})
            if isinstance(data, dict) and isinstance(data.get("holdings"), list):
                return sorted({str(s).strip().upper() for s in data["holdings"] if str(s).strip()})
        except Exception as exc:
            logger.warning("Could not parse %s: %s", holdings_file, exc)
    return []


def generate_rebalance_plan(
    close_df: pd.DataFrame,
    current_holdings: List[str],
    capital: float,
) -> Dict[str, object]:
    """Compute exact B_VOLADJ_MOM10_LIQ regime, rankings, target weights, and BUY/HOLD/SELL diff."""
    last_idx = len(close_df) - 1
    as_of_date = close_df.index[last_idx].date()
    tradable_syms = [c for c in close_df.columns if c not in ETFS]

    bench_close = float(close_df[BENCHMARK].iloc[last_idx])
    bench_sma200 = float(close_df[BENCHMARK].iloc[last_idx - 199 : last_idx + 1].mean())
    risk_on = bench_close > bench_sma200
    bench_gap_pct = ((bench_close / bench_sma200) - 1.0) * 100.0

    # Strict B_VOLADJ_MOM10_LIQ scoring (skipping last 5 trading days)
    end_i = last_idx - 5
    c_now = close_df.iloc[last_idx][tradable_syms]
    c_end = close_df.iloc[end_i][tradable_syms]
    c_6m = close_df.iloc[end_i - 126][tradable_syms]
    c_12m = close_df.iloc[end_i - 252][tradable_syms]
    sma_200 = close_df.iloc[last_idx - 199 : last_idx + 1][tradable_syms].mean()

    ret_6m = (c_end / c_6m) - 1.0
    ret_12m = (c_end / c_12m) - 1.0
    blend_ret = 0.5 * ret_6m + 0.5 * ret_12m

    daily_rets = close_df.iloc[last_idx - 126 : last_idx + 1][tradable_syms].pct_change().dropna(how="all")
    ann_vol = daily_rets.std() * math.sqrt(252.0)

    valid = (c_now > sma_200) & (blend_ret > 0) & (ann_vol > 0.05) & c_now.notna() & c_12m.notna()
    scores = (blend_ret[valid] / ann_vol[valid]).dropna().sort_values(ascending=False)
    ranked = list(scores.index)

    rank_map = {sym: r + 1 for r, sym in enumerate(ranked)}
    leaderboard = []
    for sym in ranked[:15]:
        leaderboard.append({
            "rank": rank_map[sym],
            "symbol": sym,
            "score": round(float(scores.loc[sym]), 2),
            "blend_pct": round(float(blend_ret.loc[sym]) * 100.0, 1),
            "vol_pct": round(float(ann_vol.loc[sym]) * 100.0, 1),
            "close": round(float(c_now.loc[sym]), 2),
        })

    eq_holdings = [h for h in current_holdings if h not in ETFS]
    target_rows: List[Dict[str, object]] = []
    sells: List[str] = []

    if not risk_on or not ranked:
        sells = list(eq_holdings)
        liq_px = float(close_df[LIQUID_ETF].iloc[last_idx]) if LIQUID_ETF in close_df.columns else 1000.0
        liq_val = capital * CASH_BUFFER
        target_rows.append({
            "action": "HOLD" if LIQUID_ETF in current_holdings else "BUY",
            "symbol": LIQUID_ETF,
            "rank": 0,
            "weight_pct": 100.0,
            "close": round(liq_px, 2),
            "alloc_rs": round(liq_val, 0),
            "est_qty": int(liq_val // liq_px) if liq_px > 0 else 0,
        })
    else:
        kept = [s for s in eq_holdings if s in ranked[:HOLD_BUFFER_RANK]]
        selected = list(kept[:TOP_N])
        for s in ranked:
            if len(selected) >= TOP_N:
                break
            if s not in selected:
                selected.append(s)

        sells = [s for s in current_holdings if s not in selected]
        inv_v = 1.0 / ann_vol.loc[selected].clip(lower=VOL_FLOOR)
        weights = inv_v / inv_v.sum()

        for sym in selected:
            w = float(weights.loc[sym])
            px = float(c_now.loc[sym])
            alloc = capital * CASH_BUFFER * w
            target_rows.append({
                "action": "HOLD" if sym in eq_holdings else "BUY",
                "symbol": sym,
                "rank": rank_map[sym],
                "weight_pct": round(w * 100.0, 2),
                "close": round(px, 2),
                "alloc_rs": round(alloc, 0),
                "est_qty": int(alloc // px) if px > 0 else 0,
            })
        target_rows.sort(key=lambda r: (0 if r["action"] == "BUY" else 1, int(r["rank"])))

    return {
        "as_of_date": str(as_of_date),
        "regime": "RISK-ON (EQUITIES)" if risk_on else "RISK-OFF (100% LIQUIDBEES)",
        "risk_on": risk_on,
        "bench_close": round(bench_close, 2),
        "bench_sma200": round(bench_sma200, 2),
        "bench_gap_pct": round(bench_gap_pct, 2),
        "eligible_count": len(ranked),
        "capital": capital,
        "current_holdings": current_holdings,
        "sells": sells,
        "targets": target_rows,
        "leaderboard": leaderboard,
    }


def format_console_report(plan: Dict[str, object]) -> str:
    lines = [
        "=" * 78,
        f"B_VOLADJ_MOM10_LIQ MONTHLY CNC REBALANCE PLAN | As of {plan['as_of_date']}",
        f"Regime : {plan['regime']}  (NIFTYBEES {plan['bench_close']} vs SMA200 {plan['bench_sma200']} | {plan['bench_gap_pct']:+.2f}%)",
        f"Capital: Rs {plan['capital']:,.0f} | Eligible Stocks: {plan['eligible_count']}",
        "=" * 78,
    ]
    if plan["sells"]:
        lines.append("SELL / EXIT NEXT OPEN: " + ", ".join(plan["sells"]))
    else:
        lines.append("SELL / EXIT NEXT OPEN: None")

    lines.append("\n--- TARGET PORTFOLIO (EXECUTE AT NEXT MORNING OPEN) ---")
    lines.append(f"{'ACT':<5} {'SYMBOL':<12} {'RANK':>4} {'WT%':>6} {'CLOSE':>9} {'ALLOC(Rs)':>10} {'QTY':>6}")
    for r in plan["targets"]:
        rk = "-" if r["rank"] == 0 else str(r["rank"])
        lines.append(
            f"{r['action']:<5} {r['symbol']:<12} {rk:>4} {r['weight_pct']:>6.2f} "
            f"{r['close']:>9.2f} {r['alloc_rs']:>10,.0f} {r['est_qty']:>6}"
        )

    lines.append("\n--- TOP 15 VOL-ADJUSTED MOMENTUM LEADERBOARD ---")
    lines.append(f"{'RK':>2} {'SYMBOL':<12} {'SCORE':>6} {'BLEND%':>7} {'VOL%':>6} {'CLOSE':>9}")
    for r in plan["leaderboard"]:
        lines.append(
            f"{r['rank']:>2} {r['symbol']:<12} {r['score']:>6.2f} "
            f"{r['blend_pct']:>7.1f} {r['vol_pct']:>6.1f} {r['close']:>9.2f}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def format_telegram_message(plan: Dict[str, object]) -> str:
    icon = "🟢" if plan["risk_on"] else "🔴"
    lines = [
        f"{icon} <b>CNC Monthly Rebalance (B_VOLADJ_MOM10_LIQ)</b>",
        f"Date: <b>{plan['as_of_date']}</b> | Cap: <b>₹{plan['capital']:,.0f}</b>",
        f"Regime: <b>{plan['regime']}</b>",
        f"NIFTYBEES: {plan['bench_close']} vs SMA200 {plan['bench_sma200']} ({plan['bench_gap_pct']:+.2f}%)",
        "",
    ]

    if plan["sells"]:
        lines.append("🔴 <b>SELL (Next Open):</b> " + ", ".join(plan["sells"]))
    else:
        lines.append("⚪ <b>SELL:</b> None")

    buys = [r for r in plan["targets"] if r["action"] == "BUY"]
    holds = [r for r in plan["targets"] if r["action"] == "HOLD"]

    if buys:
        lines.append("\n🟢 <b>BUY (Next Open):</b>")
        for r in buys:
            rk = "" if r["rank"] == 0 else f"#{r['rank']} "
            lines.append(f"• <b>{r['symbol']}</b> {rk}| {r['weight_pct']:.1f}% | ~{r['est_qty']} qty @ ₹{r['close']}")

    if holds:
        lines.append("\n🔵 <b>HOLD (Rebalance Wt):</b>")
        for r in holds:
            rk = "" if r["rank"] == 0 else f"#{r['rank']} "
            lines.append(f"• <b>{r['symbol']}</b> {rk}| {r['weight_pct']:.1f}% | ~{r['est_qty']} qty @ ₹{r['close']}")

    lines.append("\n<i>Execute via Angel One CNC at next market open.</i>")
    return "\n".join(lines)


def send_telegram(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        logger.info("TELEGRAM_BOT_TOKEN or TELEGRAM_ID not set; skipping Telegram alert.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            ok = resp.status == 200
            logger.info("Telegram alert sent (HTTP %d).", resp.status)
            return ok
    except urllib.error.URLError as exc:
        logger.error("Failed to send Telegram alert: %s", exc)
        return False


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=300)
    data = {
        BENCHMARK: 250.0 + np.linspace(0, 40, 300),
        LIQUID_ETF: np.full(300, 1000.0),
    }
    for k in range(15):
        drift = 0.0005 + 0.0002 * k
        noise = rng.normal(0, 0.012, size=300)
        data[f"SYM{k:02d}"] = 100.0 * np.exp(np.cumsum(drift + noise))

    df = pd.DataFrame(data, index=dates)
    plan = generate_rebalance_plan(df, ["SYM00", "SYM14"], 500_000.0)
    assert plan["risk_on"] is True
    assert len(plan["targets"]) == 10
    assert abs(sum(r["weight_pct"] for r in plan["targets"]) - 100.0) < 0.15
    assert is_last_weekday_of_month(dt.date(2026, 12, 31)) is True
    assert is_last_weekday_of_month(dt.date(2026, 12, 30)) is False
    print(format_console_report(plan))
    print("SELF-TEST PASSED: B_VOLADJ_MOM10_LIQ monthly scanner verified.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="B_VOLADJ_MOM10_LIQ Live Monthly CNC Rebalance Scanner")
    ap.add_argument("--capital", type=float, default=500_000.0, help="Portfolio capital in INR (default: 500000)")
    ap.add_argument("--holdings", type=str, default="", help="Comma-separated current holdings (overrides JSON)")
    ap.add_argument("--holdings-file", type=Path, default=Path("cnc_holdings.json"), help="JSON file of current holdings")
    ap.add_argument("--only-if-month-end", action="store_true", help="Exit cleanly unless today (IST) is last weekday of month")
    ap.add_argument("--no-telegram", action="store_true", help="Skip sending Telegram alert")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test and exit")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    if args.only_if_month_end and not is_last_weekday_of_month():
        logger.info("Not the last weekday of the month (IST). Skipping scheduled rebalance scan.")
        return

    current_holdings = load_holdings(args.holdings, args.holdings_file)
    close_df = fetch_daily_closes(UNIVERSE)
    plan = generate_rebalance_plan(close_df, current_holdings, args.capital)

    report = format_console_report(plan)
    print(report)

    if not args.no_telegram:
        send_telegram(format_telegram_message(plan))


if __name__ == "__main__":
    main()
