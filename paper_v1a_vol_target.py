#!/usr/bin/env python3
"""
V1A_VOL_TARGET — Automated Paper-Trading Engine (NIFTY 500 CNC)
===============================================================
Rules:
  - Universe      : NIFTY 500 (ind_nifty500list.csv) + NIFTYBEES + LIQUIDBEES
  - Regime Gate   : NIFTYBEES > SMA200 -> Equities, else 100% LIQUIDBEES
  - Score         : (0.5 * 6m_ret + 0.5 * 12m_ret) / 6m_ann_vol (skip last 5 trading days)
  - Eligibility   : Close > SMA200, blended_ret > 0, ann_vol > 5%, 20D median value >= Rs 5 Cr
  - Selection     : Top 10 equities with Top-20 hold buffer
  - Sizing        : Inverse-volatility weighted (10% vol floor)
  - Vol Target    : Continuous 18% annualized portfolio vol target (25% equity floor, 100% cap);
                    remaining weight parked in LIQUIDBEES (accruing 6.5%/yr daily yield)
  - Friction      : FY26-27 NSE CNC delivery costs + 10 bps slippage per side

Modes:
  - daily     : Marks open paper portfolio to market; auto-rebalances on month-end (or Day 1 init).
  - rebalance : Forces a rebalance immediately at latest closing prices.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import html
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf


BENCHMARK = "NIFTYBEES"
LIQUID_ETF = "LIQUIDBEES"

TOP_N = 10
HOLD_BUFFER_RANK = 20
VOL_FLOOR = 0.10
TARGET_PORT_VOL = 0.18
MIN_EQ_EXPOSURE = 0.25
MAX_EQ_EXPOSURE = 1.00
MIN_MED_VAL_INR = 5e7  # Rs 5 Cr 20-day median daily traded value
CASH_BUFFER = 0.995
LIQUIDBEES_ANN_YIELD = 0.065

# FY26-27 NSE Cash Delivery (CNC) friction
STT_RATE = 0.0010          # 0.10% per side
STAMP_BUY_RATE = 0.00015   # 0.015% buy only
EXCH_SEBI_RATE = 0.0000307 # NSE txn + SEBI fee
GST_RATE = 0.18            # 18% on exchange/SEBI fees
DP_CHARGE_SELL = 15.93     # CDSL/Angel One DP per sell order
SLIPPAGE_SIDE = 0.0010     # 10 bps per side


def is_last_weekday_of_month(day: Optional[dt.date] = None) -> bool:
    if day is None:
        ist_now = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5, minutes=30)
        day = ist_now.date()
    last_dom = calendar.monthrange(day.year, day.month)[1]
    last_wd = dt.date(day.year, day.month, last_dom)
    while last_wd.weekday() >= 5:
        last_wd -= dt.timedelta(days=1)
    return day == last_wd


def repair_close_series(c_ser: pd.Series) -> pd.Series:
    c = c_ser.astype("float64").copy()
    roll_med = c.rolling(11, center=True, min_periods=3).median()
    ratio = c / roll_med
    glitch_mask = (ratio > 2.2) | (ratio < 0.45)
    if glitch_mask.any():
        for idx in np.where(glitch_mask.values)[0]:
            med_val = float(roll_med.iloc[idx])
            if np.isfinite(med_val) and med_val > 0:
                c.iloc[idx] = med_val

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


def load_symbols(symbols_csv: str) -> List[str]:
    if not os.path.isfile(symbols_csv):
        raise FileNotFoundError(f"{symbols_csv} not found in repo root.")
    sdf = pd.read_csv(symbols_csv)
    sym_col = next((c for c in sdf.columns if "symbol" in c.lower()), sdf.columns[0])
    return sorted({str(s).strip().upper() for s in sdf[sym_col].dropna().unique() if str(s).strip()})


def fetch_market_data(
    symbols: List[str],
    chunk_size: int = 100,
    lookback_days: int = 430,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_syms = sorted(set(symbols) | {BENCHMARK})
    start_dt = (dt.date.today() - dt.timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    closes: Dict[str, pd.Series] = {}
    traded_vals: Dict[str, pd.Series] = {}

    for i in range(0, len(all_syms), chunk_size):
        batch = all_syms[i : i + chunk_size]
        tickers = [f"{s}.NS" for s in batch]
        raw = yf.download(
            tickers,
            start=start_dt,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw is None or raw.empty:
            continue
        for sym, tkr in zip(batch, tickers):
            try:
                if isinstance(raw.columns, pd.MultiIndex) and tkr in raw.columns.get_level_values(0):
                    sub = raw[tkr]
                elif len(batch) == 1:
                    sub = raw
                else:
                    continue
                if "Close" not in sub or "Volume" not in sub:
                    continue
                c = pd.to_numeric(sub["Close"], errors="coerce").dropna()
                if len(c) < 260:
                    continue
                c_clean = repair_close_series(c)
                ret = c_clean.pct_change()
                if (ret > 1.50).any() or (ret < -0.60).any():
                    continue
                v = pd.to_numeric(sub["Volume"], errors="coerce").reindex(c_clean.index).fillna(0.0)
                closes[sym] = c_clean
                traded_vals[sym] = c_clean * v
            except Exception:
                continue

    close_df = pd.DataFrame(closes).sort_index().ffill()
    close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
    val_df = pd.DataFrame(traded_vals).reindex(close_df.index).fillna(0.0)

    if BENCHMARK not in close_df.columns:
        raise RuntimeError(f"Benchmark {BENCHMARK} missing from Yahoo Finance download.")
    return close_df, val_df


def compute_target_portfolio(
    close_df: pd.DataFrame,
    val_df: pd.DataFrame,
    current_eq_holdings: List[str],
) -> dict:
    last_idx = len(close_df) - 1
    as_of = str(close_df.index[last_idx].date())
    tradable = [c for c in close_df.columns if c != BENCHMARK]

    bench_c = float(close_df[BENCHMARK].iloc[last_idx])
    bench_sma200 = float(close_df[BENCHMARK].iloc[last_idx - 199 : last_idx + 1].mean())
    risk_on = bench_c > bench_sma200

    # Skip-5-day 6m/12m blended momentum / 6m annualized vol
    end_i = last_idx - 5
    c_now = close_df.iloc[last_idx][tradable]
    c_end = close_df.iloc[end_i][tradable]
    c_6m = close_df.iloc[end_i - 126][tradable]
    c_12m = close_df.iloc[end_i - 252][tradable]
    sma200 = close_df.iloc[last_idx - 199 : last_idx + 1][tradable].mean()
    med_val20 = val_df.iloc[last_idx - 19 : last_idx + 1][tradable].median()

    ret_6m = (c_end / c_6m) - 1.0
    ret_12m = (c_end / c_12m) - 1.0
    blend_ret = 0.5 * ret_6m + 0.5 * ret_12m

    rets_126 = close_df.iloc[last_idx - 126 : last_idx + 1][tradable].pct_change().dropna(how="all")
    ann_vol = rets_126.std() * math.sqrt(252.0)

    valid = (
        (c_now > sma200)
        & (blend_ret > 0.0)
        & (ann_vol > 0.05)
        & (med_val20 >= MIN_MED_VAL_INR)
        & c_now.notna()
        & c_12m.notna()
    )
    scores = (blend_ret[valid] / ann_vol[valid]).dropna().sort_values(ascending=False)
    ranked = list(scores.index)
    rank_map = {s: r + 1 for r, s in enumerate(ranked)}

    if not risk_on or not ranked:
        return {
            "as_of": as_of,
            "risk_on": False,
            "bench_close": round(bench_c, 2),
            "bench_sma200": round(bench_sma200, 2),
            "port_vol_ann": 0.0,
            "eq_exposure": 0.0,
            "liquid_weight": 1.0,
            "weights": {},
            "ranks": {},
            "eligible": len(ranked),
        }

    # Top 10 with Top-20 hold buffer
    kept = [s for s in current_eq_holdings if s in ranked[:HOLD_BUFFER_RANK]]
    selected = list(kept[:TOP_N])
    for s in ranked:
        if len(selected) >= TOP_N:
            break
        if s not in selected:
            selected.append(s)

    # Inverse-vol raw equity weights
    inv_v = 1.0 / ann_vol.loc[selected].clip(lower=VOL_FLOOR)
    raw_w = inv_v / inv_v.sum()

    # Continuous 18% portfolio vol target (trailing 63-day covariance of selected basket)
    rets_63 = close_df.iloc[last_idx - 63 : last_idx + 1][selected].pct_change().dropna()
    if len(rets_63) >= 20:
        cov_ann = rets_63.cov().values * 252.0
        w_vec = raw_w.values
        port_var = float(w_vec @ cov_ann @ w_vec)
        port_vol = math.sqrt(max(port_var, 1e-8))
    else:
        port_vol = TARGET_PORT_VOL

    eq_exposure = float(np.clip(TARGET_PORT_VOL / port_vol, MIN_EQ_EXPOSURE, MAX_EQ_EXPOSURE))
    scaled_weights = {s: float(raw_w.loc[s]) * eq_exposure for s in selected}
    liquid_weight = max(0.0, 1.0 - sum(scaled_weights.values()))

    return {
        "as_of": as_of,
        "risk_on": True,
        "bench_close": round(bench_c, 2),
        "bench_sma200": round(bench_sma200, 2),
        "port_vol_ann": round(port_vol * 100.0, 2),
        "eq_exposure": round(eq_exposure, 4),
        "liquid_weight": round(liquid_weight, 4),
        "weights": scaled_weights,
        "ranks": {s: rank_map[s] for s in selected},
        "eligible": len(ranked),
    }


def calc_buy_cost(notional: float) -> float:
    exch = notional * EXCH_SEBI_RATE
    return notional * (STT_RATE + STAMP_BUY_RATE + SLIPPAGE_SIDE) + exch * (1.0 + GST_RATE)


def calc_sell_cost(notional: float) -> float:
    exch = notional * EXCH_SEBI_RATE
    return notional * (STT_RATE + SLIPPAGE_SIDE) + exch * (1.0 + GST_RATE) + DP_CHARGE_SELL


def load_or_init_state(state_path: Path, initial_capital: float, as_of: str) -> Tuple[dict, bool]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8")), False
    state = {
        "created_date": as_of,
        "last_mtm_date": as_of,
        "last_rebalance_date": None,
        "initial_capital": initial_capital,
        "cash_inr": initial_capital,
        "liquidbees_inr": 0.0,
        "holdings": {},  # sym -> {"qty": int, "avg_cost": float, "last_price": float}
        "realized_pnl_inr": 0.0,
        "total_friction_inr": 0.0,
        "peak_nav_inr": initial_capital,
    }
    return state, True


def accrue_liquidbees_yield(state: dict, as_of: str) -> float:
    prev_d = dt.date.fromisoformat(state["last_mtm_date"])
    cur_d = dt.date.fromisoformat(as_of)
    cal_days = max(0, (cur_d - prev_d).days)
    if cal_days <= 0 or state["liquidbees_inr"] <= 0:
        return 0.0
    interest = state["liquidbees_inr"] * ((1.0 + LIQUIDBEES_ANN_YIELD) ** (cal_days / 365.0) - 1.0)
    state["liquidbees_inr"] += interest
    return interest


def mark_to_market(state: dict, close_df: pd.DataFrame) -> float:
    last_prices = close_df.iloc[-1]
    eq_val = 0.0
    for sym, pos in state["holdings"].items():
        if sym in last_prices.index and np.isfinite(last_prices[sym]):
            pos["last_price"] = float(last_prices[sym])
        eq_val += pos["qty"] * pos["last_price"]
    nav = state["cash_inr"] + state["liquidbees_inr"] + eq_val
    state["peak_nav_inr"] = max(state["peak_nav_inr"], nav)
    return nav


def execute_rebalance(
    state: dict,
    plan: dict,
    close_df: pd.DataFrame,
) -> List[dict]:
    as_of = plan["as_of"]
    last_prices = close_df.iloc[-1]
    trades: List[dict] = []

    # 1. Move LIQUIDBEES back to cash pool before resizing
    state["cash_inr"] += state["liquidbees_inr"]
    state["liquidbees_inr"] = 0.0

    nav = mark_to_market(state, close_df)
    target_weights: Dict[str, float] = plan["weights"]

    # 2. Compute target shares for every target symbol
    target_qty: Dict[str, int] = {}
    for sym, w in target_weights.items():
        px = float(last_prices[sym])
        alloc = nav * CASH_BUFFER * w
        target_qty[sym] = int(alloc // px) if px > 0 else 0

    # 3. Execute SELLS (exits & trims) first to free cash
    for sym in list(state["holdings"].keys()):
        pos = state["holdings"][sym]
        cur_q = int(pos["qty"])
        tgt_q = int(target_qty.get(sym, 0))
        if cur_q > tgt_q:
            sell_q = cur_q - tgt_q
            px = float(last_prices[sym]) if sym in last_prices.index else float(pos["last_price"])
            notional = sell_q * px
            cost = calc_sell_cost(notional)
            proceeds = notional - cost
            pnl = (px - pos["avg_cost"]) * sell_q - cost

            state["cash_inr"] += proceeds
            state["realized_pnl_inr"] += pnl
            state["total_friction_inr"] += cost
            trades.append({
                "Date": as_of,
                "Action": "SELL" if tgt_q == 0 else "TRIM",
                "Symbol": sym,
                "Qty": sell_q,
                "Price": round(px, 2),
                "Notional_INR": round(notional, 2),
                "Friction_INR": round(cost, 2),
                "Realized_PnL_INR": round(pnl, 2),
            })
            if tgt_q == 0:
                del state["holdings"][sym]
            else:
                pos["qty"] = tgt_q
                pos["last_price"] = px

    # 4. Execute BUYS (new entries & adds)
    for sym, tgt_q in target_qty.items():
        cur_q = int(state["holdings"].get(sym, {}).get("qty", 0))
        if tgt_q > cur_q:
            buy_q = tgt_q - cur_q
            px = float(last_prices[sym])
            # Cap buy_q to available cash
            while buy_q > 0 and (buy_q * px + calc_buy_cost(buy_q * px)) > state["cash_inr"]:
                buy_q -= 1
            if buy_q <= 0:
                continue
            notional = buy_q * px
            cost = calc_buy_cost(notional)
            state["cash_inr"] -= (notional + cost)
            state["total_friction_inr"] += cost

            if sym in state["holdings"]:
                old_q = state["holdings"][sym]["qty"]
                old_c = state["holdings"][sym]["avg_cost"]
                new_avg = ((old_q * old_c) + notional + cost) / (old_q + buy_q)
                state["holdings"][sym]["qty"] = old_q + buy_q
                state["holdings"][sym]["avg_cost"] = new_avg
                state["holdings"][sym]["last_price"] = px
            else:
                state["holdings"][sym] = {
                    "qty": buy_q,
                    "avg_cost": (notional + cost) / buy_q,
                    "last_price": px,
                }
            trades.append({
                "Date": as_of,
                "Action": "BUY" if cur_q == 0 else "ADD",
                "Symbol": sym,
                "Qty": buy_q,
                "Price": round(px, 2),
                "Notional_INR": round(notional, 2),
                "Friction_INR": round(cost, 2),
                "Realized_PnL_INR": 0.0,
            })

    # 5. Park remaining idle cash into LIQUIDBEES
    if state["cash_inr"] > 0:
        state["liquidbees_inr"] = state["cash_inr"]
        state["cash_inr"] = 0.0

    state["last_rebalance_date"] = as_of
    return trades


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3900], "parse_mode": "HTML"},
            timeout=15,
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"Telegram alert failed: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser(description="V1A_VOL_TARGET Paper-Trading Engine")
    ap.add_argument("--symbols-csv", type=str, default="ind_nifty500list.csv")
    ap.add_argument("--capital", type=float, default=500000.0)
    ap.add_argument("--mode", choices=["daily", "rebalance"], default="daily")
    ap.add_argument("--state-file", type=Path, default=Path("paper_v1a_state.json"))
    ap.add_argument("--equity-csv", type=Path, default=Path("paper_v1a_equity.csv"))
    ap.add_argument("--trades-csv", type=Path, default=Path("paper_v1a_trades.csv"))
    args = ap.parse_args()

    symbols = load_symbols(args.symbols_csv)
    close_df, val_df = fetch_market_data(symbols)
    as_of = str(close_df.index[-1].date())

    state, is_new = load_or_init_state(args.state_file, args.capital, as_of)
    accrued = accrue_liquidbees_yield(state, as_of)

    should_rebalance = (
        args.mode == "rebalance"
        or is_new
        or (is_last_weekday_of_month() and state.get("last_rebalance_date") != as_of)
    )

    plan = compute_target_portfolio(close_df, val_df, list(state["holdings"].keys()))
    trades: List[dict] = []
    if should_rebalance:
        trades = execute_rebalance(state, plan, close_df)

    nav = mark_to_market(state, close_df)
    state["last_mtm_date"] = as_of
    tot_ret_pct = ((nav / state["initial_capital"]) - 1.0) * 100.0
    dd_pct = ((nav / state["peak_nav_inr"]) - 1.0) * 100.0
    eq_val = sum(p["qty"] * p["last_price"] for p in state["holdings"].values())

    # Save state
    args.state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Append equity curve snapshot
    eq_row = pd.DataFrame([{
        "Date": as_of,
        "NAV_INR": round(nav, 2),
        "Total_Ret_Pct": round(tot_ret_pct, 2),
        "DD_Pct": round(dd_pct, 2),
        "Equity_INR": round(eq_val, 2),
        "LiquidBees_INR": round(state["liquidbees_inr"], 2),
        "Holdings_Count": len(state["holdings"]),
        "Regime_ON": plan["risk_on"],
        "Target_Eq_Exp": plan["eq_exposure"],
        "Rebalanced": should_rebalance,
    }])
    if args.equity_csv.exists():
        old_eq = pd.read_csv(args.equity_csv)
        eq_df = pd.concat([old_eq, eq_row], ignore_index=True).drop_duplicates(subset=["Date"], keep="last")
    else:
        eq_df = eq_row
    eq_df.to_csv(args.equity_csv, index=False)

    # Append trades
    if trades:
        t_df = pd.DataFrame(trades)
        if args.trades_csv.exists():
            old_t = pd.read_csv(args.trades_csv)
            t_df = pd.concat([old_t, t_df], ignore_index=True)
        t_df.to_csv(args.trades_csv, index=False)

    # Console & Telegram report
    regime_lbl = "RISK-ON" if plan["risk_on"] else "RISK-OFF (100% LIQUIDBEES)"
    lines = [
        f"<b>V1A_VOL_TARGET Paper Portfolio ({as_of})</b>",
        f"NAV: <b>Rs {nav:,.0f}</b> ({tot_ret_pct:+.2f}%) | DD: {dd_pct:.2f}%",
        f"Regime: <b>{regime_lbl}</b> (NIFTYBEES {plan['bench_close']} vs SMA200 {plan['bench_sma200']})",
        f"Allocation: Equities Rs {eq_val:,.0f} ({eq_val/nav*100:.1f}%) | LIQUIDBEES Rs {state['liquidbees_inr']:,.0f} ({state['liquidbees_inr']/nav*100:.1f}%)",
        f"Basket Vol: {plan['port_vol_ann']}% -> Target Exposure: {plan['eq_exposure']*100:.1f}% | Friction Paid: Rs {state['total_friction_inr']:,.0f}",
    ]
    if accrued > 0:
        lines.append(f"LIQUIDBEES Yield Accrued: +Rs {accrued:,.2f}")

    if trades:
        lines.append("\n<b>REBALANCE TRADES EXECUTED:</b>")
        for t in trades:
            pnl_s = f" | PnL Rs {t['Realized_PnL_INR']:+,.0f}" if t["Action"] in ("SELL", "TRIM") else ""
            lines.append(f"• {t['Action']} <b>{html.escape(t['Symbol'])}</b>: {t['Qty']} @ Rs {t['Price']}{pnl_s}")

    if state["holdings"]:
        lines.append("\n<b>CURRENT PAPER HOLDINGS:</b>")
        for sym, pos in sorted(state["holdings"].items()):
            u_pnl = (pos["last_price"] - pos["avg_cost"]) / pos["avg_cost"] * 100.0
            wt = (pos["qty"] * pos["last_price"]) / nav * 100.0
            lines.append(f"• <b>{html.escape(sym)}</b>: {pos['qty']} qty @ Rs {pos['last_price']:.2f} ({u_pnl:+.1f}% | {wt:.1f}%)")

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram(msg)


if __name__ == "__main__":
    main()
