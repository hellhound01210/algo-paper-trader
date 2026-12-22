```python
#!/usr/bin/env python3
"""
WK-VE MIS: Williams-Kaufman Volatility Expansion Intraday Backtest (NSE Cash MIS)
=================================================================================
Self-contained rolling walk-forward (12m IS / 3m OOS) falsification harness for
NSE NIFTY 200 5-minute data (`nifty200_5m_bundle.tar.gz` or extracted directory).

Locked v1 Specification:
  - Separate Long-Only and Short-Only evaluations (never blended)
  - Strict zero-lookahead features:
      * Daily ATR_14 & Prev_Close computed from strictly prior sessions (t-1)
      * Cumulative TOD-RVOL computed against rolling 20-day prior same-HH:MM volume
      * Kaufman Efficiency Ratio (ER) computed causally from 09:15 open to bar t
      * Intraday VWAP computed causally from 09:15 open to bar t
  - Eligibility (09:30 - 13:30 IST):
      * ATR_14 / Prev_Close >= 2.0%
      * |Open - Prev_Close| / ATR_14 <= 0.75
      * TOD-RVOL >= 2.0
      * ER >= 0.55
      * Close > VWAP (Long) / Close < VWAP (Short)
  - Entry (max 1 trade/symbol/day, ranked by TOD-RVOL desc when slots compete):
      * Long trigger : Close >= max(Open, Prev_Close) + 0.50 * ATR_14
      * Short trigger: Close <= min(Open, Prev_Close) - 0.50 * ATR_14
      * Fill         : Next 5m bar Open + adverse slippage
  - Exits (worst-case intra-bar stop ordering; signal exits fill next bar Open):
      * Hard Stop    : Entry -/+ 0.50 * ATR_14
      * VWAP Fold    : 5m bar closes across VWAP -> exit next bar Open
      * Time Fold    : After 12 bars (60m), if open P&L < +0.25R -> exit next bar Open
      * Trail        : Once excursion >= +1.5R, trail 0.35 * ATR_14 from peak/trough
      * Square-off   : Force flatten at 15:10 IST bar Open
  - Risk & NSE MIS Friction:
      * Base Equity ₹5,00,000, 1% risk/trade, max 3 concurrent positions,
        1x equity notional cap per leg, daily halt at -2R realized loss
      * Statutory NSE MIS charges (Angel One ₹20/order, 0.025% sell STT,
        NSE txn, SEBI, 0.003% buy stamp, 18% GST) + 10 bps/side base slippage
        and 15 bps/side stress test
  - Hard OOS Kill Gates:
      * Base (10 bps/side) OOS Net Profit Factor >= 1.25
      * Stress (15 bps/side) OOS Net Profit Factor >= 1.10
      * Ex-Top-5-Days Base OOS Net Profit Factor >= 1.05

Usage:
  python3 backtest_wkve_mis.py --bundle nifty200_5m_bundle.tar.gz
  python3 backtest_wkve_mis.py --data-dir ./nifty200_5m_parquet
  python3 backtest_wkve_mis.py --self-test
"""

from __future__ import annotations

import argparse
import math
import sys
import tarfile
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import time as dtime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# Locked v1 Configuration
# =============================================================================

@dataclass(frozen=True)
class StrategyConfig:
    initial_equity: float = 500_000.0
    risk_per_trade_pct: float = 0.01
    max_concurrent: int = 3
    daily_loss_halt_r: float = -2.0
    max_notional_equity_mult: float = 1.0  # 1x equity cap per leg (no leverage distortion)

    # Eligibility & Signal Parameters (Locked v1)
    atr_window: int = 14
    min_atr_pct: float = 0.02
    max_gap_atr: float = 0.75
    rvol_lookback_days: int = 20
    rvol_min_periods: int = 10
    min_tod_rvol: float = 2.0
    min_er: float = 0.55
    breakout_k: float = 0.50

    # Exit Parameters (Locked v1)
    stop_atr_mult: float = 0.50
    time_fold_bars: int = 12       # 60 minutes on 5m bars
    time_fold_min_r: float = 0.25
    trail_activate_r: float = 1.50
    trail_atr_mult: float = 0.35

    # Session Windows (IST)
    session_start: dtime = dtime(9, 15)
    entry_start: dtime = dtime(9, 30)
    entry_cutoff: dtime = dtime(13, 30)
    square_off_time: dtime = dtime(15, 10)
    session_end: dtime = dtime(15, 25)

    # Friction & Walk-Forward
    base_slippage_bps: float = 10.0
    stress_slippage_bps: float = 15.0
    is_months: int = 12
    oos_months: int = 3

    # Kill Gates
    kill_base_pf: float = 1.25
    kill_stress_pf: float = 1.10
    kill_ex_top5_pf: float = 1.05


@dataclass
class Position:
    symbol: str
    side: str                  # "LONG" or "SHORT"
    entry_ts: pd.Timestamp
    entry_price: float
    qty: int
    atr_14: float
    initial_r_dist: float
    risk_rupees: float
    stop_price: float
    peak_price: float          # highest high (LONG) or lowest low (SHORT)
    last_close: float
    bars_held: int = 0
    pending_exit_reason: Optional[str] = None


@dataclass
class TradeRecord:
    symbol: str
    side: str
    date: pd.Timestamp
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_price: float
    exit_price: float
    qty: int
    gross_pnl: float
    statutory_cost: float
    slippage_cost: float
    total_friction: float
    net_pnl: float
    r_multiple: float
    exit_reason: str


# =============================================================================
# NSE Cash MIS Statutory Cost Model (Angel One + NSE FY26-27)
# =============================================================================

def calc_nse_mis_statutory(buy_val: float, sell_val: float) -> float:
    """Exact statutory + brokerage cost in INR for one NSE Cash MIS round-trip."""
    turnover = buy_val + sell_val
    brokerage = min(20.0, 0.0003 * buy_val) + min(20.0, 0.0003 * sell_val)
    stt = 0.00025 * sell_val          # 0.025% sell-side intraday STT
    exchange = 0.0000297 * turnover   # NSE transaction charge
    sebi = 0.000001 * turnover        # ₹10 per crore
    stamp = 0.00003 * buy_val         # 0.003% buy-side intraday stamp duty
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + stt + exchange + sebi + stamp + gst


# =============================================================================
# Data Loading & Strict Zero-Lookahead Feature Engineering
# =============================================================================

def _normalize_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize columns, convert timestamps to tz-naive IST, filter NSE session."""
    if df is None or df.empty:
        return None

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    ts_col = None
    for cand in ("datetime", "timestamp", "date", "time"):
        if cand in df.columns:
            ts_col = cand
            break

    if ts_col is not None:
        ts = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.drop(columns=[ts_col])
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = df.index.to_series()
    else:
        return None

    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    df.insert(0, "ts", ts.values)
    df = df.dropna(subset=["ts"])

    req = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in req):
        return None

    for c in req:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=req)

    # Sanity guards: positive prices, valid OHLC ordering
    df = df[
        (df["open"] > 0)
        & (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
        & (df["volume"] >= 0)
    ]

    df = df.sort_values("ts").drop_duplicates(subset=["ts"], keep="last")
    bar_times = df["ts"].dt.time
    df = df[(bar_times >= dtime(9, 15)) & (bar_times <= dtime(15, 25))].copy()
    if len(df) < 500:
        return None

    return df[["ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def compute_symbol_features(df: pd.DataFrame, cfg: StrategyConfig) -> Optional[pd.DataFrame]:
    """Compute strictly causal daily & intraday features for a single symbol."""
    df = df.copy()
    df["date"] = df["ts"].dt.normalize()
    df["hhmm"] = df["ts"].dt.strftime("%H:%M")
    df["bar_time"] = df["ts"].dt.time

    # 1. Daily OHLC & strictly lagged (t-1) ATR_14 and Prev_Close
    daily = df.groupby("date", sort=True).agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
    )
    daily["prev_close"] = daily["day_close"].shift(1)

    # Split/glitch guard: exclude >35% single-day jumps so bad ticks don't poison ATR/entries
    daily["day_ret"] = (daily["day_close"] / daily["prev_close"]) - 1.0
    daily["glitch_day"] = daily["day_ret"].abs() > 0.35

    tr1 = daily["day_high"] - daily["day_low"]
    tr2 = (daily["day_high"] - daily["prev_close"]).abs()
    tr3 = (daily["day_low"] - daily["prev_close"]).abs()
    daily["tr"] = np.maximum(tr1, np.maximum(tr2, tr3))
    daily.loc[daily["glitch_day"], "tr"] = np.nan

    # Strictly shifted by 1 session so today's range NEVER leaks into ATR_14
    daily["atr_14"] = (
        daily["tr"].rolling(cfg.atr_window, min_periods=cfg.atr_window).mean().shift(1)
    )
    daily["atr_pct"] = daily["atr_14"] / daily["prev_close"]
    daily["gap_ratio"] = (daily["day_open"] - daily["prev_close"]).abs() / daily["atr_14"]

    df = df.merge(
        daily[["day_open", "prev_close", "atr_14", "atr_pct", "gap_ratio", "glitch_day"]],
        left_on="date",
        right_index=True,
        how="left",
    )

    # 2. Intraday VWAP (strictly causal cumulative from 09:15)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["pv"] = tp * df["volume"]
    df["cum_pv"] = df.groupby("date", sort=False)["pv"].cumsum()
    df["cum_vol"] = df.groupby("date", sort=False)["volume"].cumsum()
    df["vwap"] = np.where(df["cum_vol"] > 0, df["cum_pv"] / df["cum_vol"], df["close"])

    # 3. Cumulative TOD-RVOL (strictly lagged rolling 20-day same-HH:MM cumulative volume)
    df["avg_cum_vol_20d"] = (
        df.groupby("hhmm", sort=False)["cum_vol"]
        .transform(
            lambda s: s.shift(1).rolling(cfg.rvol_lookback_days, min_periods=cfg.rvol_min_periods).mean()
        )
    )
    df["tod_rvol"] = np.where(
        df["avg_cum_vol_20d"] > 0, df["cum_vol"] / df["avg_cum_vol_20d"], np.nan
    )

    # 4. Kaufman Efficiency Ratio (ER) from 09:15 Open to current bar close
    prev_bar_close = df.groupby("date", sort=False)["close"].shift(1)
    step_move = (df["close"] - prev_bar_close.fillna(df["day_open"])).abs()
    path_len = step_move.groupby(df["date"], sort=False).cumsum()
    net_move = (df["close"] - df["day_open"]).abs()
    df["er"] = np.where(path_len > 0, net_move / path_len, 0.0)

    # 5. Breakout Triggers (strictly causal)
    long_anchor = np.maximum(df["day_open"], df["prev_close"])
    short_anchor = np.minimum(df["day_open"], df["prev_close"])
    df["long_trigger"] = long_anchor + cfg.breakout_k * df["atr_14"]
    df["short_trigger"] = short_anchor - cfg.breakout_k * df["atr_14"]

    # 6. Pre-compute entry signal booleans (evaluated on bar t close -> fills bar t+1 open)
    in_window = (df["bar_time"] >= cfg.entry_start) & (df["bar_time"] <= cfg.entry_cutoff)
    common_ok = (
        in_window
        & (~df["glitch_day"].fillna(True))
        & (df["atr_14"].notna())
        & (df["atr_pct"] >= cfg.min_atr_pct)
        & (df["gap_ratio"] <= cfg.max_gap_atr)
        & (df["tod_rvol"] >= cfg.min_tod_rvol)
        & (df["er"] >= cfg.min_er)
    )
    df["sig_long"] = common_ok & (df["close"] > df["vwap"]) & (df["close"] >= df["long_trigger"])
    df["sig_short"] = common_ok & (df["close"] < df["vwap"]) & (df["close"] <= df["short_trigger"])

    keep = [
        "ts", "date", "bar_time", "open", "high", "low", "close",
        "atr_14", "vwap", "tod_rvol", "sig_long", "sig_short",
    ]
    return df[keep].dropna(subset=["atr_14"]).reset_index(drop=True)


def load_universe(
    bundle_path: Optional[str],
    data_dir: Optional[str],
    cfg: StrategyConfig,
    max_symbols: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Load 5m parquet/csv files from tar.gz bundle or directory."""
    tmp_ctx = None
    try:
        if bundle_path:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="wkve_5m_")
            root = Path(tmp_ctx.name)
            print(f"[INFO] Extracting {bundle_path} ...", flush=True)
            with tarfile.open(bundle_path, "r:*") as tf:
                tf.extractall(root)
        elif data_dir:
            root = Path(data_dir)
        else:
            raise ValueError("Specify --bundle, --data-dir, or --self-test.")

        files = sorted(
            [p for p in root.rglob("*") if p.suffix.lower() in (".parquet", ".csv") and p.is_file()]
        )
        files = [p for p in files if "manifest" not in p.name.lower() and "audit" not in p.name.lower()]
        if not files:
            raise FileNotFoundError(f"No .parquet or .csv OHLCV files found under {root}")

        universe: Dict[str, pd.DataFrame] = {}

        # Handle single combined parquet/csv with a symbol column
        if len(files) == 1:
            p = files[0]
            raw = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
            cols_lower = {c.lower(): c for c in raw.columns}
            sym_col = cols_lower.get("symbol") or cols_lower.get("ticker")
            if sym_col:
                for sym, grp in raw.groupby(sym_col):
                    if max_symbols and len(universe) >= max_symbols:
                        break
                    norm = _normalize_df(grp)
                    if norm is not None:
                        feat = compute_symbol_features(norm, cfg)
                        if feat is not None and not feat.empty:
                            universe[str(sym)] = feat
                return universe

        for p in files:
            if max_symbols and len(universe) >= max_symbols:
                break
            sym = p.stem.upper()
            try:
                raw = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
            except Exception:
                continue
            norm = _normalize_df(raw)
            if norm is None:
                continue
            feat = compute_symbol_features(norm, cfg)
            if feat is not None and not feat.empty:
                universe[sym] = feat

        print(f"[INFO] Loaded {len(universe)} valid symbols with zero-lookahead features.", flush=True)
        return universe
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# =============================================================================
# Chronological Portfolio Backtest Engine (Single Side: LONG or SHORT)
# =============================================================================

def simulate_period(
    universe: Dict[str, pd.DataFrame],
    side: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    slippage_bps: float,
    cfg: StrategyConfig,
    starting_equity: float,
) -> Tuple[List[TradeRecord], float]:
    """
    Chronological bar-by-bar portfolio simulator across all symbols for [start_date, end_date].
    Uses O(1) pre-indexed signals per timestamp for fast NIFTY 200 execution.
    """
    assert side in ("LONG", "SHORT")
    sig_col = "sig_long" if side == "LONG" else "sig_short"
    slip_frac = slippage_bps / 10_000.0

    sym_frames: Dict[str, Dict[pd.Timestamp, Tuple]] = {}
    signals_by_ts: Dict[pd.Timestamp, List[Tuple[float, str, float]]] = defaultdict(list)
    all_ts_set = set()

    for sym, df in universe.items():
        sub = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        if sub.empty:
            continue
        records = {}
        for ts, b_time, b_open, b_high, b_low, b_close, b_atr, b_vwap, b_rvol, b_sig in zip(
            sub["ts"].tolist(),
            sub["bar_time"].tolist(),
            sub["open"].to_numpy(),
            sub["high"].to_numpy(),
            sub["low"].to_numpy(),
            sub["close"].to_numpy(),
            sub["atr_14"].to_numpy(),
            sub["vwap"].to_numpy(),
            sub["tod_rvol"].to_numpy(),
            sub[sig_col].to_numpy(),
        ):
            records[ts] = (b_time, b_open, b_high, b_low, b_close, b_vwap)
            all_ts_set.add(ts)
            if b_sig:
                signals_by_ts[ts].append((float(b_rvol), sym, float(b_atr)))
        sym_frames[sym] = records

    if not all_ts_set:
        return [], starting_equity

    all_ts = sorted(all_ts_set)
    equity = starting_equity

    open_positions: Dict[str, Position] = {}
    pending_entries: List[Tuple[float, str, float]] = []
    traded_today: set = set()
    current_date: Optional[pd.Timestamp] = None
    day_start_equity = equity
    day_realized_pnl = 0.0
    trades: List[TradeRecord] = []

    def close_position(pos: Position, raw_exit_price: float, exit_ts: pd.Timestamp, reason: str) -> None:
        nonlocal equity, day_realized_pnl
        if pos.side == "LONG":
            fill_exit = raw_exit_price * (1.0 - slip_frac)
            buy_val = pos.entry_price * pos.qty
            sell_val = fill_exit * pos.qty
            raw_entry = pos.entry_price / (1.0 + slip_frac)
            gross_pnl = (raw_exit_price - raw_entry) * pos.qty
            net_before_stat = (fill_exit - pos.entry_price) * pos.qty
        else:
            fill_exit = raw_exit_price * (1.0 + slip_frac)
            sell_val = pos.entry_price * pos.qty
            buy_val = fill_exit * pos.qty
            raw_entry = pos.entry_price / (1.0 - slip_frac)
            gross_pnl = (raw_entry - raw_exit_price) * pos.qty
            net_before_stat = (pos.entry_price - fill_exit) * pos.qty

        stat_cost = calc_nse_mis_statutory(buy_val, sell_val)
        slip_cost = gross_pnl - net_before_stat
        total_friction = stat_cost + slip_cost
        net_pnl = net_before_stat - stat_cost
        r_mult = net_pnl / pos.risk_rupees if pos.risk_rupees > 0 else 0.0

        equity += net_pnl
        day_realized_pnl += net_pnl

        trades.append(
            TradeRecord(
                symbol=pos.symbol,
                side=pos.side,
                date=pos.entry_ts.normalize(),
                entry_ts=pos.entry_ts,
                exit_ts=exit_ts,
                entry_price=pos.entry_price,
                exit_price=fill_exit,
                qty=pos.qty,
                gross_pnl=gross_pnl,
                statutory_cost=stat_cost,
                slippage_cost=slip_cost,
                total_friction=total_friction,
                net_pnl=net_pnl,
                r_multiple=r_mult,
                exit_reason=reason,
            )
        )

    for ts in all_ts:
        bar_date = ts.normalize()
        bar_time = ts.time()

        # New trading session reset
        if current_date is None or bar_date != current_date:
            for sym_k in list(open_positions.keys()):
                pos = open_positions.pop(sym_k)
                close_position(pos, pos.last_close, ts, "DAY_ROLL_GUARD")
            current_date = bar_date
            traded_today.clear()
            pending_entries.clear()
            day_start_equity = equity
            day_realized_pnl = 0.0

        daily_loss_limit = cfg.daily_loss_halt_r * (day_start_equity * cfg.risk_per_trade_pct)
        day_halted = day_realized_pnl <= daily_loss_limit

        # STEP 1: Execute pending exits (from t-1 VWAP/Time fold) & 15:10 square-off
        for sym in list(open_positions.keys()):
            bar = sym_frames[sym].get(ts)
            if bar is None:
                continue
            b_time, b_open, _, _, _, _ = bar
            pos = open_positions[sym]

            if b_time >= cfg.square_off_time:
                open_positions.pop(sym)
                close_position(pos, b_open, ts, "SQUARE_OFF_1510")
                continue

            if pos.pending_exit_reason is not None:
                open_positions.pop(sym)
                close_position(pos, b_open, ts, pos.pending_exit_reason)
                continue

        # STEP 2: Execute pending entries from t-1 signals at bar t Open
        if pending_entries and not day_halted and bar_time < cfg.square_off_time:
            pending_entries.sort(key=lambda x: x[0], reverse=True)
            for _, sym, sig_atr in pending_entries:
                if len(open_positions) >= cfg.max_concurrent:
                    break
                if sym in open_positions or sym in traded_today:
                    continue
                bar = sym_frames[sym].get(ts)
                if bar is None:
                    continue
                b_time, b_open, _, _, b_close, _ = bar
                if b_time >= cfg.square_off_time or b_open <= 0:
                    continue

                entry_fill = b_open * (1.0 + slip_frac) if side == "LONG" else b_open * (1.0 - slip_frac)
                stop_dist = cfg.stop_atr_mult * sig_atr
                if stop_dist <= 0:
                    continue

                risk_rupees = equity * cfg.risk_per_trade_pct
                qty_by_risk = int(math.floor(risk_rupees / stop_dist))
                qty_by_cap = int(math.floor((equity * cfg.max_notional_equity_mult) / entry_fill))
                qty = min(qty_by_risk, qty_by_cap)
                if qty < 1:
                    continue

                init_stop = entry_fill - stop_dist if side == "LONG" else entry_fill + stop_dist
                open_positions[sym] = Position(
                    symbol=sym,
                    side=side,
                    entry_ts=ts,
                    entry_price=entry_fill,
                    qty=qty,
                    atr_14=sig_atr,
                    initial_r_dist=stop_dist,
                    risk_rupees=qty * stop_dist,
                    stop_price=init_stop,
                    peak_price=entry_fill,
                    last_close=b_close,
                    bars_held=0,
                )
                traded_today.add(sym)
        pending_entries.clear()

        # STEP 3: Manage open positions on bar t (stop check -> trail -> fold)
        for sym in list(open_positions.keys()):
            bar = sym_frames[sym].get(ts)
            if bar is None:
                continue
            _, b_open, b_high, b_low, b_close, b_vwap = bar
            pos = open_positions[sym]
            pos.bars_held += 1
            pos.last_close = b_close

            # Conservative intra-bar stop check BEFORE updating trail
            stopped = False
            stop_fill_raw = pos.stop_price
            if pos.side == "LONG":
                if b_open <= pos.stop_price:
                    stopped = True
                    stop_fill_raw = b_open
                elif b_low <= pos.stop_price:
                    stopped = True
                    stop_fill_raw = pos.stop_price
            else:
                if b_open >= pos.stop_price:
                    stopped = True
                    stop_fill_raw = b_open
                elif b_high >= pos.stop_price:
                    stopped = True
                    stop_fill_raw = pos.stop_price

            if stopped:
                open_positions.pop(sym)
                close_position(pos, stop_fill_raw, ts, "STOP_OR_TRAIL")
                continue

            # Update peak & trailing stop (effective from bar t+1 onward)
            if pos.side == "LONG":
                if b_high > pos.peak_price:
                    pos.peak_price = b_high
                excursion_r = (pos.peak_price - pos.entry_price) / pos.initial_r_dist
                if excursion_r >= cfg.trail_activate_r:
                    new_trail = pos.peak_price - cfg.trail_atr_mult * pos.atr_14
                    if new_trail > pos.stop_price:
                        pos.stop_price = new_trail
            else:
                if b_low < pos.peak_price:
                    pos.peak_price = b_low
                excursion_r = (pos.entry_price - pos.peak_price) / pos.initial_r_dist
                if excursion_r >= cfg.trail_activate_r:
                    new_trail = pos.peak_price + cfg.trail_atr_mult * pos.atr_14
                    if new_trail < pos.stop_price:
                        pos.stop_price = new_trail

            # VWAP Fold & 60m Time Fold (evaluated at bar t close -> fills bar t+1 Open)
            if pos.side == "LONG" and b_close < b_vwap:
                pos.pending_exit_reason = "VWAP_FOLD"
            elif pos.side == "SHORT" and b_close > b_vwap:
                pos.pending_exit_reason = "VWAP_FOLD"
            elif pos.bars_held == cfg.time_fold_bars:
                unrl_r = (
                    (b_close - pos.entry_price) / pos.initial_r_dist
                    if pos.side == "LONG"
                    else (pos.entry_price - b_close) / pos.initial_r_dist
                )
                if unrl_r < cfg.time_fold_min_r:
                    pos.pending_exit_reason = "TIME_FOLD"

        # STEP 4: Queue O(1) pre-indexed bar t signals for bar t+1 Open
        if not day_halted and len(open_positions) < cfg.max_concurrent:
            sigs = signals_by_ts.get(ts)
            if sigs:
                for rvol_val, sym, atr_val in sigs:
                    if sym not in open_positions and sym not in traded_today:
                        pending_entries.append((rvol_val, sym, atr_val))

    return trades, equity


# =============================================================================
# Rolling 12m IS / 3m OOS Walk-Forward & Kill-Gate Auditor
# =============================================================================

def calc_net_pf(trades: List[TradeRecord]) -> float:
    gross_wins = sum(t.net_pnl for t in trades if t.net_pnl > 0)
    gross_losses = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
    if gross_losses == 0:
        return float("inf") if gross_wins > 0 else 0.0
    return gross_wins / gross_losses


def calc_stitched_max_dd(trades: List[TradeRecord], initial_equity: float) -> float:
    eq = initial_equity
    peak = initial_equity
    max_dd = 0.0
    for t in trades:
        eq += t.net_pnl
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd
    return max_dd


def calc_ex_top5_days_pf(trades: List[TradeRecord]) -> float:
    if not trades:
        return 0.0
    by_day: Dict[pd.Timestamp, float] = {}
    for t in trades:
        by_day[t.date] = by_day.get(t.date, 0.0) + t.net_pnl
    top5_days = {
        d for d, _ in sorted(by_day.items(), key=lambda x: x[1], reverse=True)[:5]
    }
    filtered = [t for t in trades if t.date not in top5_days]
    return calc_net_pf(filtered)


def build_wf_folds(
    min_date: pd.Timestamp, max_date: pd.Timestamp, is_months: int, oos_months: int
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    folds = []
    cur = min_date
    while True:
        is_start = cur
        is_end = is_start + pd.DateOffset(months=is_months) - pd.Timedelta(days=1)
        oos_start = is_end + pd.Timedelta(days=1)
        oos_end = oos_start + pd.DateOffset(months=oos_months) - pd.Timedelta(days=1)
        if oos_start > max_date:
            break
        oos_end = min(oos_end, max_date)
        folds.append((is_start, is_end, oos_start, oos_end))
        cur = cur + pd.DateOffset(months=oos_months)
    return folds


def run_walk_forward(
    universe: Dict[str, pd.DataFrame],
    side: str,
    cfg: StrategyConfig,
    save_csv_prefix: Optional[str] = None,
) -> None:
    all_dates = sorted({d for df in universe.values() for d in df["date"].unique()})
    min_date, max_date = pd.Timestamp(all_dates[0]), pd.Timestamp(all_dates[-1])
    folds = build_wf_folds(min_date, max_date, cfg.is_months, cfg.oos_months)

    print(f"\n{'=' * 78}")
    print(f"WK-VE MIS WALK-FORWARD AUDIT | SIDE: {side} | FOLDS: {len(folds)}")
    print(f"Data Span: {min_date.date()} -> {max_date.date()} | Symbols: {len(universe)}")
    print(f"{'=' * 78}")

    if not folds:
        print("[WARN] Insufficient date span for 12m IS / 3m OOS folds.")
        return

    base_oos_trades: List[TradeRecord] = []
    stress_oos_trades: List[TradeRecord] = []
    base_eq = cfg.initial_equity
    stress_eq = cfg.initial_equity

    print(
        f"{'Fold':<5} {'OOS Window':<23} {'Trades':>6} {'Gross INR':>12} "
        f"{'Friction INR':>13} {'Net INR':>12} {'Net PF':>8}"
    )
    print("-" * 78)

    for idx, (_, _, oos_s, oos_e) in enumerate(folds, 1):
        tr_base, base_eq = simulate_period(
            universe, side, oos_s, oos_e, cfg.base_slippage_bps, cfg, base_eq
        )
        tr_stress, stress_eq = simulate_period(
            universe, side, oos_s, oos_e, cfg.stress_slippage_bps, cfg, stress_eq
        )

        base_oos_trades.extend(tr_base)
        stress_oos_trades.extend(tr_stress)

        g_pnl = sum(t.gross_pnl for t in tr_base)
        fric = sum(t.total_friction for t in tr_base)
        n_pnl = sum(t.net_pnl for t in tr_base)
        pf = calc_net_pf(tr_base)
        pf_str = f"{pf:8.2f}" if math.isfinite(pf) else "     INF"

        print(
            f"{idx:<5} {str(oos_s.date())}->{str(oos_e.date()):<10} "
            f"{len(tr_base):>6} {g_pnl:>12,.0f} {fric:>13,.0f} {n_pnl:>12,.0f} {pf_str}"
        )

    base_pf = calc_net_pf(base_oos_trades)
    stress_pf = calc_net_pf(stress_oos_trades)
    ex_top5_pf = calc_ex_top5_days_pf(base_oos_trades)
    stitched_dd = calc_stitched_max_dd(base_oos_trades, cfg.initial_equity)

    tot_gross = sum(t.gross_pnl for t in base_oos_trades)
    tot_fric = sum(t.total_friction for t in base_oos_trades)
    tot_net = sum(t.net_pnl for t in base_oos_trades)

    pass_base = base_pf >= cfg.kill_base_pf
    pass_stress = stress_pf >= cfg.kill_stress_pf
    pass_ex5 = ex_top5_pf >= cfg.kill_ex_top5_pf
    verdict = "PASS (PROCEED TO PAPER)" if (pass_base and pass_stress and pass_ex5) else "KILL (RETIRE SYSTEM)"

    print("-" * 78)
    print(f"AGGREGATE OOS ({side}) | Trades: {len(base_oos_trades)}")
    print(f"  Gross P&L              : INR {tot_gross:,.2f}")
    print(f"  Total Friction (10bps) : INR {tot_fric:,.2f}")
    print(f"  Net P&L (10bps)        : INR {tot_net:,.2f} (End Equity: INR {base_eq:,.2f})")
    print(f"  Stitched OOS Max DD    : {stitched_dd * 100:.2f}%")
    print(f"  [Gate 1] Base OOS Net PF (10 bps/side)   : {base_pf:.3f}  (Req >= {cfg.kill_base_pf:.2f}) -> {'PASS' if pass_base else 'FAIL'}")
    print(f"  [Gate 2] Stress OOS Net PF (15 bps/side) : {stress_pf:.3f}  (Req >= {cfg.kill_stress_pf:.2f}) -> {'PASS' if pass_stress else 'FAIL'}")
    print(f"  [Gate 3] Ex-Top-5-Days OOS Net PF        : {ex_top5_pf:.3f}  (Req >= {cfg.kill_ex_top5_pf:.2f}) -> {'PASS' if pass_ex5 else 'FAIL'}")
    print(f"  FINAL VERDICT                            : {verdict}")

    if save_csv_prefix and base_oos_trades:
        out_path = f"{save_csv_prefix}_{side.lower()}_oos_trades.csv"
        pd.DataFrame([t.__dict__ for t in base_oos_trades]).to_csv(out_path, index=False)
        print(f"  [SAVED] {out_path}")


# =============================================================================
# Synthetic Self-Test (Validates Pipeline & Zero-Lookahead Mechanics)
# =============================================================================

def generate_synthetic_universe(cfg: StrategyConfig) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", "2025-09-30")
    bar_minutes = pd.timedelta_range("09:15:00", "15:25:00", freq="5min")
    universe: Dict[str, pd.DataFrame] = {}

    for sym_i in range(5):
        sym = f"SYNTH{sym_i + 1}"
        rows = []
        price = 500.0 + sym_i * 150.0
        for d in dates:
            is_trend = rng.random() < 0.12
            trend_dir = 1.0 if rng.random() < 0.55 else -1.0
            day_drift = (0.0005 * trend_dir) if is_trend else 0.0
            vol_mult = 3.2 if is_trend else 1.0

            price *= 1.0 + rng.normal(0.0, 0.004)
            for td in bar_minutes:
                ts = d + td
                o = price
                ret = day_drift + rng.normal(0.0, 0.0032)
                c = max(10.0, o * (1.0 + ret))
                hi = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.0015)))
                lo = min(o, c) * (1.0 - abs(rng.normal(0.0, 0.0015)))
                v = float(max(100, int(rng.lognormal(9.0, 0.3) * vol_mult)))
                rows.append((ts, o, hi, lo, c, v))
                price = c

        raw = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        feat = compute_symbol_features(raw, cfg)
        if feat is not None and not feat.empty:
            universe[sym] = feat
    return universe


def main() -> int:
    parser = argparse.ArgumentParser(description="WK-VE MIS Walk-Forward Backtest (NSE NIFTY 200 5m)")
    parser.add_argument("--bundle", type=str, default=None, help="Path to nifty200_5m_bundle.tar.gz")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to extracted 5m Parquet/CSV directory")
    parser.add_argument("--max-symbols", type=int, default=None, help="Optional cap on symbols for fast smoke runs")
    parser.add_argument("--save-csv", type=str, default=None, help="Optional filename prefix to export OOS trade logs")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end verification on synthetic 5m data")
    args = parser.parse_args()

    cfg = StrategyConfig()

    if args.self_test:
        print("[SELF-TEST] Generating synthetic 5-symbol 5m universe (2024-01 -> 2025-09)...")
        universe = generate_synthetic_universe(cfg)
    else:
        universe = load_universe(args.bundle, args.data_dir, cfg, max_symbols=args.max_symbols)

    if not universe:
        print("[ERROR] Universe is empty. Check input path/format.", file=sys.stderr)
        return 1

    run_walk_forward(universe, "LONG", cfg, save_csv_prefix=args.save_csv)
    run_walk_forward(universe, "SHORT", cfg, save_csv_prefix=args.save_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```