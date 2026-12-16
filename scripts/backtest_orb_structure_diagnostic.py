import argparse
import html
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
BENCHMARK_SYMBOL = "NIFTYBEES"

# Shared Data Hygiene & Portfolio Caps
CA_JUMP_PCT = 25.0
INTERIOR_GAP_DAYS = 15
QUARANTINE_SESSIONS = 20
MAX_OVERNIGHT_GAP_PCT = 12.0
MAX_TRADES_PER_DAY = 2
DAILY_LOSS_STOP_R = -1.95
IS_END_DATE = date(2024, 12, 31)
OOS_START_DATE = date(2025, 1, 1)

# Block A: Exact Stage 1 15m ORB Shortlist & Stop Caps
MIN_ADR_PCT = 2.5
MIN_RVOL_15M = 1.5
MIN_TURNOVER_15M_CR = 5.0
MIN_CHG_PCT = 1.0
MAX_CLEAN_CHG_PCT = 4.0
MAX_CLEAN_MOVE_ADR = 1.0
MAX_CLEAN_ORB_ADR = 0.85
VOL_SPIKE_MAX_SHARE = 0.72
PDH_WALL_MIN_ROOM_PCT = 0.005
TOP_CLEAN_LIMIT = 5
MIN_SL_ADR_RATIO = 0.12
MAX_SL_ADR_TIGHT_CLEAN = 0.30
MAX_SL_ADR_TIGHT_COUNTER = 0.25
MAX_SL_ADR_TIGHT_HIT = 0.22
MAX_SL_ADR_15M_FULL_ORB = 0.65
ATR_BUFFER_MULT = 0.20
MAX_ADVERSE_OPEN_GAP_PCT = 0.0015

# Block B: 5m ORB Causal Shortlist (09:20 IST)
MIN_RVOL_5M = 2.0
MIN_TURNOVER_5M_CR = 2.0
MIN_5M_BODY_RATIO = 0.15       # Strictly skips flat/doji 09:15 bars
MAX_5M_CHG_PCT = 5.0
MAX_SL_ADR_5M_FULL_ORB = 0.50
TOP_5M_LIMIT = 5


@dataclass(frozen=True)
class DiagVariant:
    name: str
    block: str                 # "A" (15m ORB) or "B" (5m ORB)
    sl_mode: str               # "TIGHT" or "FULL_ORB"
    tp_r: float | None         # None = hold to exit_hhmm
    exit_hhmm: int             # 1230 or 1510
    shorts_only: bool = False
    slippage_bps: float = 5.0


def compute_nse_angel_charges(buy_val: float, sell_val: float) -> float:
    """2026 NSE Cash Intraday (MIS) + Angel One exact statutory & brokerage schedule."""
    turnover = buy_val + sell_val
    brok_buy = min(20.0, max(5.0, 0.001 * buy_val))
    brok_sell = min(20.0, max(5.0, 0.001 * sell_val))
    brokerage = brok_buy + brok_sell

    stt = 0.00025 * sell_val
    nse_txn = 0.0000307 * turnover
    sebi = 0.000001 * turnover
    gst = 0.18 * (brokerage + nse_txn + sebi)
    stamp = 0.00003 * buy_val
    return brokerage + stt + nse_txn + sebi + gst + stamp


def send_telegram_optional(text: str) -> None:
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not bot_token or not chat_id:
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"Telegram notification skipped/failed: {exc}")


def load_manifest_metadata(data_dir: Path) -> tuple[dict[str, dict], list[Path]]:
    manifest_path = data_dir / "manifest.csv"
    meta_map: dict[str, dict] = {}
    if manifest_path.exists():
        mdf = pd.read_csv(manifest_path)
        for _, row in mdf.iterrows():
            sym = str(row.get("symbol", "")).strip().upper()
            if not sym or sym == "NAN":
                continue
            ind = str(row.get("industry", "Unknown")).strip()
            if not ind or ind.lower() == "nan":
                ind = "Unknown"
            raw_ca = str(row.get("ca_flags", "")).strip()
            ca_dates: set[date] = set()
            if raw_ca and raw_ca.lower() != "nan":
                for part in raw_ca.split(";"):
                    part = part.strip()
                    if part:
                        try:
                            ca_dates.add(date.fromisoformat(part))
                        except ValueError:
                            pass
            is_bench = (
                str(row.get("is_benchmark", "")).strip().lower() == "true"
                or sym == BENCHMARK_SYMBOL
            )
            meta_map[sym] = {
                "industry": "Benchmark" if is_bench else ind,
                "is_benchmark": is_bench,
                "ca_dates": ca_dates,
            }

    parquets = sorted(data_dir.glob("*.parquet"))
    for pq in parquets:
        sym = pq.stem.upper()
        if sym not in meta_map:
            meta_map[sym] = {
                "industry": "Benchmark" if sym == BENCHMARK_SYMBOL else "Unknown",
                "is_benchmark": sym == BENCHMARK_SYMBOL,
                "ca_dates": set(),
            }
    return meta_map, parquets


def read_clean_parquet(pq_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(pq_path, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    dt = dt.dt.tz_localize(IST) if dt.dt.tz is None else dt.dt.tz_convert(IST)
    df["datetime"] = dt
    return df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)


def build_daily_features(data_dir: Path) -> tuple[pd.DataFrame, dict[date, bool], dict]:
    """Pass 1: Causal daily OHLC, 5m bar, 15m ORB, CA/gap quarantine, and NIFTYBEES bias."""
    meta_map, parquets = load_manifest_metadata(data_dir)
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    daily_frames: list[pd.DataFrame] = []
    bench_bias: dict[date, bool] = {}
    has_niftybees = False
    quarantined_rows_total = 0

    for pq_path in parquets:
        sym = pq_path.stem.upper()
        meta = meta_map[sym]
        df = read_clean_parquet(pq_path)
        if df.empty:
            continue

        hhmm = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
        d_col = df["datetime"].dt.date
        hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0

        work = pd.DataFrame(
            {
                "d": d_col,
                "hhmm": hhmm,
                "open": df["open"].to_numpy(dtype="float64"),
                "high": df["high"].to_numpy(dtype="float64"),
                "low": df["low"].to_numpy(dtype="float64"),
                "close": df["close"].to_numpy(dtype="float64"),
                "volume": df["volume"].to_numpy(dtype="float64"),
                "hlc3_vol": (hlc3 * df["volume"]).to_numpy(dtype="float64"),
            }
        )

        full_day = work.groupby("d", sort=True).agg(
            day_open=("open", "first"),
            day_high=("high", "max"),
            day_low=("low", "min"),
            day_close=("close", "last"),
        )

        b5 = work[work["hhmm"] == 915].set_index("d")[
            ["open", "high", "low", "close", "volume", "hlc3_vol"]
        ]
        b5.columns = ["o5", "h5", "l5", "c5", "v5", "pv5"]

        or_bars = work[work["hhmm"].isin((915, 920, 925))]
        if or_bars.empty:
            continue
        or_agg = or_bars.groupby("d", sort=True).agg(
            or_bar_cnt=("hhmm", "count"),
            or_open=("open", "first"),
            or_high=("high", "max"),
            or_low=("low", "min"),
            or_close=("close", "last"),
            or_vol=("volume", "sum"),
            or_turnover=("hlc3_vol", "sum"),
        )
        v915 = or_bars[or_bars["hhmm"] == 915].set_index("d")["volume"].rename("vol_0915")
        v920 = or_bars[or_bars["hhmm"] == 920].set_index("d")["volume"].rename("vol_0920")
        v925 = or_bars[or_bars["hhmm"] == 925].set_index("d")["volume"].rename("vol_0925")

        daily = full_day.join(b5, how="left").join(or_agg, how="left").join([v915, v920, v925], how="left")
        daily["or_vwap"] = np.where(daily["or_vol"] > 0, daily["or_turnover"] / daily["or_vol"], np.nan)

        if meta["is_benchmark"]:
            has_niftybees = True
            valid_b = daily[(daily["or_bar_cnt"] == 3) & daily["or_vwap"].notna()]
            for d_val, row in valid_b.iterrows():
                bench_bias[d_val] = bool(row["or_close"] >= row["or_vwap"])
            continue

        daily["prev_close"] = daily["day_close"].shift(1)
        daily["pdh"] = daily["day_high"].shift(1)
        daily["pdl"] = daily["day_low"].shift(1)

        day_rng_pct = ((daily["day_high"] - daily["day_low"]) / daily["prev_close"]) * 100.0
        daily["adr_pct"] = day_rng_pct.shift(1).rolling(14, min_periods=10).mean()
        daily["med_v5"] = daily["v5"].shift(1).rolling(15, min_periods=10).median()
        daily["med_or_vol"] = daily["or_vol"].shift(1).rolling(15, min_periods=10).median()

        dates_ser = pd.Series(pd.to_datetime(daily.index), index=daily.index)
        cal_gap_days = dates_ser.diff().dt.days.fillna(0)
        overnight_gap_pct = ((daily["day_open"] - daily["prev_close"]) / daily["prev_close"]).abs() * 100.0
        ca_event = (
            (overnight_gap_pct >= CA_JUMP_PCT)
            | (cal_gap_days > INTERIOR_GAP_DAYS)
            | daily.index.isin(meta["ca_dates"])
        )
        daily["quarantined"] = (
            ca_event.astype(int).rolling(QUARANTINE_SESSIONS + 1, min_periods=1).max() > 0
        )
        daily["overnight_gap_pct"] = overnight_gap_pct
        quarantined_rows_total += int(daily["quarantined"].sum())

        daily["symbol"] = sym
        daily["industry"] = meta["industry"]
        daily_frames.append(daily.reset_index().rename(columns={"index": "d"}))

    all_daily = pd.concat(daily_frames, ignore_index=True)

    if not has_niftybees:
        valid_eq = all_daily[
            (all_daily["or_bar_cnt"] == 3)
            & all_daily["or_vwap"].notna()
            & (~all_daily["quarantined"])
        ]
        breadth = (valid_eq["or_close"] >= valid_eq["or_vwap"]).groupby(valid_eq["d"]).mean()
        bench_bias = {d_val: bool(pct >= 0.50) for d_val, pct in breadth.items()}

    audit_info = {
        "equity_count": int(all_daily["symbol"].nunique()),
        "has_niftybees": has_niftybees,
        "bias_mode": "NIFTYBEES 09:30 VWAP" if has_niftybees else "NIFTY 200 Breadth Fallback",
        "quarantined_symbol_days": quarantined_rows_total,
        "date_min": all_daily["d"].min(),
        "date_max": all_daily["d"].max(),
        "trading_days": int(all_daily["d"].nunique()),
    }
    return all_daily, bench_bias, audit_info


def build_block_a_shortlist(
    all_daily: pd.DataFrame,
    bench_bias: dict[date, bool],
) -> dict[date, list[dict]]:
    """Exact Stage 1 CLEAN shortlist (Top 5, 1-per-industry, post-shortlist 9:15 spike veto)."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["or_bar_cnt"] == 3)
        & (all_daily["prev_close"] > 0)
        & (all_daily["pdh"] > 0)
        & (all_daily["pdl"] > 0)
        & (all_daily["adr_pct"] >= MIN_ADR_PCT)
        & (all_daily["med_or_vol"] > 0)
        & (all_daily["or_vwap"] > 0)
        & (all_daily["or_vol"] > 0)
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()

    df["rvol"] = df["or_vol"] / df["med_or_vol"]
    df["turnover_cr"] = df["or_turnover"] / 1e7
    df = df[(df["rvol"] >= MIN_RVOL_15M) & (df["turnover_cr"] >= MIN_TURNOVER_15M_CR)].copy()

    df["chg_pct"] = (df["or_close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["adr_rs"] = df["prev_close"] * (df["adr_pct"] / 100.0)
    df["move_adr"] = (df["or_close"] - df["prev_close"]).abs() / df["adr_rs"]
    df["orb_adr"] = (df["or_high"] - df["or_low"]) / df["adr_rs"]
    df["vol_0915_share"] = df["vol_0915"] / df["or_vol"]

    is_long = (df["chg_pct"] >= MIN_CHG_PCT) & (df["or_close"] >= df["or_vwap"])
    is_short = (df["chg_pct"] <= -MIN_CHG_PCT) & (df["or_close"] <= df["or_vwap"])
    df = df[is_long | is_short].copy()
    df["side"] = np.where(df["chg_pct"] > 0, "LONG", "SHORT")

    long_clear = (df["or_close"] >= df["pdh"]) | (
        ((df["pdh"] - df["or_close"]) / df["or_close"]) >= PDH_WALL_MIN_ROOM_PCT
    )
    short_clear = (df["or_close"] <= df["pdl"]) | (
        ((df["or_close"] - df["pdl"]) / df["or_close"]) >= PDH_WALL_MIN_ROOM_PCT
    )
    df = df[np.where(df["side"] == "LONG", long_clear, short_clear)].copy()

    df = df[
        (df["chg_pct"].abs() <= MAX_CLEAN_CHG_PCT)
        & (df["move_adr"] <= MAX_CLEAN_MOVE_ADR)
        & (df["orb_adr"] <= MAX_CLEAN_ORB_ADR)
    ].copy()

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        bench_bull = bench_bias.get(d_val, True)
        selected: list[dict] = []
        used_industries: set[str] = set()
        rank_order = 0
        for _, row in grp.sort_values("rvol", ascending=False).iterrows():
            ind = str(row["industry"])
            if ind != "Unknown" and ind in used_industries:
                continue
            rank_order += 1
            rec = row.to_dict()
            rec["rank_order"] = rank_order
            rec["bench_bull"] = bench_bull
            rec["vetoed_vol_spike"] = bool(
                (float(rec["vol_0915_share"]) > VOL_SPIKE_MAX_SHARE)
                or (float(rec["vol_0920"]) <= 0)
                or (float(rec["vol_0925"]) <= 0)
            )
            selected.append(rec)
            used_industries.add(ind)
            if len(selected) >= TOP_CLEAN_LIMIT:
                break
        if selected:
            shortlist[d_val] = selected
    return shortlist


def build_block_b_shortlist(all_daily: pd.DataFrame) -> dict[date, list[dict]]:
    """Causal 09:20 IST 5m ORB shortlist (RVOL >= 2.0x, skips dojis & gap-contradictions, 1-per-industry)."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["prev_close"] > 0)
        & (all_daily["adr_pct"] >= MIN_ADR_PCT)
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
        & (all_daily["v5"] > 0)
        & (all_daily["med_v5"] > 0)
        & (all_daily["h5"] > all_daily["l5"])
    ].copy()

    df["rvol5"] = df["v5"] / df["med_v5"]
    df["to5_cr"] = df["pv5"] / 1e7
    df["adr_rs"] = df["prev_close"] * (df["adr_pct"] / 100.0)
    df["orb5_adr"] = (df["h5"] - df["l5"]) / df["adr_rs"]
    df["chg5_pct"] = (df["c5"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["body_ratio"] = (df["c5"] - df["o5"]).abs() / (df["h5"] - df["l5"])

    is_long = (df["c5"] > df["o5"]) & (df["c5"] > df["prev_close"])
    is_short = (df["c5"] < df["o5"]) & (df["c5"] < df["prev_close"])

    df = df[
        (df["rvol5"] >= MIN_RVOL_5M)
        & (df["to5_cr"] >= MIN_TURNOVER_5M_CR)
        & (df["body_ratio"] >= MIN_5M_BODY_RATIO)
        & (df["orb5_adr"] >= MIN_SL_ADR_RATIO)
        & (df["orb5_adr"] <= MAX_SL_ADR_5M_FULL_ORB)
        & (df["chg5_pct"].abs() <= MAX_5M_CHG_PCT)
        & (is_long | is_short)
    ].copy()
    df["side"] = np.where(df["c5"] > df["o5"], "LONG", "SHORT")

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        selected: list[dict] = []
        used_industries: set[str] = set()
        rank_order = 0
        for _, row in grp.sort_values("rvol5", ascending=False).iterrows():
            ind = str(row["industry"])
            if ind != "Unknown" and ind in used_industries:
                continue
            rank_order += 1
            rec = row.to_dict()
            rec["rank_order"] = rank_order
            selected.append(rec)
            used_industries.add(ind)
            if len(selected) >= TOP_5M_LIMIT:
                break
        if selected:
            shortlist[d_val] = selected
    return shortlist


def preload_slices(
    data_dir: Path,
    needed_pairs: set[tuple[date, str]],
) -> dict[tuple[date, str], dict]:
    """Pass 2: Load full 09:15..15:15 slices with continuous causal 5m ATR(14) and same-session VWAP/volume."""
    by_sym: dict[str, set[date]] = {}
    for d_val, sym in needed_pairs:
        by_sym.setdefault(sym, set()).add(d_val)

    slices: dict[tuple[date, str], dict] = {}
    for sym, dates in by_sym.items():
        pq = data_dir / f"{sym}.parquet"
        if not pq.exists():
            continue
        df = read_clean_parquet(pq)
        if df.empty:
            continue

        high = df["high"].to_numpy(dtype="float64")
        low = df["low"].to_numpy(dtype="float64")
        close = df["close"].to_numpy(dtype="float64")
        prev_c = np.empty_like(close)
        prev_c[0] = close[0]
        prev_c[1:] = close[:-1]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
        df["atr5"] = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy()
        df["d"] = df["datetime"].dt.date
        df["hhmm"] = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute

        sub = df[df["d"].isin(dates) & (df["hhmm"] <= 1515)]
        for d_val, grp in sub.groupby("d", sort=False):
            o = grp["open"].to_numpy(dtype="float64")
            h = grp["high"].to_numpy(dtype="float64")
            l = grp["low"].to_numpy(dtype="float64")
            c = grp["close"].to_numpy(dtype="float64")
            v = grp["volume"].to_numpy(dtype="float64")
            hhmm = grp["hhmm"].to_numpy(dtype="int32")
            atr5 = grp["atr5"].to_numpy(dtype="float64")

            hlc3 = (h + l + c) / 3.0
            cum_v = np.cumsum(v)
            cum_pv = np.cumsum(hlc3 * v)
            vwap = np.where(cum_v > 0, cum_pv / cum_v, c)
            sess_vmean_prev = np.full_like(v, np.nan)
            if len(v) > 1:
                sess_vmean_prev[1:] = cum_v[:-1] / np.arange(1, len(v), dtype="float64")

            slices[(d_val, sym)] = {
                "hhmm": hhmm,
                "idx": {int(t): i for i, t in enumerate(hhmm)},
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "atr5": atr5,
                "vwap": vwap,
                "sess_high": np.maximum.accumulate(h),
                "sess_low": np.minimum.accumulate(l),
                "sess_vol_mean_prev": sess_vmean_prev,
            }
    return slices


def hhmm_to_mins(t_hhmm: int) -> int:
    return (t_hhmm // 100) * 60 + (t_hhmm % 100)


def make_trade_record(
    d_val: date,
    side: str,
    raw_entry: float,
    fill_entry: float,
    raw_exit: float,
    exit_reason: str,
    qty: int,
    slip_frac: float,
    risk_inr: float,
) -> dict:
    # Limit TP fills at target price; stops and time exits incur exit slippage
    if exit_reason == "TP":
        fill_exit = raw_exit
    elif side == "LONG":
        fill_exit = raw_exit * (1.0 - slip_frac)
    else:
        fill_exit = raw_exit * (1.0 + slip_frac)

    if side == "LONG":
        raw_pnl = (raw_exit - raw_entry) * qty
        post_slip_pnl = (fill_exit - fill_entry) * qty
        buy_val, sell_val = fill_entry * qty, fill_exit * qty
    else:
        raw_pnl = (raw_entry - raw_exit) * qty
        post_slip_pnl = (fill_entry - fill_exit) * qty
        sell_val, buy_val = fill_entry * qty, fill_exit * qty

    charges = compute_nse_angel_charges(buy_val, sell_val)
    net_pnl = post_slip_pnl - charges
    return {
        "date": d_val,
        "exit_reason": exit_reason,
        "raw_r": raw_pnl / risk_inr,
        "net_r": net_pnl / risk_inr,
        "chg_r": charges / risk_inr,
        "fric_r": (raw_pnl - net_pnl) / risk_inr,
    }


def run_block_a_variant(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    cfg: DiagVariant,
    risk_inr: float,
    capital_inr: float,
) -> pd.DataFrame:
    """Block A: Controlled 15m ORB sweep on exact Stage 1 CLEAN shortlist."""
    slip = cfg.slippage_bps / 10000.0
    trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = [
            c for c in shortlist_by_date[d_val]
            if (not c["vetoed_vol_spike"]) and ((not cfg.shorts_only) or c["side"] == "SHORT")
        ]
        if not cands:
            continue

        day_slc = {c["symbol"]: slices[(d_val, c["symbol"])] for c in cands if (d_val, c["symbol"]) in slices}
        if not day_slc:
            continue

        ts_all = sorted({int(t) for s in day_slc.values() for t in s["hhmm"] if int(t) >= 930})
        open_pos: dict[str, dict] = {}
        pending: list[dict] = []
        traded: set[str] = set()
        invalidated: set[str] = set()
        n_today = 0
        r_today = 0.0

        for t in ts_all:
            if t > cfg.exit_hhmm and not open_pos:
                break

            # Step A: Execute pending entries scheduled for bar t open
            ready = sorted([p for p in pending if p["target_t"] == t], key=lambda x: x["rank_order"])
            pending = [p for p in pending if p["target_t"] > t]

            for order in ready:
                sym = order["symbol"]
                if n_today >= MAX_TRADES_PER_DAY or r_today <= DAILY_LOSS_STOP_R or sym in traded or sym in open_pos:
                    continue
                if order["is_counter"] and any(
                    pos["is_counter"] and pos["side"] == order["side"] for pos in open_pos.values()
                ):
                    continue
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                if bh <= bl:
                    continue

                sig_c = order["sig_c"]
                adv_gap = ((bo - sig_c) / sig_c) if order["side"] == "LONG" else ((sig_c - bo) / sig_c)
                if adv_gap > MAX_ADVERSE_OPEN_GAP_PCT:
                    continue

                open_sl = (bo - order["sl"]) if order["side"] == "LONG" else (order["sl"] - bo)
                if open_sl <= 0 or open_sl > order["max_sl_rs"]:
                    continue

                qty = min(order["planned_qty"], int(risk_inr // open_sl), int((capital_inr * 2.5) // bo))
                if qty < 1:
                    continue

                fill_e = bo * (1.0 + slip) if order["side"] == "LONG" else bo * (1.0 - slip)
                tp = None
                if cfg.tp_r is not None:
                    tp = (bo + cfg.tp_r * open_sl) if order["side"] == "LONG" else (bo - cfg.tp_r * open_sl)

                open_pos[sym] = {
                    "side": order["side"],
                    "is_counter": order["is_counter"],
                    "entry_t": t,
                    "raw_entry": bo,
                    "fill_entry": fill_e,
                    "sl": order["sl"],
                    "tp": tp,
                    "qty": qty,
                }
                n_today += 1
                traded.add(sym)

            # Step B: Manage open positions (worst-case SL before TP)
            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                is_e = t == pos["entry_t"]

                raw_exit = None
                reason = None
                if t >= cfg.exit_hhmm:
                    raw_exit, reason = bo, f"TIME_{cfg.exit_hhmm}"
                elif pos["side"] == "LONG":
                    if bl <= pos["sl"]:
                        raw_exit, reason = (pos["sl"] if is_e else min(bo, pos["sl"])), "SL"
                    elif pos["tp"] is not None and bh >= pos["tp"]:
                        raw_exit, reason = (pos["tp"] if is_e else max(bo, pos["tp"])), "TP"
                else:
                    if bh >= pos["sl"]:
                        raw_exit, reason = (pos["sl"] if is_e else max(bo, pos["sl"])), "SL"
                    elif pos["tp"] is not None and bl <= pos["tp"]:
                        raw_exit, reason = (pos["tp"] if is_e else min(bo, pos["tp"])), "TP"

                if raw_exit is not None:
                    rec = make_trade_record(
                        d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                        raw_exit, reason, pos["qty"], slip, risk_inr,
                    )
                    trades.append(rec)
                    r_today += rec["net_r"]
                    del open_pos[sym]

            # Step C: Causal 15m ORB signals & Checklist #8 invalidation (09:30..10:10)
            if 930 <= t <= 1010 and n_today < MAX_TRADES_PER_DAY and r_today > DAILY_LOSS_STOP_R:
                pend_syms = {p["symbol"] for p in pending}
                for cand in cands:
                    sym = cand["symbol"]
                    if sym in traded or sym in invalidated or sym in open_pos or sym in pend_syms or sym not in day_slc:
                        continue
                    slc = day_slc[sym]
                    if t not in slc["idx"]:
                        continue
                    i = slc["idx"][t]
                    if i < 1 or i + 1 >= len(slc["hhmm"]):
                        continue

                    bo = float(slc["open"][i])
                    bh = float(slc["high"][i])
                    bl = float(slc["low"][i])
                    bc = float(slc["close"][i])
                    bv = float(slc["volume"][i])
                    bvwap = float(slc["vwap"][i])
                    atr5 = float(slc["atr5"][i])
                    svmean = float(slc["sess_vol_mean_prev"][i])
                    pc = float(slc["close"][i - 1])
                    pv = float(slc["volume"][i - 1])

                    or_high, or_low = float(cand["or_high"]), float(cand["or_low"])
                    or_mid = 0.5 * (or_high + or_low)
                    side = cand["side"]

                    # Checklist #8 invalidation
                    if side == "LONG":
                        shelf = float(cand["pdh"]) if (float(cand["or_close"]) >= float(cand["pdh"]) >= or_low) else or_mid
                        if bc < bvwap and bc < shelf:
                            invalidated.add(sym)
                            continue
                    else:
                        shelf = float(cand["pdl"]) if (float(cand["or_close"]) <= float(cand["pdl"]) <= or_high) else or_mid
                        if bc > bvwap and bc > shelf:
                            invalidated.add(sym)
                            continue

                    nxt_t = int(slc["hhmm"][i + 1])
                    if hhmm_to_mins(nxt_t) - hhmm_to_mins(t) > 10 or nxt_t >= cfg.exit_hhmm:
                        continue
                    if not (math.isfinite(atr5) and atr5 > 0 and math.isfinite(svmean) and svmean > 0 and bh > bl):
                        continue

                    or_bar_avg_v = float(cand["or_vol"]) / 3.0
                    orb_vol_ok = (bv >= 0.70 * or_bar_avg_v) or (bv >= 1.10 * pv and bv >= 0.50 * svmean)
                    if not orb_vol_ok:
                        continue

                    adr_rs = float(cand["adr_rs"])
                    orb_adr = float(cand["orb_adr"])
                    bench_side = "LONG" if cand["bench_bull"] else "SHORT"
                    is_counter = side != bench_side
                    is_hit = (float(slc["sess_high"][i]) - float(slc["sess_low"][i])) >= adr_rs
                    min_sl_rs = MIN_SL_ADR_RATIO * adr_rs

                    if cfg.sl_mode == "TIGHT":
                        max_ratio = MAX_SL_ADR_TIGHT_HIT if is_hit else MAX_SL_ADR_TIGHT_CLEAN
                        if is_counter:
                            max_ratio = min(max_ratio, MAX_SL_ADR_TIGHT_COUNTER)
                        max_sl_rs = max_ratio * adr_rs
                    else:
                        max_sl_rs = MAX_SL_ADR_15M_FULL_ORB * adr_rs

                    sl_price = None
                    if side == "LONG" and pc <= or_high and bc > or_high and bc > bvwap and bc > bo:
                        if cfg.sl_mode == "TIGHT":
                            cand_sl = or_low - ATR_BUFFER_MULT * atr5 if orb_adr <= 0.50 else min(bvwap, bl) - ATR_BUFFER_MULT * atr5
                            if orb_adr <= 0.50 and (bc - cand_sl) > max_sl_rs:
                                cand_sl = min(bvwap, bl) - ATR_BUFFER_MULT * atr5
                            sl_price = cand_sl
                        else:
                            sl_price = or_low - ATR_BUFFER_MULT * atr5
                    elif side == "SHORT" and pc >= or_low and bc < or_low and bc < bvwap and bc < bo:
                        if cfg.sl_mode == "TIGHT":
                            cand_sl = or_high + ATR_BUFFER_MULT * atr5 if orb_adr <= 0.50 else max(bvwap, bh) + ATR_BUFFER_MULT * atr5
                            if orb_adr <= 0.50 and (cand_sl - bc) > max_sl_rs:
                                cand_sl = max(bvwap, bh) + ATR_BUFFER_MULT * atr5
                            sl_price = cand_sl
                        else:
                            sl_price = or_high + ATR_BUFFER_MULT * atr5

                    if sl_price is None:
                        continue
                    sl_dist = (bc - sl_price) if side == "LONG" else (sl_price - bc)
                    if sl_dist < min_sl_rs or sl_dist > max_sl_rs:
                        continue
                    planned_qty = int(risk_inr // sl_dist)
                    if min(planned_qty, int((capital_inr * 2.5) // bc)) < 1:
                        continue

                    pending.append(
                        {
                            "symbol": sym,
                            "rank_order": int(cand["rank_order"]),
                            "side": side,
                            "is_counter": is_counter,
                            "target_t": nxt_t,
                            "sig_c": bc,
                            "sl": sl_price,
                            "max_sl_rs": max_sl_rs,
                            "planned_qty": planned_qty,
                        }
                    )

        # Fallback close for any ticker lacking bars >= exit_hhmm
        for sym, pos in list(open_pos.items()):
            slc = day_slc[sym]
            valid_idx = np.where(slc["hhmm"] <= cfg.exit_hhmm)[0]
            li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(slc["hhmm"]) - 1
            rec = make_trade_record(
                d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                float(slc["close"][li]), f"TIME_{cfg.exit_hhmm}", pos["qty"], slip, risk_inr,
            )
            trades.append(rec)

    return pd.DataFrame(trades)


def run_block_b_variant(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    cfg: DiagVariant,
    risk_inr: float,
    capital_inr: float,
) -> pd.DataFrame:
    """Block B: 5m ORB conservative stop-order entry (open-invalidation + worst-case same-bar SL priority)."""
    slip = cfg.slippage_bps / 10000.0
    trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = [
            c for c in shortlist_by_date[d_val]
            if (not cfg.shorts_only) or c["side"] == "SHORT"
        ]
        if not cands:
            continue

        day_slc = {c["symbol"]: slices[(d_val, c["symbol"])] for c in cands if (d_val, c["symbol"]) in slices}
        if not day_slc:
            continue

        ts_all = sorted({int(t) for s in day_slc.values() for t in s["hhmm"] if int(t) >= 920})
        open_pos: dict[str, dict] = {}
        traded: set[str] = set()
        invalidated: set[str] = set()
        n_today = 0
        r_today = 0.0

        for t in ts_all:
            if t > cfg.exit_hhmm and not open_pos:
                break

            # Step A: Manage already-open positions on bar t
            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])

                raw_exit = None
                reason = None
                if t >= cfg.exit_hhmm:
                    raw_exit, reason = bo, f"TIME_{cfg.exit_hhmm}"
                elif pos["side"] == "LONG":
                    if bl <= pos["sl"]:
                        raw_exit, reason = min(bo, pos["sl"]), "SL"
                    elif pos["tp"] is not None and bh >= pos["tp"]:
                        raw_exit, reason = max(bo, pos["tp"]), "TP"
                else:
                    if bh >= pos["sl"]:
                        raw_exit, reason = max(bo, pos["sl"]), "SL"
                    elif pos["tp"] is not None and bl <= pos["tp"]:
                        raw_exit, reason = min(bo, pos["tp"]), "TP"

                if raw_exit is not None:
                    rec = make_trade_record(
                        d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                        raw_exit, reason, pos["qty"], slip, risk_inr,
                    )
                    trades.append(rec)
                    r_today += rec["net_r"]
                    del open_pos[sym]

            # Step B: Check stop-order triggers during 09:20..10:00
            if 920 <= t <= 1000 and n_today < MAX_TRADES_PER_DAY and r_today > DAILY_LOSS_STOP_R:
                for cand in cands:
                    if n_today >= MAX_TRADES_PER_DAY or r_today <= DAILY_LOSS_STOP_R:
                        break
                    sym = cand["symbol"]
                    if sym in traded or sym in invalidated or sym in open_pos or sym not in day_slc:
                        continue
                    slc = day_slc[sym]
                    if t not in slc["idx"]:
                        continue
                    i = slc["idx"][t]
                    if i < 1 or (hhmm_to_mins(t) - hhmm_to_mins(int(slc["hhmm"][i - 1]))) > 10:
                        continue

                    bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                    if bh <= bl:
                        continue

                    side = cand["side"]
                    adr_rs = float(cand["adr_rs"])
                    trig = float(cand["h5"]) if side == "LONG" else float(cand["l5"])
                    sl = float(cand["l5"]) if side == "LONG" else float(cand["h5"])

                    # Invalidate immediately if bar opens already past the opposite side of 5m ORB
                    if (side == "LONG" and bo <= sl) or (side == "SHORT" and bo >= sl):
                        invalidated.add(sym)
                        continue

                    triggered = (bh >= trig) if side == "LONG" else (bl <= trig)
                    if not triggered:
                        if (side == "LONG" and bl <= sl) or (side == "SHORT" and bh >= sl):
                            invalidated.add(sym)
                        continue

                    raw_entry = max(bo, trig) if side == "LONG" else min(bo, trig)
                    open_sl = (raw_entry - sl) if side == "LONG" else (sl - raw_entry)
                    if open_sl < MIN_SL_ADR_RATIO * adr_rs or open_sl > MAX_SL_ADR_5M_FULL_ORB * adr_rs:
                        invalidated.add(sym)
                        continue

                    qty = min(int(risk_inr // open_sl), int((capital_inr * 2.5) // raw_entry))
                    if qty < 1:
                        continue

                    fill_e = raw_entry * (1.0 + slip) if side == "LONG" else raw_entry * (1.0 - slip)
                    tp = None
                    if cfg.tp_r is not None:
                        tp = (raw_entry + cfg.tp_r * open_sl) if side == "LONG" else (raw_entry - cfg.tp_r * open_sl)

                    n_today += 1
                    traded.add(sym)

                    # Worst-case same-bar ordering: if entry bar also touches SL, record immediate SL
                    same_bar_sl = (bl <= sl) if side == "LONG" else (bh >= sl)
                    same_bar_tp = (tp is not None) and ((bh >= tp) if side == "LONG" else (bl <= tp))

                    if same_bar_sl:
                        rec = make_trade_record(d_val, side, raw_entry, fill_e, sl, "SL", qty, slip, risk_inr)
                        trades.append(rec)
                        r_today += rec["net_r"]
                    elif same_bar_tp:
                        rec = make_trade_record(d_val, side, raw_entry, fill_e, tp, "TP", qty, slip, risk_inr)
                        trades.append(rec)
                        r_today += rec["net_r"]
                    else:
                        open_pos[sym] = {
                            "side": side,
                            "raw_entry": raw_entry,
                            "fill_entry": fill_e,
                            "sl": sl,
                            "tp": tp,
                            "qty": qty,
                        }

        # Fallback close if ticker lacked bars >= exit_hhmm
        for sym, pos in list(open_pos.items()):
            slc = day_slc[sym]
            valid_idx = np.where(slc["hhmm"] <= cfg.exit_hhmm)[0]
            li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(slc["hhmm"]) - 1
            rec = make_trade_record(
                d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                float(slc["close"][li]), f"TIME_{cfg.exit_hhmm}", pos["qty"], slip, risk_inr,
            )
            trades.append(rec)

    return pd.DataFrame(trades)


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "n": 0, "win": 0.0, "sl_pct": 0.0, "raw_pf": 0.0, "net_pf": 0.0,
            "exp_r": 0.0, "tot_r": 0.0, "dd_r": 0.0, "fric_r": 0.0,
        }
    rw = float(df.loc[df["raw_r"] > 0, "raw_r"].sum())
    rl = float(-df.loc[df["raw_r"] < 0, "raw_r"].sum())
    nw = float(df.loc[df["net_r"] > 0, "net_r"].sum())
    nl = float(-df.loc[df["net_r"] < 0, "net_r"].sum())

    cum_r = df["net_r"].to_numpy(dtype="float64").cumsum()
    eq = np.concatenate(([0.0], cum_r))
    dd_r = float((np.maximum.accumulate(eq) - eq).max())

    return {
        "n": int(len(df)),
        "win": float((df["net_r"] > 0).mean() * 100.0),
        "sl_pct": float((df["exit_reason"] == "SL").mean() * 100.0),
        "raw_pf": (rw / rl) if rl > 0 else float("inf"),
        "net_pf": (nw / nl) if nl > 0 else float("inf"),
        "exp_r": float(df["net_r"].mean()),
        "tot_r": float(df["net_r"].sum()),
        "dd_r": dd_r,
        "fric_r": float(df["fric_r"].mean()),
    }


def fmt_pf(v: float) -> str:
    return "inf" if math.isinf(v) else f"{v:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 15m & 5m ORB Structure Diagnostic")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results/orb_structure_diagnostic")
    parser.add_argument("--risk-inr", type=float, default=1000.0)
    parser.add_argument("--capital-inr", type=float, default=100000.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pass 1: Building causal daily features from {data_dir}...")
    all_daily, bench_bias, audit_info = build_daily_features(data_dir)
    shortlist_a = build_block_a_shortlist(all_daily, bench_bias)
    shortlist_b = build_block_b_shortlist(all_daily)

    needed: set[tuple[date, str]] = set()
    for d_val, cands in shortlist_a.items():
        for c in cands:
            if not c["vetoed_vol_spike"]:
                needed.add((d_val, c["symbol"]))
    for d_val, cands in shortlist_b.items():
        for c in cands:
            needed.add((d_val, c["symbol"]))

    print(f"Pass 2: Preloading {len(needed):,} intraday 09:15-15:15 slices...")
    slices = preload_slices(data_dir, needed)

    slip = float(args.slippage_bps)
    variants = [
        # Block A: Exact Stage 1 15m ORB Shortlist (Controlled Target & Stop-Width Sweep)
        DiagVariant("A1_ORB15_TIGHT_TP075", "A", "TIGHT", 0.75, 1230, False, slip),
        DiagVariant("A2_ORB15_TIGHT_TP100", "A", "TIGHT", 1.00, 1230, False, slip),
        DiagVariant("A3_ORB15_TIGHT_TP150", "A", "TIGHT", 1.50, 1230, False, slip),
        DiagVariant("A4_ORB15_TIGHT_TP200", "A", "TIGHT", 2.00, 1230, False, slip),
        DiagVariant("A5_ORB15_TIGHT_HOLD1510", "A", "TIGHT", None, 1510, False, slip),
        DiagVariant("A6_ORB15_FULLORB_TP100", "A", "FULL_ORB", 1.00, 1510, False, slip),
        DiagVariant("A7_ORB15_FULLORB_HOLD1510", "A", "FULL_ORB", None, 1510, False, slip),
        DiagVariant("A8_ORB15_FULLORB_SHORTS", "A", "FULL_ORB", None, 1510, True, slip),
        # Block B: 5m ORB Stop-Order Entry (RVOL >= 2.0x, No Dojis, Full 5m ORB Stop <= 0.50x ADR)
        DiagVariant("B1_ORB5_FULLORB_TP100", "B", "FULL_ORB", 1.00, 1510, False, slip),
        DiagVariant("B2_ORB5_FULLORB_HOLD1510", "B", "FULL_ORB", None, 1510, False, slip),
        DiagVariant("B3_ORB5_FULLORB_SHORTS", "B", "FULL_ORB", None, 1510, True, slip),
        DiagVariant("B4_ORB5_HOLD1510_2XSLIP", "B", "FULL_ORB", None, 1510, False, slip * 2.0),
    ]

    rows: list[dict] = []
    for cfg in variants:
        if cfg.block == "A":
            tdf = run_block_a_variant(shortlist_a, slices, cfg, args.risk_inr, args.capital_inr)
        else:
            tdf = run_block_b_variant(shortlist_b, slices, cfg, args.risk_inr, args.capital_inr)

        full_s = summarize(tdf)
        is_s = summarize(tdf[tdf["date"] <= IS_END_DATE]) if not tdf.empty else summarize(tdf)
        oos_s = summarize(tdf[tdf["date"] >= OOS_START_DATE]) if not tdf.empty else summarize(tdf)

        rows.append(
            {
                "variant": cfg.name,
                "block": cfg.block,
                "exit": f"{cfg.exit_hhmm:04d}",
                "n": full_s["n"],
                "win_pct": round(full_s["win"], 1),
                "sl_pct": round(full_s["sl_pct"], 1),
                "raw_pf": 999.0 if math.isinf(full_s["raw_pf"]) else round(full_s["raw_pf"], 3),
                "net_pf": 999.0 if math.isinf(full_s["net_pf"]) else round(full_s["net_pf"], 3),
                "exp_r": round(full_s["exp_r"], 4),
                "tot_r": round(full_s["tot_r"], 2),
                "dd_r": round(full_s["dd_r"], 2),
                "fric_r": round(full_s["fric_r"], 4),
                "is_net_pf": 999.0 if math.isinf(is_s["net_pf"]) else round(is_s["net_pf"], 3),
                "oos_n": oos_s["n"],
                "oos_raw_pf": 999.0 if math.isinf(oos_s["raw_pf"]) else round(oos_s["raw_pf"], 3),
                "oos_net_pf": 999.0 if math.isinf(oos_s["net_pf"]) else round(oos_s["net_pf"], 3),
                "oos_tot_r": round(oos_s["tot_r"], 2),
                "_raw_pf_fmt": fmt_pf(full_s["raw_pf"]),
                "_net_pf_fmt": fmt_pf(full_s["net_pf"]),
                "_is_pf_fmt": fmt_pf(is_s["net_pf"]),
                "_oos_pf_fmt": fmt_pf(oos_s["net_pf"]),
            }
        )

    csv_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    csv_df.to_csv(out_dir / "diagnostic_summary.csv", index=False)

    elapsed = time.monotonic() - t0
    md = [
        f"# Controlled ORB Structure Diagnostic ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        f"- **Data:** `{audit_info['date_min']}` → `{audit_info['date_max']}` ({audit_info['trading_days']:,} days, {audit_info['equity_count']} equities) | Bias: `{audit_info['bias_mode']}`",
        f"- **Hygiene:** `{audit_info['quarantined_symbol_days']:,}` quarantined symbol-days (`manifest.csv` CA flags + `>=25%` jumps + `>15d` gaps + next 20 sessions) | 1-per-industry cap | `>10m` halt guard",
        f"- **Metrics:** `Raw PF` = **true 0-slippage, 0-fee signal edge** | `Fric/Tr` = total 2026 Angel One/NSE charges + `{slip:.1f} bps/side` slippage in R | `1R = ₹{args.risk_inr:,.0f}` | Runtime: `{elapsed:.1f}s`\n",
        f"## Block A: Exact Stage 1 `15m ORB` Shortlist (Target Sweep + Full-ORB SL `<= {MAX_SL_ADR_15M_FULL_ORB:.2f}x ADR`)",
        "| Variant | Exit | N | Win% | SL% | **Raw PF (0-Cost)** | **Net PF** | Exp (R) | Total R | Max DD | Fric/Tr | IS PF (<=24) | **OOS PF (25–26)** | OOS R |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in [x for x in rows if x["block"] == "A"]:
        md.append(
            f"| `{r['variant']}` | {r['exit']} | {r['n']} | {r['win_pct']:.1f}% | {r['sl_pct']:.1f}% | "
            f"**{r['_raw_pf_fmt']}** | **{r['_net_pf_fmt']}** | {r['exp_r']:+.3f}R | {r['tot_r']:+.1f}R | "
            f"{r['dd_r']:.1f}R | {r['fric_r']:.3f}R | {r['_is_pf_fmt']} | **{r['_oos_pf_fmt']}** | {r['oos_tot_r']:+.1f}R |"
        )

    md.extend(
        [
            f"\n## Block B: `5m ORB` Stop-Order Entry (`RVOL >= 2.0x`, No Dojis, Full ORB SL `<= {MAX_SL_ADR_5M_FULL_ORB:.2f}x ADR`)",
            "| Variant | Exit | N | Win% | SL% | **Raw PF (0-Cost)** | **Net PF** | Exp (R) | Total R | Max DD | Fric/Tr | IS PF (<=24) | **OOS PF (25–26)** | OOS R |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in [x for x in rows if x["block"] == "B"]:
        md.append(
            f"| `{r['variant']}` | {r['exit']} | {r['n']} | {r['win_pct']:.1f}% | {r['sl_pct']:.1f}% | "
            f"**{r['_raw_pf_fmt']}** | **{r['_net_pf_fmt']}** | {r['exp_r']:+.3f}R | {r['tot_r']:+.1f}R | "
            f"{r['dd_r']:.1f}R | {r['fric_r']:.3f}R | {r['_is_pf_fmt']} | **{r['_oos_pf_fmt']}** | {r['oos_tot_r']:+.1f}R |"
        )

    report = "\n".join(md) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(report)

    elig = [r for r in rows if r["n"] >= 30 and r["variant"] != "B4_ORB5_HOLD1510_2XSLIP"]
    best_net = max(elig, key=lambda x: (x["net_pf"], x["tot_r"])) if elig else rows[0]
    best_raw = max(elig, key=lambda x: (x["raw_pf"], x["tot_r"])) if elig else rows[0]
    tg_msg = (
        f"🔬 <b>ORB Structure Diagnostic Done (5Y)</b>\n"
        f"Best Raw (0-Cost): <code>{html.escape(best_raw['variant'])}</code> PF=<b>{best_raw['_raw_pf_fmt']}</b>\n"
        f"Best Net: <code>{html.escape(best_net['variant'])}</code> PF=<b>{best_net['_net_pf_fmt']}</b> "
        f"(OOS PF={best_net['_oos_pf_fmt']}, {best_net['tot_r']:+.1f}R)\n"
        f"<i>Full Block A & B tables saved in GitHub Actions Summary.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>ORB Structure Diagnostic Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
