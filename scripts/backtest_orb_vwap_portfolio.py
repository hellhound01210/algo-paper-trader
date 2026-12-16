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

# Stage 1 Scanner Parameters (aligned with scan_nifty200_morning.py)
MIN_ADR_PCT = 2.5
MIN_RVOL = 1.5
MIN_TURNOVER_CR = 5.0
MIN_CHG_PCT = 1.0
MAX_CLEAN_CHG_PCT = 4.0
MAX_EXT_CHG_PCT = 8.0
MAX_CLEAN_MOVE_ADR = 1.0
MAX_EXT_MOVE_ADR = 1.8
MAX_CLEAN_ORB_ADR = 0.85
MAX_EXT_ORB_ADR = 1.50
MAX_OVERNIGHT_GAP_PCT = 12.0     # Proxy to skip extreme news/split/circuit opens
VOL_SPIKE_MAX_SHARE = 0.72       # Post-shortlist veto if 09:15 alone exceeds 72% of 15m vol
PDH_WALL_MIN_ROOM_PCT = 0.005    # >= 0.5% room from 09:30 close if still behind PDH/PDL
TOP_CLEAN_LIMIT = 5
TOP_EXT_LIMIT = 2

# Data Hygiene Quarantine Parameters
CA_JUMP_PCT = 25.0
INTERIOR_GAP_DAYS = 15
QUARANTINE_SESSIONS = 20

# Stage 2 Strategy Parameters (aligned with audited 10-line checklist)
MIN_SL_ADR_RATIO = 0.12
MAX_SL_ADR_CLEAN = 0.30
MAX_SL_ADR_EXT_OR_HIT = 0.22
MAX_SL_ADR_COUNTER = 0.25
ATR_BUFFER_MULT = 0.20
VWAP_RECLAIM_PCT = 0.0012        # 0.12% close beyond VWAP on reclaim
FUEL_CAP_ADR_MULT = 1.50         # Cap TP inside 1.5x ADR from session extreme
WALL_FRONTRUN_PCT = 0.0015       # Front-run unbroken PDH/PDL by 0.15%
MIN_TP_R = 1.20                  # Minimum effective R:R after fuel/wall caps
BE_TRIGGER_R = 1.25
BE_COST_BUFFER_PCT = 0.0008      # ~0.08% cost cushion on breakeven stop
MAX_TRADES_PER_DAY = 2
DAILY_LOSS_STOP_R = -1.95
MAX_ADVERSE_OPEN_GAP_PCT = 0.0015  # Checklist #7 Marketable Limit (+/- 0.15% adverse cap)
IS_END_DATE = date(2024, 12, 31)
OOS_START_DATE = date(2025, 1, 1)


@dataclass(frozen=True)
class VariantConfig:
    name: str
    allow_orb: bool = True
    allow_vwap: bool = True
    use_be_125: bool = True
    trend_aligned_only: bool = False
    slippage_bps: float = 5.0


def compute_nse_angel_charges(buy_val: float, sell_val: float) -> float:
    """
    2026 NSE Cash Intraday (MIS) + Angel One exact fee schedule:
      - Angel One brokerage: min(₹20, max(₹5, 0.10% of order value)) per leg
      - STT: 0.025% on sell value only
      - NSE transaction + IPFT charges: 0.00307% on total turnover
      - SEBI turnover fees: 0.0001% (₹10/crore) on total turnover
      - GST: 18% on (brokerage + NSE txn/IPFT + SEBI fees)
      - Stamp duty: 0.003% on buy value only
    """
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
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(IST)
    else:
        dt = dt.dt.tz_convert(IST)
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    return df


def build_stage1_daily_features(
    data_dir: Path,
) -> tuple[pd.DataFrame, dict[date, bool], dict]:
    """
    Pass 1 (Streaming): Read each Parquet once to compute strictly causal daily features
    and 09:30 IST Opening Range snapshots across all symbols.
    """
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

        # Full-day OHLC for causal prior-day metrics (PDH, PDL, Prev Close, ADR)
        full_day = work.groupby("d", sort=True).agg(
            day_open=("open", "first"),
            day_high=("high", "max"),
            day_low=("low", "min"),
            day_close=("close", "last"),
        )

        # First 15-minute window: 09:15, 09:20, 09:25 bars (complete at 09:30:00 IST)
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

        daily = full_day.join(or_agg, how="left").join([v915, v920, v925], how="left")
        daily["or_vwap"] = np.where(
            daily["or_vol"] > 0,
            daily["or_turnover"] / daily["or_vol"],
            np.nan,
        )

        if meta["is_benchmark"]:
            has_niftybees = True
            valid_b = daily[(daily["or_bar_cnt"] == 3) & daily["or_vwap"].notna()]
            for d_val, row in valid_b.iterrows():
                bench_bias[d_val] = bool(row["or_close"] >= row["or_vwap"])
            continue

        # Strictly causal prior-day indicators (shifted by 1 trading day)
        daily["prev_close"] = daily["day_close"].shift(1)
        daily["pdh"] = daily["day_high"].shift(1)
        daily["pdl"] = daily["day_low"].shift(1)

        day_rng_pct = ((daily["day_high"] - daily["day_low"]) / daily["prev_close"]) * 100.0
        daily["adr_pct"] = day_rng_pct.shift(1).rolling(14, min_periods=10).mean()
        daily["med_or_vol"] = daily["or_vol"].shift(1).rolling(15, min_periods=10).median()

        # Strictly causal corporate-action & interior-gap quarantine (event day + next 20 sessions)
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
        daily = daily.reset_index().rename(columns={"index": "d"})
        daily_frames.append(daily)

    all_daily = pd.concat(daily_frames, ignore_index=True)

    # Fallback market bias if NIFTYBEES parquet was absent: equal-weighted 09:30 VWAP breadth
    if not has_niftybees:
        valid_eq = all_daily[
            (all_daily["or_bar_cnt"] == 3)
            & all_daily["or_vwap"].notna()
            & (~all_daily["quarantined"])
        ]
        breadth = (valid_eq["or_close"] >= valid_eq["or_vwap"]).groupby(valid_eq["d"]).mean()
        bench_bias = {d_val: bool(pct >= 0.50) for d_val, pct in breadth.items()}

    audit_info = {
        "parquet_count": len(parquets),
        "equity_count": int(all_daily["symbol"].nunique()),
        "has_niftybees": has_niftybees,
        "bias_mode": "NIFTYBEES 09:30 VWAP" if has_niftybees else "NIFTY 200 Equal-Weight Breadth Fallback",
        "quarantined_symbol_days": quarantined_rows_total,
        "date_min": all_daily["d"].min(),
        "date_max": all_daily["d"].max(),
        "trading_days": int(all_daily["d"].nunique()),
    }
    return all_daily, bench_bias, audit_info


def run_stage1_scanner(
    all_daily: pd.DataFrame,
    bench_bias: dict[date, bool],
) -> tuple[dict[date, list[dict]], pd.DataFrame]:
    """
    Apply exact 09:30 IST causal morning scanner filters to build the Top 5 Clean +
    Top 2 Extended Watch shortlists first (Telegram parity), then tag Checklist #3's
    single-bar 9:15 volume-spike veto post-shortlist without backfilling lower ranks.
    """
    df = all_daily.copy()
    df = df[
        (~df["quarantined"])
        & (df["or_bar_cnt"] == 3)
        & (df["prev_close"] > 0)
        & (df["pdh"] > 0)
        & (df["pdl"] > 0)
        & (df["adr_pct"] >= MIN_ADR_PCT)
        & (df["med_or_vol"] > 0)
        & (df["or_vwap"] > 0)
        & (df["or_vol"] > 0)
        & (df["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()

    df["rvol"] = df["or_vol"] / df["med_or_vol"]
    df["turnover_cr"] = df["or_turnover"] / 1e7
    df = df[(df["rvol"] >= MIN_RVOL) & (df["turnover_cr"] >= MIN_TURNOVER_CR)].copy()

    df["chg_pct"] = (df["or_close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["adr_rs"] = df["prev_close"] * (df["adr_pct"] / 100.0)
    df["move_adr"] = (df["or_close"] - df["prev_close"]).abs() / df["adr_rs"]
    df["orb_adr"] = (df["or_high"] - df["or_low"]) / df["adr_rs"]
    df["vol_0915_share"] = df["vol_0915"] / df["or_vol"]

    # Direction & ATP/VWAP alignment
    is_long = (df["chg_pct"] >= MIN_CHG_PCT) & (df["or_close"] >= df["or_vwap"])
    is_short = (df["chg_pct"] <= -MIN_CHG_PCT) & (df["or_close"] <= df["or_vwap"])
    df = df[is_long | is_short].copy()
    df["side"] = np.where(df["chg_pct"] > 0, "LONG", "SHORT")

    # PDH / PDL runway check using 09:30 close (matches live scanner LTP >= PDH / LTP <= PDL)
    long_clear = (df["or_close"] >= df["pdh"]) | (
        ((df["pdh"] - df["or_close"]) / df["or_close"]) >= PDH_WALL_MIN_ROOM_PCT
    )
    short_clear = (df["or_close"] <= df["pdl"]) | (
        ((df["or_close"] - df["pdl"]) / df["or_close"]) >= PDH_WALL_MIN_ROOM_PCT
    )
    df = df[np.where(df["side"] == "LONG", long_clear, short_clear)].copy()

    abs_chg = df["chg_pct"].abs()
    is_clean = (
        (abs_chg <= MAX_CLEAN_CHG_PCT)
        & (df["move_adr"] <= MAX_CLEAN_MOVE_ADR)
        & (df["orb_adr"] <= MAX_CLEAN_ORB_ADR)
    )
    is_ext = (
        (~is_clean)
        & (abs_chg <= MAX_EXT_CHG_PCT)
        & (df["move_adr"] <= MAX_EXT_MOVE_ADR)
        & (df["orb_adr"] <= MAX_EXT_ORB_ADR)
    )
    df["bucket"] = np.where(is_clean, "CLEAN", np.where(is_ext, "EXTENDED", "DROP"))
    df = df[df["bucket"] != "DROP"].copy()

    shortlist_by_date: dict[date, list[dict]] = {}
    watchlist_rows: list[dict] = []

    for d_val, grp in df.groupby("d", sort=True):
        bench_bull = bench_bias.get(d_val, True)
        clean_grp = grp[grp["bucket"] == "CLEAN"].sort_values("rvol", ascending=False)
        ext_grp = grp[grp["bucket"] == "EXTENDED"].sort_values("rvol", ascending=False)

        selected: list[dict] = []
        used_industries: set[str] = set()
        used_syms: set[str] = set()
        rank_order = 0

        for _, row in clean_grp.iterrows():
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
            used_syms.add(rec["symbol"])
            if len(selected) >= TOP_CLEAN_LIMIT:
                break

        ext_added = 0
        for _, row in ext_grp.iterrows():
            if row["symbol"] in used_syms:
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
            used_syms.add(rec["symbol"])
            ext_added += 1
            if ext_added >= TOP_EXT_LIMIT:
                break

        if selected:
            shortlist_by_date[d_val] = selected
            for rec in selected:
                watchlist_rows.append(
                    {
                        "date": d_val.isoformat(),
                        "rank": rec["rank_order"],
                        "bucket": rec["bucket"],
                        "symbol": rec["symbol"],
                        "industry": rec["industry"],
                        "side": rec["side"],
                        "bench_bias": "BULL" if bench_bull else "BEAR",
                        "or_close": round(float(rec["or_close"]), 2),
                        "chg_pct": round(float(rec["chg_pct"]), 2),
                        "rvol": round(float(rec["rvol"]), 2),
                        "adr_pct": round(float(rec["adr_pct"]), 2),
                        "orb_adr": round(float(rec["orb_adr"]), 2),
                        "turnover_cr": round(float(rec["turnover_cr"]), 2),
                        "vol_0915_share": round(float(rec["vol_0915_share"]), 3),
                        "vetoed_vol_spike": rec["vetoed_vol_spike"],
                    }
                )

    return shortlist_by_date, pd.DataFrame(watchlist_rows)


def preload_shortlisted_intraday_slices(
    data_dir: Path,
    shortlist_by_date: dict[date, list[dict]],
) -> dict[tuple[date, str], dict[str, np.ndarray]]:
    """
    Pass 2 (Targeted): Load each needed Parquet once, compute continuous causal 5m ATR(14),
    and compute strictly same-session prior-bar mean volume (no prior-day afternoon bleed)
    across 09:15..12:30 bars for shortlisted symbol-days.
    """
    dates_by_sym: dict[str, set[date]] = {}
    for d_val, cands in shortlist_by_date.items():
        for c in cands:
            if not c["vetoed_vol_spike"]:
                dates_by_sym.setdefault(c["symbol"], set()).add(d_val)

    slices: dict[tuple[date, str], dict[str, np.ndarray]] = {}

    for sym, needed_dates in dates_by_sym.items():
        pq_path = data_dir / f"{sym}.parquet"
        if not pq_path.exists():
            continue
        df = read_clean_parquet(pq_path)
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

        sub = df[df["d"].isin(needed_dates) & (df["hhmm"] <= 1230)]
        if sub.empty:
            continue

        for d_val, grp in sub.groupby("d", sort=False):
            o = grp["open"].to_numpy(dtype="float64")
            h = grp["high"].to_numpy(dtype="float64")
            l = grp["low"].to_numpy(dtype="float64")
            c = grp["close"].to_numpy(dtype="float64")
            v = grp["volume"].to_numpy(dtype="float64")
            hhmm = grp["hhmm"].to_numpy(dtype="int32")
            atr5 = grp["atr5"].to_numpy(dtype="float64")

            hlc3 = (h + l + c) / 3.0
            cum_vol = np.cumsum(v)
            cum_pv = np.cumsum(hlc3 * v)
            vwap = np.where(cum_vol > 0, cum_pv / cum_vol, c)
            sess_high = np.maximum.accumulate(h)
            sess_low = np.minimum.accumulate(l)

            # Strictly same-session prior-bar mean volume (zero prior-day afternoon mixing)
            sess_vol_mean_prev = np.full_like(v, np.nan)
            if len(v) > 1:
                sess_vol_mean_prev[1:] = cum_vol[:-1] / np.arange(1, len(v), dtype="float64")

            hhmm_to_idx = {int(t): idx for idx, t in enumerate(hhmm)}
            post_or_idx = int(np.searchsorted(hhmm, 930))
            slices[(d_val, sym)] = {
                "hhmm": hhmm,
                "hhmm_to_idx": hhmm_to_idx,
                "post_or_idx": post_or_idx,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "atr5": atr5,
                "sess_vol_mean_prev": sess_vol_mean_prev,
                "vwap": vwap,
                "sess_high": sess_high,
                "sess_low": sess_low,
            }

    return slices


def evaluate_signal(
    cand: dict,
    slc: dict,
    idx: int,
    t_hhmm: int,
    cfg: VariantConfig,
    risk_inr: float,
    capital_inr: float,
) -> dict | None:
    """Evaluate causal ORB / VWAP-PDH Bounce / VWAP Reclaim signal at bar `idx` close."""
    if idx < 1 or idx + 1 >= len(slc["hhmm"]):
        return None

    # Require next bar to be within 10 minutes (guards against multi-bar trading halts)
    next_hhmm = int(slc["hhmm"][idx + 1])
    cur_mins = (t_hhmm // 100) * 60 + (t_hhmm % 100)
    nxt_mins = (next_hhmm // 100) * 60 + (next_hhmm % 100)
    if nxt_mins - cur_mins > 10 or next_hhmm > 1225:
        return None

    o = float(slc["open"][idx])
    h = float(slc["high"][idx])
    l = float(slc["low"][idx])
    c = float(slc["close"][idx])
    v = float(slc["volume"][idx])
    atr5 = float(slc["atr5"][idx])
    sess_vmean = float(slc["sess_vol_mean_prev"][idx])
    vwap = float(slc["vwap"][idx])

    if not (math.isfinite(atr5) and atr5 > 0 and math.isfinite(sess_vmean) and sess_vmean > 0 and h > l):
        return None

    side = cand["side"]
    bucket = cand["bucket"]
    bench_side = "LONG" if cand["bench_bull"] else "SHORT"
    is_counter = side != bench_side
    if cfg.trend_aligned_only and is_counter:
        return None

    or_high = float(cand["or_high"])
    or_low = float(cand["or_low"])
    or_bar_avg_vol = float(cand["or_vol"]) / 3.0
    adr_rs = float(cand["adr_rs"])
    orb_adr = float(cand["orb_adr"])
    pdh = float(cand["pdh"])
    pdl = float(cand["pdl"])

    sess_high = float(slc["sess_high"][idx])
    sess_low = float(slc["sess_low"][idx])
    is_hit = (sess_high - sess_low) >= adr_rs

    max_sl_ratio = MAX_SL_ADR_EXT_OR_HIT if (bucket == "EXTENDED" or is_hit) else MAX_SL_ADR_CLEAN
    if is_counter:
        max_sl_ratio = min(max_sl_ratio, MAX_SL_ADR_COUNTER)
    min_sl_rs = MIN_SL_ADR_RATIO * adr_rs
    max_sl_rs = max_sl_ratio * adr_rs

    p_h = float(slc["high"][idx - 1])
    p_l = float(slc["low"][idx - 1])
    p_c = float(slc["close"][idx - 1])
    p_v = float(slc["volume"][idx - 1])
    p_vwap = float(slc["vwap"][idx - 1])
    p_svmean = float(slc["sess_vol_mean_prev"][idx - 1])
    post_or_idx = int(slc["post_or_idx"])

    setup_name = None
    sl_price = None

    # 1. 15m ORB Trigger (Clean Candidates only, fresh cross of ORH/ORL during 09:30..10:10 -> 09:35..10:15 fill)
    if cfg.allow_orb and bucket == "CLEAN" and 930 <= t_hhmm <= 1010:
        orb_vol_ok = (v >= 0.70 * or_bar_avg_vol) or (v >= 1.10 * p_v and v >= 0.50 * sess_vmean)
        if side == "LONG" and p_c <= or_high and c > or_high and c > vwap and c > o and orb_vol_ok:
            if orb_adr <= 0.50:
                cand_sl = or_low - ATR_BUFFER_MULT * atr5
                if (c - cand_sl) > max_sl_rs:
                    # Never tighten tighter than the breakout candle's own low
                    cand_sl = min(vwap, l) - ATR_BUFFER_MULT * atr5
            else:
                # Wide ORB: structure behind min(VWAP, breakout bar low); skip if > max_sl_rs
                cand_sl = min(vwap, l) - ATR_BUFFER_MULT * atr5
            setup_name = "ORB_15M"
            sl_price = cand_sl
        elif side == "SHORT" and p_c >= or_low and c < or_low and c < vwap and c < o and orb_vol_ok:
            if orb_adr <= 0.50:
                cand_sl = or_high + ATR_BUFFER_MULT * atr5
                if (cand_sl - c) > max_sl_rs:
                    cand_sl = max(vwap, h) + ATR_BUFFER_MULT * atr5
            else:
                cand_sl = max(vwap, h) + ATR_BUFFER_MULT * atr5
            setup_name = "ORB_15M"
            sl_price = cand_sl

    # 2. VWAP / PDH-PDL Pullback Bounce (1-bar or 2-bar shelf) & VWAP Reclaim (09:35..11:10 -> 09:40..11:15)
    if setup_name is None and cfg.allow_vwap and 935 <= t_hhmm <= 1110:
        def support_levels(bar_i: int) -> list[float]:
            lvls = [float(slc["vwap"][bar_i])]
            if side == "LONG":
                if pdh > 0 and float(slc["sess_high"][bar_i]) >= pdh and c > pdh:
                    lvls.append(pdh)
            else:
                if pdl > 0 and float(slc["sess_low"][bar_i]) <= pdl and c < pdl:
                    lvls.append(pdl)
            return lvls

        if side == "LONG":
            # Check 1-bar bounce (idx-1) or 2-bar shelf (touch on idx-2, quiet hold on idx-1)
            if c > o and c > vwap and c > p_h and v > p_v:
                pb_indices = [idx - 1]
                if idx >= 2 and math.isfinite(p_svmean) and p_v < p_svmean and p_c >= p_vwap * 0.9985:
                    pb_indices.append(idx - 2)
                for pb_i in pb_indices:
                    pb_v = float(slc["volume"][pb_i])
                    pb_svmean = float(slc["sess_vol_mean_prev"][pb_i])
                    if not (math.isfinite(pb_svmean) and pb_v < pb_svmean):
                        continue
                    pb_l = float(slc["low"][pb_i])
                    pb_c = float(slc["close"][pb_i])
                    matched_sup = None
                    for sup in support_levels(pb_i):
                        if pb_l <= sup * 1.0025 and pb_c >= sup * 0.9985:
                            matched_sup = sup
                            break
                    if matched_sup is not None:
                        shelf_low = float(np.min(slc["low"][pb_i : idx + 1]))
                        setup_name = "VWAP_BOUNCE"
                        sl_price = min(shelf_low, matched_sup) - ATR_BUFFER_MULT * atr5
                        break

            # VWAP Reclaim: prior bar closed < VWAP, trigger closes >= +0.12% above VWAP on rising volume
            if (
                setup_name is None
                and p_c < p_vwap
                and c >= vwap * (1.0 + VWAP_RECLAIM_PCT)
                and c > o
                and v > p_v
            ):
                base_start = min(idx, max(post_or_idx, idx - 3))
                base_low = float(np.min(slc["low"][base_start : idx + 1]))
                setup_name = "VWAP_RECLAIM"
                sl_price = min(base_low, vwap) - ATR_BUFFER_MULT * atr5
        else:
            if c < o and c < vwap and c < p_l and v > p_v:
                pb_indices = [idx - 1]
                if idx >= 2 and math.isfinite(p_svmean) and p_v < p_svmean and p_c <= p_vwap * 1.0015:
                    pb_indices.append(idx - 2)
                for pb_i in pb_indices:
                    pb_v = float(slc["volume"][pb_i])
                    pb_svmean = float(slc["sess_vol_mean_prev"][pb_i])
                    if not (math.isfinite(pb_svmean) and pb_v < pb_svmean):
                        continue
                    pb_h = float(slc["high"][pb_i])
                    pb_c = float(slc["close"][pb_i])
                    matched_sup = None
                    for sup in support_levels(pb_i):
                        if pb_h >= sup * 0.9975 and pb_c <= sup * 1.0015:
                            matched_sup = sup
                            break
                    if matched_sup is not None:
                        shelf_high = float(np.max(slc["high"][pb_i : idx + 1]))
                        setup_name = "VWAP_BOUNCE"
                        sl_price = max(shelf_high, matched_sup) + ATR_BUFFER_MULT * atr5
                        break

            if (
                setup_name is None
                and p_c > p_vwap
                and c <= vwap * (1.0 - VWAP_RECLAIM_PCT)
                and c < o
                and v > p_v
            ):
                base_start = min(idx, max(post_or_idx, idx - 3))
                base_high = float(np.max(slc["high"][base_start : idx + 1]))
                setup_name = "VWAP_RECLAIM"
                sl_price = max(base_high, vwap) + ATR_BUFFER_MULT * atr5

    if setup_name is None or sl_price is None:
        return None

    sl_dist = (c - sl_price) if side == "LONG" else (sl_price - c)
    if sl_dist < min_sl_rs or sl_dist > max_sl_rs:
        return None

    # Target R-multiple capped by daily ADR fuel (1.5x ADR) and unbroken PDH/PDL walls
    is_late_vwap = setup_name.startswith("VWAP") and t_hhmm >= 1015
    target_r = 1.5 if (is_counter or bucket == "EXTENDED" or is_hit or is_late_vwap) else 2.0

    if side == "LONG":
        raw_tp = c + target_r * sl_dist
        fuel_cap = sess_low + FUEL_CAP_ADR_MULT * adr_rs
        tp_price = min(raw_tp, fuel_cap)
        if c < pdh:
            tp_price = min(tp_price, pdh * (1.0 - WALL_FRONTRUN_PCT))
        eff_r = (tp_price - c) / sl_dist
    else:
        raw_tp = c - target_r * sl_dist
        fuel_cap = sess_high - FUEL_CAP_ADR_MULT * adr_rs
        tp_price = max(raw_tp, fuel_cap)
        if c > pdl:
            tp_price = max(tp_price, pdl * (1.0 + WALL_FRONTRUN_PCT))
        eff_r = (c - tp_price) / sl_dist

    if eff_r < MIN_TP_R:
        return None

    # Pre-check sizing at signal close; re-validated pre-slippage at bar_open
    planned_qty = int(risk_inr // sl_dist)
    max_qty_margin = int((capital_inr * 2.5) // c)
    if min(planned_qty, max_qty_margin) < 1:
        return None

    return {
        "symbol": cand["symbol"],
        "industry": cand["industry"],
        "bucket": bucket,
        "rank_order": int(cand["rank_order"]),
        "side": side,
        "is_counter": is_counter,
        "setup": setup_name,
        "signal_hhmm": t_hhmm,
        "target_hhmm": next_hhmm,
        "signal_close": c,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "min_sl_rs": min_sl_rs,
        "max_sl_rs": max_sl_rs,
        "planned_qty": planned_qty,
        "adr_rs": adr_rs,
        "rvol": float(cand["rvol"]),
        "is_hit": is_hit,
    }


def close_trade_record(
    d_val: date,
    pos: dict,
    exit_hhmm: int,
    raw_exit_price: float,
    exit_reason: str,
    slip_frac: float,
    risk_inr: float,
) -> dict:
    # Apply exit slippage on market stops and time exits; limit TP fills at target price
    if exit_reason == "TP":
        fill_exit = raw_exit_price
    elif pos["side"] == "LONG":
        fill_exit = raw_exit_price * (1.0 - slip_frac)
    else:
        fill_exit = raw_exit_price * (1.0 + slip_frac)

    qty = pos["qty"]
    entry = pos["entry_price"]
    if pos["side"] == "LONG":
        buy_val = entry * qty
        sell_val = fill_exit * qty
        gross_pnl = (fill_exit - entry) * qty
    else:
        sell_val = entry * qty
        buy_val = fill_exit * qty
        gross_pnl = (entry - fill_exit) * qty

    charges = compute_nse_angel_charges(buy_val, sell_val)
    net_pnl = gross_pnl - charges

    return {
        "date": d_val,
        "year": d_val.year,
        "symbol": pos["symbol"],
        "industry": pos["industry"],
        "bucket": pos["bucket"],
        "setup": pos["setup"],
        "side": pos["side"],
        "alignment": "COUNTER_INDEX" if pos["is_counter"] else "WITH_INDEX",
        "entry_hhmm": pos["entry_hhmm"],
        "exit_hhmm": exit_hhmm,
        "exit_reason": exit_reason,
        "qty": qty,
        "margin_capped": bool(pos["margin_capped"]),
        "entry_price": round(entry, 4),
        "sl_price": round(pos["initial_sl"], 4),
        "tp_price": round(pos["tp_price"], 4),
        "exit_price": round(fill_exit, 4),
        "actual_r_dist": round(pos["actual_r_dist"], 4),
        "actual_tp_r": round(pos["actual_tp_r"], 3),
        "be_triggered": bool(pos["be_active"]),
        "gross_pnl": round(gross_pnl, 2),
        "charges_inr": round(charges, 2),
        "net_pnl": round(net_pnl, 2),
        "gross_r": round(gross_pnl / risk_inr, 4),
        "net_r": round(net_pnl / risk_inr, 4),
        "cost_r": round(charges / risk_inr, 4),
    }


def run_portfolio_backtest(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    cfg: VariantConfig,
    risk_inr: float,
    capital_inr: float,
) -> pd.DataFrame:
    """
    Stage 2: Strict chronological portfolio simulation enforcing 2-trade/day cap,
    -2R daily stop, +/-0.15% Marketable Limit adverse open protection, pre-slippage
    risk/sizing validation at bar_open, worst-case SL-before-TP ordering, and 2026 NSE costs.
    """
    slip_frac = cfg.slippage_bps / 10000.0
    all_trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = [c for c in shortlist_by_date[d_val] if not c["vetoed_vol_spike"]]
        if not cands:
            continue

        day_slices = {}
        ts_union: set[int] = set()
        for c in cands:
            slc = slices.get((d_val, c["symbol"]))
            if slc is not None:
                day_slices[c["symbol"]] = slc
                for t in slc["hhmm"]:
                    if int(t) >= 930:
                        ts_union.add(int(t))
        if not ts_union:
            continue

        open_positions: dict[str, dict] = {}
        pending_entries: list[dict] = []
        symbols_traded: set[str] = set()
        invalidated_syms: set[str] = set()
        trades_today = 0
        realized_r_today = 0.0

        for t_hhmm in sorted(ts_union):
            # Step A: Execute pending entries scheduled for t_hhmm open
            still_pending: list[dict] = []
            ready_now: list[dict] = []
            for p in pending_entries:
                if p["target_hhmm"] == t_hhmm:
                    ready_now.append(p)
                elif p["target_hhmm"] > t_hhmm:
                    still_pending.append(p)
            pending_entries = still_pending

            ready_now.sort(key=lambda x: x["rank_order"])
            for order in ready_now:
                sym = order["symbol"]
                if (
                    trades_today >= MAX_TRADES_PER_DAY
                    or realized_r_today <= DAILY_LOSS_STOP_R
                    or sym in symbols_traded
                    or sym in open_positions
                ):
                    continue
                # Guard: No two simultaneous same-direction counter-trend positions
                if order["is_counter"] and any(
                    pos["is_counter"] and pos["side"] == order["side"]
                    for pos in open_positions.values()
                ):
                    continue

                slc = day_slices.get(sym)
                if slc is None or t_hhmm not in slc["hhmm_to_idx"]:
                    continue
                b_idx = slc["hhmm_to_idx"][t_hhmm]
                bar_open = float(slc["open"][b_idx])
                bar_high = float(slc["high"][b_idx])
                bar_low = float(slc["low"][b_idx])

                # Skip circuit-locked bars
                if bar_high <= bar_low:
                    continue

                # Checklist #7 Marketable Limit: reject adverse open gaps > 0.15%; allow favorable opens
                sig_c = order["signal_close"]
                adverse_gap = (
                    (bar_open - sig_c) / sig_c
                    if order["side"] == "LONG"
                    else (sig_c - bar_open) / sig_c
                )
                if adverse_gap > MAX_ADVERSE_OPEN_GAP_PCT:
                    continue

                # Pre-slippage risk, R:R, and sizing check at bar_open (keeps 2x slippage stress on identical sample)
                if order["side"] == "LONG":
                    open_sl_dist = bar_open - order["sl_price"]
                    open_tp_dist = order["tp_price"] - bar_open
                else:
                    open_sl_dist = order["sl_price"] - bar_open
                    open_tp_dist = bar_open - order["tp_price"]

                if open_sl_dist <= 0 or open_sl_dist > order["max_sl_rs"]:
                    continue
                if (open_tp_dist / open_sl_dist) < MIN_TP_R:
                    continue

                risk_qty = min(order["planned_qty"], int(risk_inr // open_sl_dist))
                max_qty_margin = int((capital_inr * 2.5) // bar_open)
                margin_capped = risk_qty > max_qty_margin
                qty = min(risk_qty, max_qty_margin)
                if qty < 1:
                    continue

                fill_entry = (
                    bar_open * (1.0 + slip_frac)
                    if order["side"] == "LONG"
                    else bar_open * (1.0 - slip_frac)
                )
                if order["side"] == "LONG":
                    actual_sl_dist = fill_entry - order["sl_price"]
                    actual_tp_dist = order["tp_price"] - fill_entry
                    be_price = fill_entry * (1.0 + BE_COST_BUFFER_PCT)
                else:
                    actual_sl_dist = order["sl_price"] - fill_entry
                    actual_tp_dist = fill_entry - order["tp_price"]
                    be_price = fill_entry * (1.0 - BE_COST_BUFFER_PCT)

                if actual_sl_dist <= 0 or actual_tp_dist <= 0:
                    continue
                actual_tp_r = actual_tp_dist / actual_sl_dist

                open_positions[sym] = {
                    **order,
                    "entry_hhmm": t_hhmm,
                    "entry_price": fill_entry,
                    "initial_sl": order["sl_price"],
                    "active_sl": order["sl_price"],
                    "actual_r_dist": actual_sl_dist,
                    "actual_tp_r": actual_tp_r,
                    "qty": qty,
                    "margin_capped": margin_capped,
                    "be_price": be_price,
                    "be_active": False,
                }
                trades_today += 1
                symbols_traded.add(sym)

            # Step B: Manage all open positions on bar t_hhmm (worst-case intrabar ordering)
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                slc = day_slices[sym]
                if t_hhmm not in slc["hhmm_to_idx"]:
                    continue
                b_idx = slc["hhmm_to_idx"][t_hhmm]
                b_o = float(slc["open"][b_idx])
                b_h = float(slc["high"][b_idx])
                b_l = float(slc["low"][b_idx])
                b_c = float(slc["close"][b_idx])

                if t_hhmm >= 1230:
                    rec = close_trade_record(d_val, pos, t_hhmm, b_o, "TIME_1230", slip_frac, risk_inr)
                    all_trades.append(rec)
                    realized_r_today += rec["net_r"]
                    del open_positions[sym]
                    continue

                is_entry_bar = t_hhmm == pos["entry_hhmm"]
                sl_lvl = pos["active_sl"]
                tp_lvl = pos["tp_price"]

                if pos["side"] == "LONG":
                    sl_hit = b_l <= sl_lvl
                    tp_hit = b_h >= tp_lvl
                    if sl_hit:
                        raw_exit = sl_lvl if is_entry_bar else min(b_o, sl_lvl)
                        reason = "BE" if pos["be_active"] else "SL"
                        rec = close_trade_record(d_val, pos, t_hhmm, raw_exit, reason, slip_frac, risk_inr)
                        all_trades.append(rec)
                        realized_r_today += rec["net_r"]
                        del open_positions[sym]
                        continue
                    if tp_hit:
                        raw_exit = tp_lvl if is_entry_bar else max(b_o, tp_lvl)
                        rec = close_trade_record(d_val, pos, t_hhmm, raw_exit, "TP", slip_frac, risk_inr)
                        all_trades.append(rec)
                        realized_r_today += rec["net_r"]
                        del open_positions[sym]
                        continue
                    if (
                        cfg.use_be_125
                        and not pos["be_active"]
                        and b_h >= pos["entry_price"] + BE_TRIGGER_R * pos["actual_r_dist"]
                        and b_c > pos["be_price"]
                    ):
                        pos["be_active"] = True
                        pos["active_sl"] = pos["be_price"]
                else:
                    sl_hit = b_h >= sl_lvl
                    tp_hit = b_l <= tp_lvl
                    if sl_hit:
                        raw_exit = sl_lvl if is_entry_bar else max(b_o, sl_lvl)
                        reason = "BE" if pos["be_active"] else "SL"
                        rec = close_trade_record(d_val, pos, t_hhmm, raw_exit, reason, slip_frac, risk_inr)
                        all_trades.append(rec)
                        realized_r_today += rec["net_r"]
                        del open_positions[sym]
                        continue
                    if tp_hit:
                        raw_exit = tp_lvl if is_entry_bar else min(b_o, tp_lvl)
                        rec = close_trade_record(d_val, pos, t_hhmm, raw_exit, "TP", slip_frac, risk_inr)
                        all_trades.append(rec)
                        realized_r_today += rec["net_r"]
                        del open_positions[sym]
                        continue
                    if (
                        cfg.use_be_125
                        and not pos["be_active"]
                        and b_l <= pos["entry_price"] - BE_TRIGGER_R * pos["actual_r_dist"]
                        and b_c < pos["be_price"]
                    ):
                        pos["be_active"] = True
                        pos["active_sl"] = pos["be_price"]

            # Step C: Check invalidation and evaluate new signals at bar t_hhmm close
            if t_hhmm <= 1110 and trades_today < MAX_TRADES_PER_DAY and realized_r_today > DAILY_LOSS_STOP_R:
                pending_syms = {p["symbol"] for p in pending_entries}
                for cand in cands:
                    sym = cand["symbol"]
                    if (
                        sym in symbols_traded
                        or sym in invalidated_syms
                        or sym in open_positions
                        or sym in pending_syms
                    ):
                        continue
                    slc = day_slices.get(sym)
                    if slc is None or t_hhmm not in slc["hhmm_to_idx"]:
                        continue
                    b_idx = slc["hhmm_to_idx"][t_hhmm]
                    b_c = float(slc["close"][b_idx])
                    b_vwap = float(slc["vwap"][b_idx])
                    or_mid = 0.5 * (float(cand["or_high"]) + float(cand["or_low"]))

                    # Checklist #8 setup invalidation
                    if cand["side"] == "LONG":
                        shelf = (
                            float(cand["pdh"])
                            if (float(cand["or_close"]) >= float(cand["pdh"]) >= float(cand["or_low"]))
                            else or_mid
                        )
                        if b_c < b_vwap and b_c < shelf:
                            invalidated_syms.add(sym)
                            continue
                    else:
                        shelf = (
                            float(cand["pdl"])
                            if (float(cand["or_close"]) <= float(cand["pdl"]) <= float(cand["or_high"]))
                            else or_mid
                        )
                        if b_c > b_vwap and b_c > shelf:
                            invalidated_syms.add(sym)
                            continue

                    sig = evaluate_signal(cand, slc, b_idx, t_hhmm, cfg, risk_inr, capital_inr)
                    if sig is not None:
                        pending_entries.append(sig)

        # Fallback: close any position whose ticker lacked a 12:30 bar at its last bar <= 12:30 close
        for sym, pos in list(open_positions.items()):
            slc = day_slices[sym]
            last_hhmm = int(slc["hhmm"][-1])
            last_close = float(slc["close"][-1])
            rec = close_trade_record(d_val, pos, last_hhmm, last_close, "TIME_1230", slip_frac, risk_inr)
            all_trades.append(rec)

    return pd.DataFrame(all_trades)


def summarize_trades(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "trades": 0,
            "win_pct": 0.0,
            "gross_pf": 0.0,
            "net_pf": 0.0,
            "exp_r": 0.0,
            "total_r": 0.0,
            "max_dd_r": 0.0,
            "avg_cost_r": 0.0,
            "margin_capped_pct": 0.0,
            "net_pnl": 0.0,
        }

    gross_wins = float(df.loc[df["gross_r"] > 0, "gross_r"].sum())
    gross_losses = float(-df.loc[df["gross_r"] < 0, "gross_r"].sum())
    net_wins = float(df.loc[df["net_r"] > 0, "net_r"].sum())
    net_losses = float(-df.loc[df["net_r"] < 0, "net_r"].sum())

    gross_pf = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")
    net_pf = (net_wins / net_losses) if net_losses > 0 else float("inf")

    cum_r = df["net_r"].to_numpy(dtype="float64").cumsum()
    equity = np.concatenate(([0.0], cum_r))
    peaks = np.maximum.accumulate(equity)
    max_dd_r = float((peaks - equity).max())

    return {
        "trades": int(len(df)),
        "win_pct": float((df["net_r"] > 0).mean() * 100.0),
        "gross_pf": gross_pf,
        "net_pf": net_pf,
        "exp_r": float(df["net_r"].mean()),
        "total_r": float(df["net_r"].sum()),
        "max_dd_r": max_dd_r,
        "avg_cost_r": float(df["cost_r"].mean()),
        "margin_capped_pct": float(df["margin_capped"].mean() * 100.0) if "margin_capped" in df.columns else 0.0,
        "net_pnl": float(df["net_pnl"].sum()),
    }


def fmt_pf(val: float) -> str:
    return "inf" if math.isinf(val) else f"{val:.2f}"


def build_breakdown_table(df: pd.DataFrame, group_col: str) -> str:
    if df.empty:
        return "_No trades._\n"
    lines = [
        f"| {group_col} | Trades | Win% | Gross PF | Net PF | Exp (R) | Total (R) | Max DD (R) | Avg Cost (R) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, grp in df.groupby(group_col, sort=True):
        s = summarize_trades(grp)
        lines.append(
            f"| **{key}** | {s['trades']} | {s['win_pct']:.1f}% | {fmt_pf(s['gross_pf'])} | "
            f"**{fmt_pf(s['net_pf'])}** | {s['exp_r']:+.3f}R | {s['total_r']:+.1f}R | "
            f"{s['max_dd_r']:.1f}R | {s['avg_cost_r']:.3f}R |"
        )
    return "\n".join(lines) + "\n"


def fmt_audit_rows(sub: pd.DataFrame) -> list[str]:
    if sub.empty:
        return ["_None._"]
    out = [
        "| Date | Symbol | Setup | Side | Time | Entry | SL | TP | Exit | Reason | Net R |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for _, tr in sub.iterrows():
        out.append(
            f"| {tr['date']} | **{tr['symbol']}** | {tr['setup']} | {tr['side']} | "
            f"{int(tr['entry_hhmm']):04d}→{int(tr['exit_hhmm']):04d} | {tr['entry_price']:.2f} | "
            f"{tr['sl_price']:.2f} | {tr['tp_price']:.2f} | {tr['exit_price']:.2f} | "
            f"{tr['exit_reason']} | {tr['net_r']:+.2f}R |"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 + Stage 2 NIFTY 200 ORB/VWAP Portfolio Backtester")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m", help="Directory with 5m Parquets")
    parser.add_argument("--out-dir", type=str, default="results/orb_vwap_backtest", help="Report & CSV output directory")
    parser.add_argument("--risk-inr", type=float, default=1000.0, help="Fixed 1R risk per trade in INR (default: 1000)")
    parser.add_argument("--capital-inr", type=float, default=100000.0, help="Reference account equity for 5x MIS cap")
    parser.add_argument("--slippage-bps", type=float, default=5.0, help="Baseline slippage per side in bps (default: 5)")
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pass 1: Building causal daily & 09:30 ORB features from {data_dir}...")
    all_daily, bench_bias, audit_info = build_stage1_daily_features(data_dir)
    shortlist_by_date, watchlist_df = run_stage1_scanner(all_daily, bench_bias)
    watchlist_df.to_csv(out_dir / "daily_watchlist.csv", index=False)

    vetoed_cnt = int(watchlist_df["vetoed_vol_spike"].sum()) if not watchlist_df.empty else 0
    print(
        f"Stage 1 complete: {len(shortlist_by_date)} active mornings, "
        f"{len(watchlist_df):,} shortlisted symbol-days "
        f"({vetoed_cnt:,} post-shortlist 9:15 spike vetoes)."
    )

    print("Pass 2: Preloading targeted 09:15-12:30 5m slices for non-vetoed shortlisted symbol-days...")
    slices = preload_shortlisted_intraday_slices(data_dir, shortlist_by_date)
    print(f"Preloaded {len(slices):,} intraday slices in {time.monotonic() - t0:.1f}s.")

    base_slip = float(args.slippage_bps)
    variants = [
        VariantConfig("FULL_PLAYBOOK_BE125", allow_orb=True, allow_vwap=True, use_be_125=True, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("FULL_FIXED_TP_NO_BE", allow_orb=True, allow_vwap=True, use_be_125=False, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("ORB_ONLY_BE125", allow_orb=True, allow_vwap=False, use_be_125=True, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("ORB_ONLY_NO_BE", allow_orb=True, allow_vwap=False, use_be_125=False, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("VWAP_ONLY_BE125", allow_orb=False, allow_vwap=True, use_be_125=True, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("VWAP_ONLY_NO_BE", allow_orb=False, allow_vwap=True, use_be_125=False, trend_aligned_only=False, slippage_bps=base_slip),
        VariantConfig("TREND_ALIGNED_ONLY", allow_orb=True, allow_vwap=True, use_be_125=True, trend_aligned_only=True, slippage_bps=base_slip),
        VariantConfig("STRESS_2X_SLIPPAGE", allow_orb=True, allow_vwap=True, use_be_125=True, trend_aligned_only=False, slippage_bps=base_slip * 2.0),
    ]

    ablation_rows: list[dict] = []
    primary_trades = pd.DataFrame()
    primary_margin_capped_pct = 0.0

    for cfg in variants:
        tdf = run_portfolio_backtest(shortlist_by_date, slices, cfg, args.risk_inr, args.capital_inr)
        full_s = summarize_trades(tdf)
        if cfg.name == "FULL_PLAYBOOK_BE125":
            primary_trades = tdf
            primary_margin_capped_pct = full_s["margin_capped_pct"]
            tdf.to_csv(out_dir / "trades_full_playbook.csv", index=False)
        elif cfg.name in {"FULL_FIXED_TP_NO_BE", "ORB_ONLY_NO_BE", "VWAP_ONLY_NO_BE"}:
            tdf.to_csv(out_dir / f"trades_{cfg.name.lower()}.csv", index=False)

        is_df = tdf[tdf["date"] <= IS_END_DATE] if not tdf.empty else tdf
        oos_df = tdf[tdf["date"] >= OOS_START_DATE] if not tdf.empty else tdf
        is_s = summarize_trades(is_df)
        oos_s = summarize_trades(oos_df)

        ablation_rows.append(
            {
                "variant": cfg.name,
                "slip_bps": cfg.slippage_bps,
                "full_trades": full_s["trades"],
                "full_win_pct": round(full_s["win_pct"], 1),
                "full_gross_pf": round(full_s["gross_pf"], 3) if not math.isinf(full_s["gross_pf"]) else 999.0,
                "full_net_pf": round(full_s["net_pf"], 3) if not math.isinf(full_s["net_pf"]) else 999.0,
                "full_exp_r": round(full_s["exp_r"], 4),
                "full_total_r": round(full_s["total_r"], 2),
                "full_dd_r": round(full_s["max_dd_r"], 2),
                "full_cost_r": round(full_s["avg_cost_r"], 4),
                "margin_capped_pct": round(full_s["margin_capped_pct"], 1),
                "is_trades": is_s["trades"],
                "is_net_pf": round(is_s["net_pf"], 3) if not math.isinf(is_s["net_pf"]) else 999.0,
                "is_total_r": round(is_s["total_r"], 2),
                "oos_trades": oos_s["trades"],
                "oos_net_pf": round(oos_s["net_pf"], 3) if not math.isinf(oos_s["net_pf"]) else 999.0,
                "oos_exp_r": round(oos_s["exp_r"], 4),
                "oos_total_r": round(oos_s["total_r"], 2),
                "oos_dd_r": round(oos_s["max_dd_r"], 2),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "ablation_summary.csv", index=False)

    eligible_oos = [r for r in ablation_rows if r["oos_trades"] >= 30 and r["variant"] != "STRESS_2X_SLIPPAGE"]
    top_oos = max(eligible_oos, key=lambda r: (r["oos_net_pf"], r["oos_total_r"])) if eligible_oos else None

    # Latest-day Stage 1 parity snapshot (e.g., 2026-12-15)
    latest_d = max(shortlist_by_date.keys()) if shortlist_by_date else None
    parity_lines = []
    if latest_d is not None:
        for rec in shortlist_by_date[latest_d]:
            veto_tag = " **[VETO: 9:15 SPIKE]**" if rec["vetoed_vol_spike"] else ""
            parity_lines.append(
                f"- `{rec['bucket']}` #{rec['rank_order']} **{rec['symbol']}** [{rec['industry']}] "
                f"{rec['side']} | Chg {rec['chg_pct']:+.2f}% | RVOL {rec['rvol']:.2f}x | "
                f"ADR {rec['adr_pct']:.1f}% | ORB {rec['orb_adr']:.2f}x | "
                f"TO ₹{rec['turnover_cr']:.1f}Cr | 9:15 Vol Share {rec['vol_0915_share']*100:.0f}%{veto_tag}"
            )

    elapsed = time.monotonic() - t0
    md_parts = [
        f"# Stage 1 + Stage 2 ORB/VWAP Portfolio Backtest ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        "## 1. Dataset, Bias & Friction Audit",
        f"- **Data Window:** `{audit_info['date_min']}` → `{audit_info['date_max']}` ({audit_info['trading_days']:,} trading days, {audit_info['equity_count']} equities)",
        f"- **Market Bias Source:** `{audit_info['bias_mode']}` (`NIFTYBEES` present: `{audit_info['has_niftybees']}`)",
        f"- **CA / Gap Quarantine:** `{audit_info['quarantined_symbol_days']:,}` symbol-days excluded (`>={CA_JUMP_PCT:.0f}%` overnight jumps or `>{INTERIOR_GAP_DAYS}d` gaps + next `{QUARANTINE_SESSIONS}` sessions)",
        f"- **Stage 1 Shortlist:** `{len(shortlist_by_date):,}` active mornings (`{len(watchlist_df):,}` shortlisted symbol-days | `{vetoed_cnt:,}` vetoed for `>72%` single-bar `9:15` spike)",
        f"- **Sizing & Margin Cap:** Fixed `1R = ₹{args.risk_inr:,.0f}` | Capital `₹{args.capital_inr:,.0f}` (2.5x/slot, 5x MIS cap) | Primary playbook margin-capped trades: **`{primary_margin_capped_pct:.1f}%`**",
        f"- **Execution & Friction:** Marketable Limit (`<=0.15%` adverse open gap, `>={MIN_TP_R:.2f}R` pre-slippage floor) | Angel One (`min(₹20, max(₹5, 0.1%))`/leg) + 2026 NSE STT (`0.025%` sell), NSE txn+IPFT (`0.00307%`), SEBI (`0.0001%`), Stamp (`0.003%` buy), `18%` GST + `{base_slip:.1f} bps/side` slippage",
        f"- **Runtime:** `{elapsed:.1f}s`\n",
        "## 2. 8-Variant Ablation & IS (`<=2024`) vs. OOS (`2025–2026`) Comparison",
        "| Variant | Full N | Win% | Gross PF | **Net PF** | Exp (R) | Total R | Max DD | Cost/Tr | **IS PF (<=24)** | **OOS N (25–26)** | **OOS PF** | **OOS Total R** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ablation_rows:
        md_parts.append(
            f"| `{r['variant']}` | {r['full_trades']} | {r['full_win_pct']:.1f}% | {r['full_gross_pf']:.2f} | "
            f"**{r['full_net_pf']:.2f}** | {r['full_exp_r']:+.3f}R | {r['full_total_r']:+.1f}R | "
            f"{r['full_dd_r']:.1f}R | {r['full_cost_r']:.3f}R | {r['is_net_pf']:.2f} ({r['is_total_r']:+.1f}R) | "
            f"{r['oos_trades']} | **{r['oos_net_pf']:.2f}** | **{r['oos_total_r']:+.1f}R** |"
        )

    if top_oos is not None:
        md_parts.append(
            f"\n> **Top OOS Variant (`N >= 30`):** `{top_oos['variant']}` — "
            f"OOS Net PF **`{top_oos['oos_net_pf']:.2f}`** (`{top_oos['oos_total_r']:+.1f}R` over `{top_oos['oos_trades']}` trades, DD `{top_oos['oos_dd_r']:.1f}R`)."
        )

    md_parts.extend(
        [
            "\n## 3. Primary Playbook (`FULL_PLAYBOOK_BE125`) Deep Breakdown",
            "### By Calendar Year",
            build_breakdown_table(primary_trades, "year"),
            "### By Setup Type",
            build_breakdown_table(primary_trades, "setup"),
            "### By Scanner Bucket",
            build_breakdown_table(primary_trades, "bucket"),
            "### By Side (Survivorship Check: Long vs Short)",
            build_breakdown_table(primary_trades, "side"),
            "### By Index Alignment",
            build_breakdown_table(primary_trades, "alignment"),
            "### By Exit Reason",
            build_breakdown_table(primary_trades, "exit_reason"),
            f"## 4. Stage 1 Live-Scanner Parity Check (`{latest_d}`)",
            "\n".join(parity_lines) if parity_lines else "_No candidates on latest date._",
        ]
    )

    if not primary_trades.empty:
        recent_desc = primary_trades.sort_values(["date", "entry_hhmm"], ascending=[False, False])
        latest_trades = recent_desc[recent_desc["date"] == latest_d] if latest_d is not None else pd.DataFrame()
        recent_wins = recent_desc[recent_desc["net_r"] > 0].head(5)
        recent_losses = recent_desc[recent_desc["net_r"] < 0].head(5)
        md_parts.extend(
            [
                f"\n## 5. TradingView Chart Audit Pack (`{latest_d}` + Last 5 Wins & 5 Losses)",
                f"### Latest Session Trades (`{latest_d}`)",
                *fmt_audit_rows(latest_trades),
                "\n### 5 Most Recent Winners",
                *fmt_audit_rows(recent_wins),
                "\n### 5 Most Recent Losers",
                *fmt_audit_rows(recent_losses),
            ]
        )

    report_md = "\n".join(md_parts) + "\n"
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print("\n" + report_md)

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write(report_md)

    p_row = ablation_rows[0]
    nobe_row = ablation_rows[1]
    orb_row = ablation_rows[3]
    vwap_row = ablation_rows[5]
    tg_msg = (
        f"📊 <b>Stage 1+2 ORB/VWAP 5Y Backtest Done</b>\n"
        f"Bias: {html.escape(audit_info['bias_mode'])} | 1R=₹{args.risk_inr:,.0f}\n\n"
        f"<b>Full Playbook (BE 1.25R):</b>\n"
        f"N={p_row['full_trades']} | Net PF=<b>{p_row['full_net_pf']:.2f}</b> | "
        f"Total={p_row['full_total_r']:+.1f}R | DD={p_row['full_dd_r']:.1f}R\n"
        f"OOS (25–26): N={p_row['oos_trades']} | PF=<b>{p_row['oos_net_pf']:.2f}</b> | {p_row['oos_total_r']:+.1f}R\n\n"
        f"<b>Key Ablations (Full / OOS PF):</b>\n"
        f"• No-BE Fixed TP: {nobe_row['full_net_pf']:.2f} / {nobe_row['oos_net_pf']:.2f}\n"
        f"• ORB Only (No-BE): {orb_row['full_net_pf']:.2f} / {orb_row['oos_net_pf']:.2f}\n"
        f"• VWAP Only (No-BE): {vwap_row['full_net_pf']:.2f} / {vwap_row['oos_net_pf']:.2f}\n"
        f"<i>Full tables & trade CSVs saved in GitHub Actions Summary + Artifacts.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>ORB/VWAP Portfolio Backtest Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
