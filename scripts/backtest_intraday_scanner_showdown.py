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
EXIT_HHMM = 1510
ATR_BUFFER_MULT = 0.20
MAX_ADVERSE_OPEN_GAP_PCT = 0.0015
MIN_SL_ATR_RATIO = 0.12
MAX_SL_ATR = 0.65              # Standardized stop ceiling across V1..V6 (matches V0 0.65x ADR)
IS_END_DATE = date(2024, 12, 31)
OOS_START_DATE = date(2025, 1, 1)

# Layer 0 Liquidity, Volatility & Reclaim Gates (V1..V6)
MIN_DAILY_TURNOVER_CR = 25.0
COIL_MIN_ATR_PCT = 2.0
COIL_MAX_ATR_PCT = 4.5
COIL_MAX_OPEN_GAP_ATR = 0.50   # Caps overnight gap from prev_close on coiled setups
MIN_TOD_RVOL = 1.5
TOP_WATCHLIST_LIMIT = 8
RECLAIM_SWEEP_MIN_ATR = 0.05   # Minimum genuine sweep past PDH/PDL
RECLAIM_ACCEPT_ATR = 0.25      # Clean acceptance beyond PDH/PDL invalidates trap thesis

# V0 Legacy Control Constants (Exact Parity with A7_ORB15_FULLORB_HOLD1510)
V0_MIN_ADR_PCT = 2.5
V0_MIN_RVOL_15M = 1.5
V0_MIN_TURNOVER_15M_CR = 5.0
V0_MIN_CHG_PCT = 1.0
V0_MAX_CLEAN_CHG_PCT = 4.0
V0_MAX_CLEAN_MOVE_ADR = 1.0
V0_MAX_CLEAN_ORB_ADR = 0.85
V0_VOL_SPIKE_MAX_SHARE = 0.72
V0_PDH_WALL_MIN_ROOM_PCT = 0.005
V0_TOP_CLEAN_LIMIT = 5
V0_MAX_SL_ADR_FULL_ORB = 0.65


@dataclass(frozen=True)
class ShowdownSpec:
    name: str
    mode: str                  # "V0_ORB15", "NR7", "COIL20D", "DAY2_CONT", "DAY2_RECLAIM", "SHOCK5", "SHOCK15"
    start_hhmm: int
    end_hhmm: int
    intraday_fuel_cap_atr: float
    total_fuel_cap_atr: float  # True session range from prev_close (includes overnight gap)
    max_sl_atr: float


def compute_nse_angel_charges(buy_val: float, sell_val: float) -> float:
    """2026 NSE Cash Intraday (MIS) + Angel One statutory & brokerage schedule."""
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


def daily_safe(s: pd.Series) -> pd.Series:
    return s.replace(0.0, np.nan)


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
    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    return df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)


def build_daily_features(data_dir: Path) -> tuple[pd.DataFrame, dict[date, bool], dict]:
    """Pass 1: Strictly causal EOD regular-session daily structure, NR7, 20D pivots, Day-2 metrics, and 5m/15m baselines."""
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

        # Exclude non-regular evening sessions (e.g., 1-hour Diwali Muhurat trading) so daily ATR/NR7 stay clean
        hhmm_raw = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
        df = df[(hhmm_raw >= 915) & (hhmm_raw <= 1530)].reset_index(drop=True)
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
            day_vol=("volume", "sum"),
            day_turnover=("hlc3_vol", "sum"),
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

        # Strictly prior-day OHLC (known at EOD yesterday)
        daily["prev_open"] = daily["day_open"].shift(1)
        daily["prev_close"] = daily["day_close"].shift(1)
        daily["pdh"] = daily["day_high"].shift(1)
        daily["pdl"] = daily["day_low"].shift(1)
        daily["prev_range"] = (daily["day_high"] - daily["day_low"]).shift(1)

        # True Range and strictly shifted EOD ATR(5/14/20)
        tr = np.maximum(
            daily["day_high"] - daily["day_low"],
            np.maximum(
                (daily["day_high"] - daily["prev_close"]).abs(),
                (daily["day_low"] - daily["prev_close"]).abs(),
            ),
        )
        daily["atr5_d"] = tr.shift(1).rolling(5, min_periods=5).mean()
        daily["atr14_d"] = tr.shift(1).rolling(14, min_periods=14).mean()
        daily["atr20_d"] = tr.shift(1).rolling(20, min_periods=20).mean()
        daily["atr14_pct"] = (daily["atr14_d"] / daily["prev_close"]) * 100.0

        # ADR(14) for exact V0 legacy baseline parity
        day_rng_pct = ((daily["day_high"] - daily["day_low"]) / daily["prev_close"]) * 100.0
        daily["adr_pct"] = day_rng_pct.shift(1).rolling(14, min_periods=10).mean()

        # Liquidity & Volume Baselines (strictly shifted)
        daily["med_daily_to_cr"] = (daily["day_turnover"] / 1e7).shift(1).rolling(20, min_periods=15).median()
        daily["med_v5"] = daily["v5"].shift(1).rolling(15, min_periods=10).median()
        daily["med_or_vol"] = daily["or_vol"].shift(1).rolling(15, min_periods=10).median()

        # NR7, 20-Day Pivots, and Day-2 In-Play metrics (all strictly EOD prior day)
        min_range_7 = daily["prev_range"].rolling(7, min_periods=7).min()
        daily["is_nr7"] = (daily["prev_range"] > 0) & (daily["prev_range"] <= min_range_7 + 1e-9)
        daily["high_20d"] = daily["day_high"].shift(1).rolling(20, min_periods=20).max()
        daily["low_20d"] = daily["day_low"].shift(1).rolling(20, min_periods=20).min()
        daily["prev_close_pos"] = np.where(
            daily["prev_range"] > 0,
            (daily["prev_close"] - daily["pdl"]) / daily["prev_range"],
            np.nan,
        )
        prev_vol_med20 = daily["day_vol"].shift(2).rolling(20, min_periods=15).median()
        daily["prev_daily_rvol"] = np.where(
            prev_vol_med20 > 0,
            daily["day_vol"].shift(1) / prev_vol_med20,
            np.nan,
        )

        # Corporate action & gap quarantine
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
        "bias_mode": "NIFTYBEES 09:30 VWAP" if has_niftybees else "NIFTY 200 Breadth Fallback",
        "quarantined_symbol_days": quarantined_rows_total,
        "date_min": all_daily["d"].min(),
        "date_max": all_daily["d"].max(),
        "trading_days": int(all_daily["d"].nunique()),
    }
    return all_daily, bench_bias, audit_info


def cap_by_industry(grp: pd.DataFrame, sort_col: str, ascending: bool, limit: int) -> list[dict]:
    selected: list[dict] = []
    used_ind: set[str] = set()
    rank_order = 0
    for _, row in grp.sort_values(sort_col, ascending=ascending).iterrows():
        ind = str(row["industry"])
        if ind != "Unknown" and ind in used_ind:
            continue
        rank_order += 1
        rec = row.to_dict()
        rec["rank_order"] = rank_order
        selected.append(rec)
        used_ind.add(ind)
        if len(selected) >= limit:
            break
    return selected


def build_v0_shortlist(all_daily: pd.DataFrame, bench_bias: dict[date, bool]) -> dict[date, list[dict]]:
    """V0 Legacy Control: Exact Stage 1 09:30 15m ORB CLEAN shortlist (matches A7)."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["or_bar_cnt"] == 3)
        & (all_daily["prev_close"] > 0)
        & (all_daily["pdh"] > 0)
        & (all_daily["pdl"] > 0)
        & (all_daily["adr_pct"] >= V0_MIN_ADR_PCT)
        & (all_daily["med_or_vol"] > 0)
        & (all_daily["or_vwap"] > 0)
        & (all_daily["or_vol"] > 0)
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()

    df["rvol"] = df["or_vol"] / df["med_or_vol"]
    df["turnover_cr"] = df["or_turnover"] / 1e7
    df = df[(df["rvol"] >= V0_MIN_RVOL_15M) & (df["turnover_cr"] >= V0_MIN_TURNOVER_15M_CR)].copy()

    df["chg_pct"] = (df["or_close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["adr_rs"] = df["prev_close"] * (df["adr_pct"] / 100.0)
    df["move_adr"] = (df["or_close"] - df["prev_close"]).abs() / df["adr_rs"]
    df["orb_adr"] = (df["or_high"] - df["or_low"]) / df["adr_rs"]
    df["vol_0915_share"] = df["vol_0915"] / df["or_vol"]

    is_long = (df["chg_pct"] >= V0_MIN_CHG_PCT) & (df["or_close"] >= df["or_vwap"])
    is_short = (df["chg_pct"] <= -V0_MIN_CHG_PCT) & (df["or_close"] <= df["or_vwap"])
    df = df[is_long | is_short].copy()
    df["side"] = np.where(df["chg_pct"] > 0, "LONG", "SHORT")

    long_clear = (df["or_close"] >= df["pdh"]) | (
        ((df["pdh"] - df["or_close"]) / df["or_close"]) >= V0_PDH_WALL_MIN_ROOM_PCT
    )
    short_clear = (df["or_close"] <= df["pdl"]) | (
        ((df["or_close"] - df["pdl"]) / df["or_close"]) >= V0_PDH_WALL_MIN_ROOM_PCT
    )
    df = df[np.where(df["side"] == "LONG", long_clear, short_clear)].copy()

    df = df[
        (df["chg_pct"].abs() <= V0_MAX_CLEAN_CHG_PCT)
        & (df["move_adr"] <= V0_MAX_CLEAN_MOVE_ADR)
        & (df["orb_adr"] <= V0_MAX_CLEAN_ORB_ADR)
    ].copy()

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        bench_bull = bench_bias.get(d_val, True)
        picked = cap_by_industry(grp, "rvol", ascending=False, limit=V0_TOP_CLEAN_LIMIT)
        for rec in picked:
            rec["bench_bull"] = bench_bull
            rec["vetoed_vol_spike"] = bool(
                (float(rec["vol_0915_share"]) > V0_VOL_SPIKE_MAX_SHARE)
                or (float(rec["vol_0920"]) <= 0)
                or (float(rec["vol_0925"]) <= 0)
            )
        if picked:
            shortlist[d_val] = picked
    return shortlist


def build_nr7_shortlist(all_daily: pd.DataFrame) -> dict[date, list[dict]]:
    """Bucket A1: EOD NR7 (1-Day Compression) inside 2.0%-4.5% ATR% band + Pre-Open Gap Ceiling."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["o5"].notna())
        & (all_daily["prev_close"] > 0)
        & (all_daily["day_open"] > 0)
        & (all_daily["med_daily_to_cr"] >= MIN_DAILY_TURNOVER_CR)
        & (all_daily["atr14_d"] > 0)
        & (all_daily["atr14_pct"] >= COIL_MIN_ATR_PCT)
        & (all_daily["atr14_pct"] <= COIL_MAX_ATR_PCT)
        & (all_daily["is_nr7"])
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()
    df["coil_ratio"] = df["prev_range"] / df["atr14_d"]

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        # Strictly EOD ranking BEFORE checking morning pre-open gap (no backfilling)
        eod_list = cap_by_industry(grp, "coil_ratio", ascending=True, limit=TOP_WATCHLIST_LIMIT)
        kept: list[dict] = []
        for rec in eod_list:
            bo = float(rec["o5"])
            pc = float(rec["prev_close"])
            pdh, pdl, atr = float(rec["pdh"]), float(rec["pdl"]), float(rec["atr14_d"])
            if abs(bo - pc) > COIL_MAX_OPEN_GAP_ATR * atr:
                continue
            allow_long = (pdl <= bo <= pdh + 0.50 * atr)
            allow_short = (pdl - 0.50 * atr <= bo <= pdh)
            if allow_long or allow_short:
                rec["allow_long"] = allow_long
                rec["allow_short"] = allow_short
                rec["pivot_long"] = pdh
                rec["pivot_short"] = pdl
                kept.append(rec)
        if kept:
            shortlist[d_val] = kept
    return shortlist


def build_coil20d_shortlist(all_daily: pd.DataFrame) -> dict[date, list[dict]]:
    """Bucket A2: EOD Multi-Day Volatility Coil (ATR5/ATR20 <= 0.80) pressing against 20D High/Low."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["o5"].notna())
        & (all_daily["prev_close"] > 0)
        & (all_daily["day_open"] > 0)
        & (all_daily["med_daily_to_cr"] >= MIN_DAILY_TURNOVER_CR)
        & (all_daily["atr14_d"] > 0)
        & (all_daily["atr20_d"] > 0)
        & (all_daily["atr14_pct"] >= COIL_MIN_ATR_PCT)
        & (all_daily["atr14_pct"] <= COIL_MAX_ATR_PCT)
        & ((all_daily["atr5_d"] / daily_safe(all_daily["atr20_d"])) <= 0.80)
        & (all_daily["high_20d"] > 0)
        & (all_daily["low_20d"] > 0)
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()

    df["dist_h20"] = (df["high_20d"] - df["prev_close"]) / df["atr14_d"]
    df["dist_l20"] = (df["prev_close"] - df["low_20d"]) / df["atr14_d"]
    near_h = (df["dist_h20"] >= -1e-9) & (df["dist_h20"] <= 1.0)
    near_l = (df["dist_l20"] >= -1e-9) & (df["dist_l20"] <= 1.0)
    df = df[near_h | near_l].copy()

    df["coil_side"] = np.where(
        near_h.loc[df.index] & (~near_l.loc[df.index] | (df["dist_h20"] <= df["dist_l20"])),
        "LONG",
        "SHORT",
    )
    df["coil_ratio"] = df["atr5_d"] / df["atr20_d"]

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        eod_list = cap_by_industry(grp, "coil_ratio", ascending=True, limit=TOP_WATCHLIST_LIMIT)
        kept: list[dict] = []
        for rec in eod_list:
            bo = float(rec["o5"])
            pc = float(rec["prev_close"])
            atr = float(rec["atr14_d"])
            if abs(bo - pc) > COIL_MAX_OPEN_GAP_ATR * atr:
                continue
            if rec["coil_side"] == "LONG":
                piv = float(rec["high_20d"])
                if (piv - 1.25 * atr) <= bo <= (piv + 0.50 * atr):
                    rec["allow_long"] = True
                    rec["allow_short"] = False
                    rec["pivot_long"] = piv
                    rec["pivot_short"] = np.nan
                    kept.append(rec)
            else:
                piv = float(rec["low_20d"])
                if (piv - 0.50 * atr) <= bo <= (piv + 1.25 * atr):
                    rec["allow_long"] = False
                    rec["allow_short"] = True
                    rec["pivot_long"] = np.nan
                    rec["pivot_short"] = piv
                    kept.append(rec)
        if kept:
            shortlist[d_val] = kept
    return shortlist


def build_day2_shortlist(all_daily: pd.DataFrame) -> dict[date, list[dict]]:
    """Bucket B: Day-2 In-Play Leaders (closed top/bottom 25% of range on >= 2.0x daily volume)."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["o5"].notna())
        & (all_daily["prev_close"] > 0)
        & (all_daily["prev_open"] > 0)
        & (all_daily["day_open"] > 0)
        & (all_daily["med_daily_to_cr"] >= MIN_DAILY_TURNOVER_CR)
        & (all_daily["atr14_d"] > 0)
        & (all_daily["atr14_pct"] >= COIL_MIN_ATR_PCT)
        & (all_daily["prev_daily_rvol"] >= 2.0)
        & (all_daily["overnight_gap_pct"] <= MAX_OVERNIGHT_GAP_PCT)
    ].copy()

    is_bull = (df["prev_close_pos"] >= 0.75) & (df["prev_close"] > df["prev_open"])
    is_bear = (df["prev_close_pos"] <= 0.25) & (df["prev_close"] < df["prev_open"])
    df = df[is_bull | is_bear].copy()
    df["prev_dir"] = np.where(is_bull.loc[df.index], "BULL", "BEAR")

    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        eod_list = cap_by_industry(grp, "prev_daily_rvol", ascending=False, limit=TOP_WATCHLIST_LIMIT)
        kept: list[dict] = []
        for rec in eod_list:
            bo = float(rec["o5"])
            pc = float(rec["prev_close"])
            pdh, pdl, atr = float(rec["pdh"]), float(rec["pdl"]), float(rec["atr14_d"])
            if abs(bo - pc) > 0.65 * atr:
                continue
            if rec["prev_dir"] == "BULL":
                if pdl <= bo <= pdh + 0.50 * atr:
                    rec["allow_long"] = True
                    rec["allow_short"] = False
                    rec["pivot_long"] = pdh
                    rec["pivot_short"] = pdh  # Used by B2 Bearish Sweep-Reclaim at PDH
                    kept.append(rec)
            else:
                if pdl - 0.50 * atr <= bo <= pdh:
                    rec["allow_long"] = False
                    rec["allow_short"] = True
                    rec["pivot_long"] = pdl  # Used by B2 Bullish Sweep-Reclaim at PDL
                    rec["pivot_short"] = pdl
                    kept.append(rec)
        if kept:
            shortlist[d_val] = kept
    return shortlist


def build_shock_shortlist(all_daily: pd.DataFrame, orb_mins: int) -> dict[date, list[dict]]:
    """Bucket C: Extreme Day-1 Shock Proxy (TOD-RVOL >= 4.0x at 09:20 or 09:30, Gap <= 5%)."""
    df = all_daily[
        (~all_daily["quarantined"])
        & (all_daily["prev_close"] > 0)
        & (all_daily["med_daily_to_cr"] >= MIN_DAILY_TURNOVER_CR)
        & (all_daily["atr14_d"] > 0)
        & (all_daily["atr14_pct"] >= 2.5)
        & (all_daily["overnight_gap_pct"] <= 5.0)
    ].copy()

    if orb_mins == 5:
        df = df[(df["v5"] > 0) & (df["med_v5"] > 0) & (df["h5"] > df["l5"])].copy()
        df["shock_rvol"] = df["v5"] / df["med_v5"]
        df["or_h"], df["or_l"], df["or_o"], df["or_c"] = df["h5"], df["l5"], df["o5"], df["c5"]
        df["body_ratio"] = (df["c5"] - df["o5"]).abs() / (df["h5"] - df["l5"])
        df["orb_atr"] = (df["h5"] - df["l5"]) / df["atr14_d"]
        df["chg_pct"] = (df["c5"] - df["prev_close"]) / df["prev_close"] * 100.0
        is_long = (df["c5"] > df["o5"]) & (df["chg_pct"] >= 1.0) & (df["chg_pct"] <= 4.5)
        is_short = (df["c5"] < df["o5"]) & (df["chg_pct"] <= -1.0) & (df["chg_pct"] >= -4.5)
        df = df[
            (df["shock_rvol"] >= 4.0)
            & (df["body_ratio"] >= 0.20)
            & (df["orb_atr"] >= MIN_SL_ATR_RATIO)
            & (df["orb_atr"] <= MAX_SL_ATR)
            & (is_long | is_short)
        ].copy()
    else:
        df = df[
            (df["or_bar_cnt"] == 3)
            & (df["or_vol"] > 0)
            & (df["med_or_vol"] > 0)
            & (df["or_vwap"] > 0)
            & (df["or_high"] > df["or_low"])
        ].copy()
        df["shock_rvol"] = df["or_vol"] / df["med_or_vol"]
        df["or_h"], df["or_l"], df["or_o"], df["or_c"] = (
            df["or_high"], df["or_low"], df["or_open"], df["or_close"]
        )
        df["orb_atr"] = (df["or_high"] - df["or_low"]) / df["atr14_d"]
        df["chg_pct"] = (df["or_close"] - df["prev_close"]) / df["prev_close"] * 100.0
        is_long = (
            (df["or_close"] > df["or_open"])
            & (df["or_close"] >= df["or_vwap"])
            & (df["chg_pct"] >= 1.0)
            & (df["chg_pct"] <= 4.5)
        )
        is_short = (
            (df["or_close"] < df["or_open"])
            & (df["or_close"] <= df["or_vwap"])
            & (df["chg_pct"] <= -1.0)
            & (df["chg_pct"] >= -4.5)
        )
        df = df[
            (df["shock_rvol"] >= 4.0)
            & (df["orb_atr"] >= MIN_SL_ATR_RATIO)
            & (df["orb_atr"] <= MAX_SL_ATR)
            & (is_long | is_short)
        ].copy()

    df["side"] = np.where(df["or_c"] > df["or_o"], "LONG", "SHORT")
    shortlist: dict[date, list[dict]] = {}
    for d_val, grp in df.groupby("d", sort=True):
        picked = cap_by_industry(grp, "shock_rvol", ascending=False, limit=5)
        if picked:
            shortlist[d_val] = picked
    return shortlist


def preload_slices(
    data_dir: Path,
    needed_pairs: set[tuple[date, str]],
) -> dict[tuple[date, str], dict]:
    """Pass 2: Load 09:15..15:15 slices with continuous 5m ATR(14), VWAP, and exact causal TOD-RVOL."""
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

        hhmm_raw = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
        df = df[(hhmm_raw >= 915) & (hhmm_raw <= 1530)].reset_index(drop=True)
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

        # Strictly causal Time-of-Day RVOL (cumulative vol up to timestamp t / 15-day prior median at t)
        df_sess = df[(df["hhmm"] >= 915) & (df["hhmm"] <= 1515)].copy()
        df_sess["cum_vol"] = df_sess.groupby("d", sort=False)["volume"].cumsum()
        piv = df_sess.pivot_table(index="d", columns="hhmm", values="cum_vol", aggfunc="last").sort_index()
        piv = piv.ffill(axis=1)
        med_piv = piv.shift(1).rolling(15, min_periods=10).median().replace(0.0, np.nan)
        tod_rvol_piv = piv / med_piv

        sub = df_sess[df_sess["d"].isin(dates)]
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

            tod_rvol = tod_rvol_piv.loc[d_val].reindex(hhmm).to_numpy(dtype="float64")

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
                "tod_rvol": tod_rvol,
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
    fill_exit = raw_exit * (1.0 - slip_frac) if side == "LONG" else raw_exit * (1.0 + slip_frac)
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
        "side": side,
        "exit_reason": exit_reason,
        "raw_r": raw_pnl / risk_inr,
        "net_r": net_pnl / risk_inr,
        "fric_r": (raw_pnl - net_pnl) / risk_inr,
    }


def run_v0_baseline(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    risk_inr: float,
    capital_inr: float,
    slippage_bps: float,
) -> pd.DataFrame:
    """V0 Legacy Control: Exact A7_ORB15_FULLORB_HOLD1510 parity."""
    slip = slippage_bps / 10000.0
    trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = [c for c in shortlist_by_date[d_val] if not c["vetoed_vol_spike"]]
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
            if t > EXIT_HHMM and not open_pos:
                break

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
                open_pos[sym] = {
                    "side": order["side"],
                    "is_counter": order["is_counter"],
                    "entry_t": t,
                    "raw_entry": bo,
                    "fill_entry": fill_e,
                    "sl": order["sl"],
                    "qty": qty,
                }
                n_today += 1
                traded.add(sym)

            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                is_e = t == pos["entry_t"]
                raw_exit, reason = None, None
                if t >= EXIT_HHMM:
                    raw_exit, reason = bo, "TIME_1510"
                elif pos["side"] == "LONG" and bl <= pos["sl"]:
                    raw_exit, reason = (pos["sl"] if is_e else min(bo, pos["sl"])), "SL"
                elif pos["side"] == "SHORT" and bh >= pos["sl"]:
                    raw_exit, reason = (pos["sl"] if is_e else max(bo, pos["sl"])), "SL"
                if raw_exit is not None:
                    rec = make_trade_record(
                        d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                        raw_exit, reason, pos["qty"], slip, risk_inr,
                    )
                    trades.append(rec)
                    r_today += rec["net_r"]
                    del open_pos[sym]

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
                    bo, bh, bl, bc = (
                        float(slc["open"][i]), float(slc["high"][i]),
                        float(slc["low"][i]), float(slc["close"][i]),
                    )
                    bv, bvwap, atr5 = float(slc["volume"][i]), float(slc["vwap"][i]), float(slc["atr5"][i])
                    svmean = float(slc["sess_vol_mean_prev"][i])
                    pc, pv = float(slc["close"][i - 1]), float(slc["volume"][i - 1])
                    or_high, or_low = float(cand["or_high"]), float(cand["or_low"])
                    or_mid = 0.5 * (or_high + or_low)
                    side = cand["side"]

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
                    if hhmm_to_mins(nxt_t) - hhmm_to_mins(t) > 10 or nxt_t >= EXIT_HHMM:
                        continue
                    if not (math.isfinite(atr5) and atr5 > 0 and math.isfinite(svmean) and svmean > 0 and bh > bl):
                        continue
                    or_bar_avg_v = float(cand["or_vol"]) / 3.0
                    if not ((bv >= 0.70 * or_bar_avg_v) or (bv >= 1.10 * pv and bv >= 0.50 * svmean)):
                        continue

                    adr_rs = float(cand["adr_rs"])
                    min_sl_rs = MIN_SL_ATR_RATIO * adr_rs
                    max_sl_rs = V0_MAX_SL_ADR_FULL_ORB * adr_rs
                    sl_price = None
                    if side == "LONG" and pc <= or_high and bc > or_high and bc > bvwap and bc > bo:
                        sl_price = or_low - ATR_BUFFER_MULT * atr5
                    elif side == "SHORT" and pc >= or_low and bc < or_low and bc < bvwap and bc < bo:
                        sl_price = or_high + ATR_BUFFER_MULT * atr5
                    if sl_price is None:
                        continue
                    sl_dist = (bc - sl_price) if side == "LONG" else (sl_price - bc)
                    if sl_dist < min_sl_rs or sl_dist > max_sl_rs:
                        continue
                    planned_qty = int(risk_inr // sl_dist)
                    if min(planned_qty, int((capital_inr * 2.5) // bc)) < 1:
                        continue
                    bench_side = "LONG" if cand["bench_bull"] else "SHORT"
                    pending.append(
                        {
                            "symbol": sym,
                            "rank_order": int(cand["rank_order"]),
                            "side": side,
                            "is_counter": side != bench_side,
                            "target_t": nxt_t,
                            "sig_c": bc,
                            "sl": sl_price,
                            "max_sl_rs": max_sl_rs,
                            "planned_qty": planned_qty,
                        }
                    )

        for sym, pos in list(open_pos.items()):
            slc = day_slc[sym]
            valid_idx = np.where(slc["hhmm"] <= EXIT_HHMM)[0]
            li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(slc["hhmm"]) - 1
            trades.append(
                make_trade_record(
                    d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                    float(slc["close"][li]), "TIME_1510", pos["qty"], slip, risk_inr,
                )
            )
    return pd.DataFrame(trades)


def run_v5_shock_stop_order(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    spec: ShowdownSpec,
    risk_inr: float,
    capital_inr: float,
    slippage_bps: float,
) -> pd.DataFrame:
    """V5 (5m Shock ORB): Conservative stop-order entry (open-invalidation + worst-case same-bar SL priority)."""
    slip = slippage_bps / 10000.0
    trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = shortlist_by_date[d_val]
        day_slc = {c["symbol"]: slices[(d_val, c["symbol"])] for c in cands if (d_val, c["symbol"]) in slices}
        if not day_slc:
            continue

        ts_all = sorted({int(t) for s in day_slc.values() for t in s["hhmm"] if int(t) >= spec.start_hhmm})
        open_pos: dict[str, dict] = {}
        traded: set[str] = set()
        invalidated: set[str] = set()
        n_today = 0
        r_today = 0.0

        for t in ts_all:
            if t > EXIT_HHMM and not open_pos:
                break

            # Step A: Manage already-open positions on bar t
            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                raw_exit, reason = None, None
                if t >= EXIT_HHMM:
                    raw_exit, reason = bo, "TIME_1510"
                elif pos["side"] == "LONG" and bl <= pos["sl"]:
                    raw_exit, reason = min(bo, pos["sl"]), "SL"
                elif pos["side"] == "SHORT" and bh >= pos["sl"]:
                    raw_exit, reason = max(bo, pos["sl"]), "SL"
                if raw_exit is not None:
                    rec = make_trade_record(
                        d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                        raw_exit, reason, pos["qty"], slip, risk_inr,
                    )
                    trades.append(rec)
                    r_today += rec["net_r"]
                    del open_pos[sym]

            # Step B: Check stop-order triggers during 09:20..10:15
            if spec.start_hhmm <= t <= spec.end_hhmm and n_today < MAX_TRADES_PER_DAY and r_today > DAILY_LOSS_STOP_R:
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
                    atr_d = float(cand["atr14_d"])
                    trig = float(cand["or_h"]) if side == "LONG" else float(cand["or_l"])
                    sl = float(cand["or_l"]) if side == "LONG" else float(cand["or_h"])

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
                    if open_sl < MIN_SL_ATR_RATIO * atr_d or open_sl > spec.max_sl_atr * atr_d:
                        invalidated.add(sym)
                        continue

                    qty = min(int(risk_inr // open_sl), int((capital_inr * 2.5) // raw_entry))
                    if qty < 1:
                        continue

                    fill_e = raw_entry * (1.0 + slip) if side == "LONG" else raw_entry * (1.0 - slip)
                    n_today += 1
                    traded.add(sym)

                    same_bar_sl = (bl <= sl) if side == "LONG" else (bh >= sl)
                    if same_bar_sl:
                        rec = make_trade_record(d_val, side, raw_entry, fill_e, sl, "SL", qty, slip, risk_inr)
                        trades.append(rec)
                        r_today += rec["net_r"]
                    else:
                        open_pos[sym] = {
                            "side": side,
                            "raw_entry": raw_entry,
                            "fill_entry": fill_e,
                            "sl": sl,
                            "qty": qty,
                        }

        for sym, pos in list(open_pos.items()):
            slc = day_slc[sym]
            valid_idx = np.where(slc["hhmm"] <= EXIT_HHMM)[0]
            li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(slc["hhmm"]) - 1
            trades.append(
                make_trade_record(
                    d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                    float(slc["close"][li]), "TIME_1510", pos["qty"], slip, risk_inr,
                )
            )
    return pd.DataFrame(trades)


def run_scanner_variant(
    shortlist_by_date: dict[date, list[dict]],
    slices: dict[tuple[date, str], dict],
    spec: ShowdownSpec,
    risk_inr: float,
    capital_inr: float,
    slippage_bps: float,
) -> pd.DataFrame:
    """Shared causal 5m-close engine (fills next-bar open >= 09:20) for V1..V4 and V6."""
    slip = slippage_bps / 10000.0
    trades: list[dict] = []

    for d_val in sorted(shortlist_by_date.keys()):
        cands = shortlist_by_date[d_val]
        day_slc = {c["symbol"]: slices[(d_val, c["symbol"])] for c in cands if (d_val, c["symbol"]) in slices}
        if not day_slc:
            continue

        ts_all = sorted({int(t) for s in day_slc.values() for t in s["hhmm"] if int(t) >= spec.start_hhmm})
        open_pos: dict[str, dict] = {}
        pending: list[dict] = []
        traded: set[str] = set()
        reclaim_locked: set[str] = set()
        n_today = 0
        r_today = 0.0

        for t in ts_all:
            if t > EXIT_HHMM and not open_pos:
                break

            # Step A: Fill pending entries at bar t open (earliest possible fill is 09:20 open)
            ready = sorted([p for p in pending if p["target_t"] == t], key=lambda x: x["rank_order"])
            pending = [p for p in pending if p["target_t"] > t]
            for order in ready:
                sym = order["symbol"]
                if n_today >= MAX_TRADES_PER_DAY or r_today <= DAILY_LOSS_STOP_R or sym in traded or sym in open_pos:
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
                open_pos[sym] = {
                    "side": order["side"],
                    "entry_t": t,
                    "raw_entry": bo,
                    "fill_entry": fill_e,
                    "sl": order["sl"],
                    "qty": qty,
                }
                n_today += 1
                traded.add(sym)

            # Step B: Manage open positions (SL or 15:10 IST)
            for sym in list(open_pos.keys()):
                pos = open_pos[sym]
                slc = day_slc[sym]
                if t not in slc["idx"]:
                    continue
                i = slc["idx"][t]
                bo, bh, bl = float(slc["open"][i]), float(slc["high"][i]), float(slc["low"][i])
                is_e = t == pos["entry_t"]
                raw_exit, reason = None, None
                if t >= EXIT_HHMM:
                    raw_exit, reason = bo, "TIME_1510"
                elif pos["side"] == "LONG" and bl <= pos["sl"]:
                    raw_exit, reason = (pos["sl"] if is_e else min(bo, pos["sl"])), "SL"
                elif pos["side"] == "SHORT" and bh >= pos["sl"]:
                    raw_exit, reason = (pos["sl"] if is_e else max(bo, pos["sl"])), "SL"
                if raw_exit is not None:
                    rec = make_trade_record(
                        d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                        raw_exit, reason, pos["qty"], slip, risk_inr,
                    )
                    trades.append(rec)
                    r_today += rec["net_r"]
                    del open_pos[sym]

            # Step C: Causal signal checks
            if spec.start_hhmm <= t <= spec.end_hhmm and n_today < MAX_TRADES_PER_DAY and r_today > DAILY_LOSS_STOP_R:
                pend_syms = {p["symbol"] for p in pending}
                for cand in cands:
                    sym = cand["symbol"]
                    if sym in traded or sym in open_pos or sym in pend_syms or sym not in day_slc:
                        continue
                    slc = day_slc[sym]
                    if t not in slc["idx"]:
                        continue
                    i = slc["idx"][t]
                    if i + 1 >= len(slc["hhmm"]):
                        continue
                    nxt_t = int(slc["hhmm"][i + 1])
                    if (hhmm_to_mins(nxt_t) - hhmm_to_mins(t)) > 10 or nxt_t >= EXIT_HHMM:
                        continue
                    if i > 0:
                        prev_t = int(slc["hhmm"][i - 1])
                        if (hhmm_to_mins(t) - hhmm_to_mins(prev_t)) > 10:
                            continue

                    bo, bh, bl, bc = (
                        float(slc["open"][i]), float(slc["high"][i]),
                        float(slc["low"][i]), float(slc["close"][i]),
                    )
                    pc = float(slc["close"][i - 1]) if i > 0 else bo
                    atr5 = float(slc["atr5"][i])
                    tod_rvol = float(slc["tod_rvol"][i])
                    sess_h = float(slc["sess_high"][i])
                    sess_l = float(slc["sess_low"][i])
                    atr_d = float(cand["atr14_d"])
                    prev_day_c = float(cand["prev_close"])
                    if not (math.isfinite(atr5) and atr5 > 0 and bh > bl and atr_d > 0):
                        continue

                    intraday_rng = sess_h - sess_l
                    true_sess_rng = max(sess_h, prev_day_c) - min(sess_l, prev_day_c)
                    side = None
                    sl_price = None

                    if spec.mode in ("NR7", "COIL20D", "DAY2_CONT"):
                        if not (math.isfinite(tod_rvol) and tod_rvol >= MIN_TOD_RVOL):
                            continue
                        if (
                            intraday_rng > spec.intraday_fuel_cap_atr * atr_d
                            or true_sess_rng > spec.total_fuel_cap_atr * atr_d
                        ):
                            continue

                        if cand.get("allow_long", False):
                            piv = float(cand["pivot_long"])
                            if bc > piv and bc > bo and (i == 0 or pc <= piv):
                                side = "LONG"
                                sl_price = sess_l - ATR_BUFFER_MULT * atr5

                        if side is None and cand.get("allow_short", False):
                            piv = float(cand["pivot_short"])
                            if bc < piv and bc < bo and (i == 0 or pc >= piv):
                                side = "SHORT"
                                sl_price = sess_h + ATR_BUFFER_MULT * atr5

                    elif spec.mode == "DAY2_RECLAIM":
                        if i < 1 or sym in reclaim_locked:
                            continue
                        sweep_buf = RECLAIM_SWEEP_MIN_ATR * atr_d
                        accept_buf = RECLAIM_ACCEPT_ATR * atr_d

                        if cand["prev_dir"] == "BULL":
                            piv = float(cand["pivot_short"])
                            if bc >= piv + accept_buf:
                                reclaim_locked.add(sym)
                                continue
                            if sess_h >= piv + sweep_buf and bc < piv and bc < bo and (pc >= piv or bh >= piv):
                                if (
                                    math.isfinite(tod_rvol)
                                    and tod_rvol >= MIN_TOD_RVOL
                                    and intraday_rng <= spec.intraday_fuel_cap_atr * atr_d
                                    and true_sess_rng <= spec.total_fuel_cap_atr * atr_d
                                ):
                                    side = "SHORT"
                                    sl_price = sess_h + ATR_BUFFER_MULT * atr5
                        else:
                            piv = float(cand["pivot_long"])
                            if bc <= piv - accept_buf:
                                reclaim_locked.add(sym)
                                continue
                            if sess_l <= piv - sweep_buf and bc > piv and bc > bo and (pc <= piv or bl <= piv):
                                if (
                                    math.isfinite(tod_rvol)
                                    and tod_rvol >= MIN_TOD_RVOL
                                    and intraday_rng <= spec.intraday_fuel_cap_atr * atr_d
                                    and true_sess_rng <= spec.total_fuel_cap_atr * atr_d
                                ):
                                    side = "LONG"
                                    sl_price = sess_l - ATR_BUFFER_MULT * atr5

                    elif spec.mode == "SHOCK15":
                        if i < 1:
                            continue
                        c_side = cand["side"]
                        or_h, or_l = float(cand["or_h"]), float(cand["or_l"])
                        if c_side == "LONG" and pc <= or_h and bc > or_h and bc > bo:
                            side = "LONG"
                            sl_price = or_l - ATR_BUFFER_MULT * atr5
                        elif c_side == "SHORT" and pc >= or_l and bc < or_l and bc < bo:
                            side = "SHORT"
                            sl_price = or_h + ATR_BUFFER_MULT * atr5

                    if side is None or sl_price is None:
                        continue

                    min_sl_rs = MIN_SL_ATR_RATIO * atr_d
                    max_sl_rs = spec.max_sl_atr * atr_d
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
                            "target_t": nxt_t,
                            "sig_c": bc,
                            "sl": sl_price,
                            "max_sl_rs": max_sl_rs,
                            "planned_qty": planned_qty,
                        }
                    )

        for sym, pos in list(open_pos.items()):
            slc = day_slc[sym]
            valid_idx = np.where(slc["hhmm"] <= EXIT_HHMM)[0]
            li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(slc["hhmm"]) - 1
            trades.append(
                make_trade_record(
                    d_val, pos["side"], pos["raw_entry"], pos["fill_entry"],
                    float(slc["close"][li]), "TIME_1510", pos["qty"], slip, risk_inr,
                )
            )
    return pd.DataFrame(trades)


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "n": 0, "days": 0, "win": 0.0, "sl_pct": 0.0, "raw_pf": 0.0,
            "net_pf": 0.0, "exp_r": 0.0, "tot_r": 0.0, "dd_r": 0.0, "fric_r": 0.0,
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
        "days": int(df["date"].nunique()),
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
    parser = argparse.ArgumentParser(description="5-Way Intraday Scanner Showdown (5Y NIFTY 200)")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results/intraday_scanner_showdown")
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

    shortlists = {
        "V0_ORB15": build_v0_shortlist(all_daily, bench_bias),
        "NR7": build_nr7_shortlist(all_daily),
        "COIL20D": build_coil20d_shortlist(all_daily),
        "DAY2": build_day2_shortlist(all_daily),
        "SHOCK5": build_shock_shortlist(all_daily, orb_mins=5),
        "SHOCK15": build_shock_shortlist(all_daily, orb_mins=15),
    }

    needed: set[tuple[date, str]] = set()
    for key, sl_map in shortlists.items():
        for d_val, cands in sl_map.items():
            for c in cands:
                if key == "V0_ORB15" and c.get("vetoed_vol_spike", False):
                    continue
                needed.add((d_val, c["symbol"]))

    print(f"Pass 2: Preloading {len(needed):,} intraday slices with causal TOD-RVOL...")
    slices = preload_slices(data_dir, needed)

    specs = [
        ShowdownSpec("V0_LEGACY_ORB15_CTRL", "V0_ORB15", 930, 1010, 1.00, 1.00, V0_MAX_SL_ADR_FULL_ORB),
        ShowdownSpec("V1_A1_NR7_BREAKOUT", "NR7", 915, 1130, 0.50, 0.75, MAX_SL_ATR),
        ShowdownSpec("V2_A2_COIL20D_BREAKOUT", "COIL20D", 915, 1130, 0.50, 0.75, MAX_SL_ATR),
        ShowdownSpec("V3_B1_DAY2_CONTINUATION", "DAY2_CONT", 915, 1130, 0.50, 0.75, MAX_SL_ATR),
        ShowdownSpec("V4_B2_DAY2_SWEEP_RECLAIM", "DAY2_RECLAIM", 920, 1130, 0.65, 0.85, MAX_SL_ATR),
        ShowdownSpec("V5_C1_SHOCK_RVOL4X_5M", "SHOCK5", 920, 1015, 1.00, 1.00, MAX_SL_ATR),
        ShowdownSpec("V6_C2_SHOCK_RVOL4X_15M", "SHOCK15", 930, 1030, 1.00, 1.00, MAX_SL_ATR),
    ]

    rows: list[dict] = []
    side_rows: list[dict] = []

    for sp in specs:
        if sp.mode == "V0_ORB15":
            sl_map = shortlists["V0_ORB15"]
            tdf = run_v0_baseline(sl_map, slices, args.risk_inr, args.capital_inr, args.slippage_bps)
        elif sp.mode == "SHOCK5":
            sl_map = shortlists["SHOCK5"]
            tdf = run_v5_shock_stop_order(sl_map, slices, sp, args.risk_inr, args.capital_inr, args.slippage_bps)
        else:
            sl_key = "DAY2" if sp.mode in ("DAY2_CONT", "DAY2_RECLAIM") else sp.mode
            sl_map = shortlists[sl_key]
            tdf = run_scanner_variant(sl_map, slices, sp, args.risk_inr, args.capital_inr, args.slippage_bps)

        full_s = summarize(tdf)
        is_s = summarize(tdf[tdf["date"] <= IS_END_DATE]) if not tdf.empty else summarize(tdf)
        oos_s = summarize(tdf[tdf["date"] >= OOS_START_DATE]) if not tdf.empty else summarize(tdf)
        long_s = summarize(tdf[tdf["side"] == "LONG"]) if not tdf.empty else summarize(tdf)
        short_s = summarize(tdf[tdf["side"] == "SHORT"]) if not tdf.empty else summarize(tdf)

        rows.append(
            {
                "variant": sp.name,
                "scan_days": len(sl_map),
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
                "oos_net_pf": 999.0 if math.isinf(oos_s["net_pf"]) else round(oos_s["net_pf"], 3),
                "oos_tot_r": round(oos_s["tot_r"], 2),
                "_raw_pf_fmt": fmt_pf(full_s["raw_pf"]),
                "_net_pf_fmt": fmt_pf(full_s["net_pf"]),
                "_is_pf_fmt": fmt_pf(is_s["net_pf"]),
                "_oos_pf_fmt": fmt_pf(oos_s["net_pf"]),
            }
        )
        side_rows.append(
            {
                "variant": sp.name,
                "l_n": long_s["n"],
                "l_raw_pf": fmt_pf(long_s["raw_pf"]),
                "l_net_pf": fmt_pf(long_s["net_pf"]),
                "l_tot_r": long_s["tot_r"],
                "s_n": short_s["n"],
                "s_raw_pf": fmt_pf(short_s["raw_pf"]),
                "s_net_pf": fmt_pf(short_s["net_pf"]),
                "s_tot_r": short_s["tot_r"],
            }
        )

    csv_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    csv_df.to_csv(out_dir / "showdown_summary.csv", index=False)

    elapsed = time.monotonic() - t0
    md = [
        f"# 5-Way Intraday Scanner Showdown ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        f"- **Data:** `{audit_info['date_min']}` → `{audit_info['date_max']}` ({audit_info['trading_days']:,} regular sessions, {audit_info['equity_count']} equities) | Quarantined symbol-days: `{audit_info['quarantined_symbol_days']:,}`",
        f"- **Control (`V0`):** Exact legacy `A7_ORB15_FULLORB_HOLD1510` parity (`09:30` scan, `SL <= 0.65x ADR`, VWAP & Checklist #8 rules).",
        f"- **New Scanners (`V1–V6`):** Uniform `>=₹25Cr` daily turnover, `SL <= 0.65x ATR`, uncapped hold to `15:10 IST`, max 2 trades/day, 1-per-industry cap | `V1–V3`: `09:15+` 5m-close (fills `09:20+` open); `V4`: `09:20+` 5m-close; `V6`: `09:30+` 5m-close (`<=0.15%` adverse gap); `V5`: conservative stop-order entry (`09:20+`, open-invalidation + worst-case same-bar SL).",
        f"- **Costs:** `1R = ₹{args.risk_inr:,.0f}` | 2026 Angel One/NSE MIS + `{args.slippage_bps:.1f} bps/side` slippage | Runtime: `{elapsed:.1f}s`\n",
        "## 1. Head-to-Head Scanner Performance (All Trades)",
        "| Scanner Variant | Scan Days | N | Win% | SL% | **Raw PF (0-Cost)** | **Net PF** | Exp (R) | Total R | Max DD | Fric/Tr | IS PF (<=24) | **OOS PF (25–26)** | OOS R |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['variant']}` | {r['scan_days']} | {r['n']} | {r['win_pct']:.1f}% | {r['sl_pct']:.1f}% | "
            f"**{r['_raw_pf_fmt']}** | **{r['_net_pf_fmt']}** | {r['exp_r']:+.3f}R | {r['tot_r']:+.1f}R | "
            f"{r['dd_r']:.1f}R | {r['fric_r']:.3f}R | {r['_is_pf_fmt']} | **{r['_oos_pf_fmt']}** | {r['oos_tot_r']:+.1f}R |"
        )

    md.extend(
        [
            "\n## 2. Long vs. Short Symmetry Check (Survivorship Bias Audit)",
            "| Scanner Variant | Long N | Long Raw PF | Long Net PF | Long R | Short N | Short Raw PF | Short Net PF | Short R |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sr in side_rows:
        md.append(
            f"| `{sr['variant']}` | {sr['l_n']} | {sr['l_raw_pf']} | {sr['l_net_pf']} | {sr['l_tot_r']:+.1f}R | "
            f"{sr['s_n']} | {sr['s_raw_pf']} | {sr['s_net_pf']} | {sr['s_tot_r']:+.1f}R |"
        )

    report = "\n".join(md) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(report)

    elig = [r for r in rows if r["n"] >= 30]
    best_net = max(elig, key=lambda x: (x["net_pf"], x["tot_r"])) if elig else rows[0]
    best_raw = max(elig, key=lambda x: (x["raw_pf"], x["tot_r"])) if elig else rows[0]
    tg_msg = (
        f"⚔️ <b>5-Way Intraday Scanner Showdown Done (5Y)</b>\n"
        f"Best Raw (0-Cost): <code>{html.escape(best_raw['variant'])}</code> PF=<b>{best_raw['_raw_pf_fmt']}</b> (N={best_raw['n']})\n"
        f"Best Net: <code>{html.escape(best_net['variant'])}</code> PF=<b>{best_net['_net_pf_fmt']}</b> "
        f"(OOS PF={best_net['_oos_pf_fmt']}, {best_net['tot_r']:+.1f}R)\n"
        f"<i>Full tables + Long/Short audit in GitHub Actions Summary.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>Intraday Scanner Showdown Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
