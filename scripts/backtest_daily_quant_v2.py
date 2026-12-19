import argparse
import html
import math
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
BENCHMARK_SYMBOL = "NIFTYBEES"

# Core Portfolio & Hygiene Settings
MIN_DAILY_TURNOVER_CR = 25.0
WARMUP_DAYS = 252
IS_END_DATE = date(2024, 12, 31)
OOS_START_DATE = date(2025, 1, 1)
INTERIOR_GAP_DAYS = 15
BREADTH_THRESHOLD = 0.45
STD_SPLIT_FACTORS = (0.10, 0.20, 0.25, 1.0 / 3.0, 0.50)


def compute_cnc_buy_charges(buy_val: float) -> float:
    """2026 Angel One + NSE Cash Equity Delivery (CNC) Buy-Side Charges."""
    if buy_val <= 0:
        return 0.0
    brok = min(20.0, max(5.0, 0.001 * buy_val))
    stt = 0.001 * buy_val
    nse_txn = 0.0000307 * buy_val
    sebi = 0.000001 * buy_val
    stamp = 0.00015 * buy_val
    gst = 0.18 * (brok + nse_txn + sebi)
    return brok + stt + nse_txn + sebi + stamp + gst


def compute_cnc_sell_charges(sell_val: float) -> float:
    """2026 Angel One + NSE Cash Equity Delivery (CNC) Sell-Side Charges (incl. ₹20 + GST DP)."""
    if sell_val <= 0:
        return 0.0
    brok = min(20.0, max(5.0, 0.001 * sell_val))
    stt = 0.001 * sell_val
    nse_txn = 0.0000307 * sell_val
    sebi = 0.000001 * sell_val
    dp = 20.0
    gst = 0.18 * (brok + nse_txn + sebi + dp)
    return brok + stt + nse_txn + sebi + dp + gst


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


def read_daily_from_5m_parquet(pq_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(pq_path, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return pd.DataFrame()
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    dt = dt.dt.tz_localize(IST) if dt.dt.tz is None else dt.dt.tz_convert(IST)
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"]).sort_values("datetime").drop_duplicates("datetime", keep="last")

    # Regular NSE session hours only (drops 1-hour Muhurat evening sessions)
    hhmm = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
    df = df[(hhmm >= 915) & (hhmm <= 1530)]
    if df.empty:
        return pd.DataFrame()

    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    work = pd.DataFrame(
        {
            "d": df["datetime"].dt.date,
            "open": df["open"].to_numpy(dtype="float64"),
            "high": df["high"].to_numpy(dtype="float64"),
            "low": df["low"].to_numpy(dtype="float64"),
            "close": df["close"].to_numpy(dtype="float64"),
            "volume": df["volume"].to_numpy(dtype="float64"),
            "to_cr": (hlc3 * df["volume"]).to_numpy(dtype="float64") / 1e7,
        }
    )
    daily = work.groupby("d", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        to_cr=("to_cr", "sum"),
    )
    return daily[(daily["open"] > 0) & (daily["close"] > 0) & (daily["high"] >= daily["low"])].copy()


def clean_unadjusted_splits_and_glitches(
    sym: str,
    daily: pd.DataFrame,
    ca_dates: set[date],
) -> tuple[pd.DataFrame, list[dict], list[dict], list[dict]]:
    """
    Two-pass corporate-action & vendor-glitch cleaner:
      Pass 1: Repairs isolated 1-6 day pre-split unadjusted quote spikes (jump by ~1/f followed by ~f drop).
      Pass 2: Backward-adjusts genuine one-way >=45% splits/bonuses (1:10, 1:5, 1:4, 1:3, 1:2).
    Never erases real earnings/regulatory gaps like PAYTM -20%.
    """
    df = daily.copy()
    o = df["open"].to_numpy(dtype="float64").copy()
    h = df["high"].to_numpy(dtype="float64").copy()
    l = df["low"].to_numpy(dtype="float64").copy()
    c = df["close"].to_numpy(dtype="float64").copy()
    v = df["volume"].to_numpy(dtype="float64").copy()
    dates = df.index.tolist()
    n = len(dates)

    glitches_repaired: list[dict] = []
    splits_applied: list[dict] = []
    large_gaps_kept: list[dict] = []

    # Pass 1: Detect isolated spike-and-revert unadjusted windows (e.g., TATASTEEL 2022-07-26..27)
    k = 1
    while k < n - 1:
        if c[k - 1] > 0 and o[k] > 0:
            up_ratio = o[k] / c[k - 1]
            if up_ratio >= 1.85:
                nearest_f = min(STD_SPLIT_FACTORS, key=lambda f: abs(up_ratio - (1.0 / f)) / (1.0 / f))
                up_err = abs(up_ratio - (1.0 / nearest_f)) / (1.0 / nearest_f)
                if up_err <= 0.08:
                    repaired = False
                    for m in range(k + 1, min(n, k + 7)):
                        if c[m - 1] > 0 and o[m] > 0:
                            dn_ratio = o[m] / c[m - 1]
                            dn_err = abs(dn_ratio - nearest_f) / nearest_f
                            if dn_err <= 0.08:
                                o[k:m] *= nearest_f
                                h[k:m] *= nearest_f
                                l[k:m] *= nearest_f
                                c[k:m] *= nearest_f
                                v[k:m] /= nearest_f
                                glitches_repaired.append(
                                    {
                                        "symbol": sym,
                                        "start_date": dates[k],
                                        "end_date": dates[m - 1],
                                        "up_ratio": round(up_ratio, 3),
                                        "dn_ratio": round(dn_ratio, 4),
                                        "factor": round(nearest_f, 4),
                                    }
                                )
                                k = m
                                repaired = True
                                break
                    if repaired:
                        continue
        k += 1

    # Pass 2: Standard one-way >=45% split/bonus backward adjustment
    for k in range(1, n):
        if c[k - 1] <= 0 or o[k] <= 0:
            continue
        ratio = o[k] / c[k - 1]
        if abs(ratio - 1.0) < 0.20:
            continue

        nearest = min(STD_SPLIT_FACTORS, key=lambda f: abs(ratio - f) / f)
        rel_err = abs(ratio - nearest) / nearest
        if (ratio <= 0.55) and (rel_err <= 0.06):
            o[:k] *= nearest
            h[:k] *= nearest
            l[:k] *= nearest
            c[:k] *= nearest
            v[:k] /= nearest
            splits_applied.append(
                {
                    "symbol": sym,
                    "date": dates[k],
                    "raw_ratio": round(ratio, 4),
                    "factor": round(nearest, 4),
                    "in_manifest": dates[k] in ca_dates,
                }
            )
        else:
            large_gaps_kept.append(
                {
                    "symbol": sym,
                    "date": dates[k],
                    "gap_pct": round((ratio - 1.0) * 100.0, 1),
                    "in_manifest": dates[k] in ca_dates,
                }
            )

    df["open"], df["high"], df["low"], df["close"], df["volume"] = o, h, l, c, v
    return df, glitches_repaired, splits_applied, large_gaps_kept


def build_daily_panel(data_dir: Path) -> dict:
    """Resamples 5m Parquets to regular-session Daily OHLCV and builds causal factor matrices."""
    meta_map, parquets = load_manifest_metadata(data_dir)
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    eq_raw: dict[str, pd.DataFrame] = {}
    eq_ind: dict[str, str] = {}
    bench_df: pd.DataFrame | None = None
    all_glitches: list[dict] = []
    all_splits: list[dict] = []
    all_large_gaps: list[dict] = []

    for pq_path in parquets:
        sym = pq_path.stem.upper()
        meta = meta_map[sym]
        daily = read_daily_from_5m_parquet(pq_path)
        if daily.empty or len(daily) < 30:
            continue

        if meta["is_benchmark"]:
            bench_df, gl_b, sp_b, _ = clean_unadjusted_splits_and_glitches(sym, daily, meta["ca_dates"])
            all_glitches.extend(gl_b)
            all_splits.extend(sp_b)
            continue

        daily_clean, gl_log, sp_log, gap_log = clean_unadjusted_splits_and_glitches(sym, daily, meta["ca_dates"])
        all_glitches.extend(gl_log)
        all_splits.extend(sp_log)
        all_large_gaps.extend(gap_log)

        c = daily_clean["close"]
        h = daily_clean["high"]
        l = daily_clean["low"]
        v = daily_clean["volume"]
        prev_c = c.shift(1)

        ret1 = c.pct_change()
        tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
        atr5 = tr.rolling(5, min_periods=5).mean()
        atr14 = tr.rolling(14, min_periods=14).mean()
        atr20 = tr.rolling(20, min_periods=20).mean()

        vol_60 = ret1.rolling(60, min_periods=45).std() * math.sqrt(252.0)
        vol_63 = ret1.rolling(63, min_periods=55).std() * math.sqrt(252.0)
        vol_126 = ret1.rolling(126, min_periods=110).std() * math.sqrt(252.0)
        vol_252 = ret1.rolling(252, min_periods=220).std() * math.sqrt(252.0)

        # Round 1 control 6M+12M score (no skip-5d)
        ret_126_raw = c / c.shift(126) - 1.0
        ret_252_raw = c / c.shift(252) - 1.0
        mom_6_12_ctrl = (
            0.5 * np.where(vol_126 > 0.05, ret_126_raw / vol_126, np.nan)
            + 0.5 * np.where(vol_252 > 0.05, ret_252_raw / vol_252, np.nan)
        )

        # Round 2 skip-5d volatility-adjusted momentum scores (vol floored at 10% to avoid sleepy outliers)
        c_skip5 = c.shift(5)
        ret_63_s5 = c_skip5 / c.shift(63) - 1.0
        ret_126_s5 = c_skip5 / c.shift(126) - 1.0
        ret_252_s5 = c_skip5 / c.shift(252) - 1.0
        v63_f = np.maximum(vol_63, 0.10)
        v126_f = np.maximum(vol_126, 0.10)
        v252_f = np.maximum(vol_252, 0.10)

        mom_6_12_s5 = 0.5 * (ret_126_s5 / v126_f) + 0.5 * (ret_252_s5 / v252_f)
        mom_3_6_s5 = 0.5 * (ret_63_s5 / v63_f) + 0.5 * (ret_126_s5 / v126_f)

        dates_ser = pd.Series(pd.to_datetime(daily_clean.index), index=daily_clean.index)
        gap_days = dates_ser.diff().dt.days.fillna(0)
        gap_quarantine = (gap_days > INTERIOR_GAP_DAYS).astype(int).rolling(20, min_periods=1).max() > 0

        daily_clean["ret1"] = ret1
        daily_clean["sma50"] = c.rolling(50, min_periods=50).mean()
        daily_clean["sma100"] = c.rolling(100, min_periods=100).mean()
        daily_clean["atr14"] = atr14
        daily_clean["atr14_pct"] = (atr14 / c) * 100.0
        daily_clean["vol_60"] = vol_60
        daily_clean["coil_prev"] = (atr5.shift(1) / atr20.shift(1).replace(0.0, np.nan)) <= 0.85
        daily_clean["high20_prev"] = h.shift(1).rolling(20, min_periods=20).max()
        daily_clean["prev_high20_prev"] = daily_clean["high20_prev"].shift(1)
        daily_clean["prev_close"] = prev_c
        daily_clean["med_to_cr"] = daily_clean["to_cr"].rolling(20, min_periods=15).median()
        daily_clean["med_vol20_prev"] = v.shift(1).rolling(20, min_periods=15).median()
        daily_clean["vol_rvol"] = v / daily_clean["med_vol20_prev"].replace(0.0, np.nan)
        daily_clean["close_pos"] = np.where((h - l) > 0, (c - l) / (h - l), 0.5)
        daily_clean["mom_6_12_ctrl"] = mom_6_12_ctrl
        daily_clean["mom_6_12_s5"] = mom_6_12_s5
        daily_clean["mom_3_6_s5"] = mom_3_6_s5
        daily_clean["max_abs_ret20"] = ret1.abs().rolling(20, min_periods=15).max()
        daily_clean["gap_quarantined"] = gap_quarantine

        eq_raw[sym] = daily_clean
        eq_ind[sym] = meta["industry"]

    if bench_df is not None and len(bench_df) > WARMUP_DAYS + 50:
        master_dates = sorted(bench_df.index.tolist())
        has_niftybees = True
    else:
        date_counts: dict[date, int] = {}
        for df in eq_raw.values():
            for d_val in df.index:
                date_counts[d_val] = date_counts.get(d_val, 0) + 1
        master_dates = sorted([d for d, cnt in date_counts.items() if cnt >= 50])
        has_niftybees = False

    syms = sorted(eq_raw.keys())
    n_days = len(master_dates)
    n_syms = len(syms)
    idx_master = pd.Index(master_dates)

    fields = [
        "open", "close", "ret1", "sma50", "sma100", "atr14", "atr14_pct", "vol_60",
        "coil_prev", "high20_prev", "prev_high20_prev", "prev_close", "med_to_cr",
        "vol_rvol", "close_pos", "mom_6_12_ctrl", "mom_6_12_s5", "mom_3_6_s5",
        "max_abs_ret20", "gap_quarantined",
    ]
    mats: dict[str, np.ndarray] = {}
    for f in fields:
        mat = np.full((n_days, n_syms), np.nan, dtype="float64")
        for j, sym in enumerate(syms):
            mat[:, j] = eq_raw[sym][f].reindex(idx_master).to_numpy(dtype="float64")
        mats[f] = mat

    mats["close_mtm"] = pd.DataFrame(mats["close"], index=idx_master, columns=syms).ffill().to_numpy(dtype="float64")

    # Market Breadth (% of liquid NIFTY 200 equities closing above 100 DMA — strictly causal EOD)
    valid_br = np.isfinite(mats["close"]) & np.isfinite(mats["sma100"]) & (mats["med_to_cr"] >= MIN_DAILY_TURNOVER_CR)
    above_100 = valid_br & (mats["close"] > mats["sma100"])
    valid_cnt = valid_br.sum(axis=1)
    breadth_100 = np.where(valid_cnt > 20, above_100.sum(axis=1) / np.maximum(1, valid_cnt), np.nan)

    # Benchmark series & Smooth 2-Tier Regime Gate (0 = Bear, 1 = Chop, 2 = Full Bull)
    if has_niftybees and bench_df is not None:
        b_aligned = bench_df.reindex(idx_master).ffill()
        bench_open = b_aligned["open"].to_numpy(dtype="float64")
        bench_close = b_aligned["close"].to_numpy(dtype="float64")
    else:
        with np.errstate(invalid="ignore"):
            ew_r = np.nanmean(mats["ret1"], axis=1)
        ew_r = np.where(np.isfinite(ew_r), ew_r, 0.0)
        bench_close = np.cumprod(1.0 + ew_r) * 100.0
        bench_open = bench_close.copy()

    bench_sma200 = pd.Series(bench_close).rolling(200, min_periods=200).mean().to_numpy(dtype="float64")
    idx_bull = np.isfinite(bench_sma200) & (bench_close > bench_sma200)
    breadth_bull = np.isfinite(breadth_100) & (breadth_100 >= BREADTH_THRESHOLD)
    regime_tier = idx_bull.astype(int) + breadth_bull.astype(int)  # 0, 1, or 2

    return {
        "dates": master_dates,
        "syms": syms,
        "industries": [eq_ind[s] for s in syms],
        "mats": mats,
        "bench_open": bench_open,
        "bench_close": bench_close,
        "idx_bull": idx_bull,
        "breadth_100": breadth_100,
        "regime_tier": regime_tier,
        "has_niftybees": has_niftybees,
        "glitches_repaired": all_glitches,
        "splits_applied": all_splits,
        "large_gaps_kept": all_large_gaps,
    }


def buy_shares_exact(cash: float, alloc_target: float, open_price: float, slip: float) -> tuple[int, float, float, float]:
    """Returns (qty, fill_price, total_cash_spent, explicit_charges)."""
    if cash <= 0 or alloc_target <= 0 or not (math.isfinite(open_price) and open_price > 0):
        return 0, 0.0, 0.0, 0.0
    budget = min(cash, alloc_target)
    fill = open_price * (1.0 + slip)
    qty = int(budget // fill)
    while qty > 0:
        gross = qty * fill
        chg = compute_cnc_buy_charges(gross)
        if gross + chg <= cash + 1e-9:
            return qty, fill, gross + chg, chg
        qty -= 1
    return 0, 0.0, 0.0, 0.0


def simulate_momentum_v2(
    panel: dict,
    start_idx: int,
    capital_inr: float,
    slip_bps: float,
    liquid_yield_pct: float,
    score_field: str,          # "mom_6_12_ctrl", "mom_6_12_s5", "mom_3_6_s5"
    use_smooth_regime: bool,
    use_ivol_sizing: bool,
    max_slots: int = 10,
    buffer_rank: int = 20,
    max_per_ind: int = 2,
) -> dict:
    """Engine 1 (V2): 10-Slot Vol-Adjusted Momentum with Optional Smooth 2-Tier Regime, Inverse-Vol Sizing & Liquid Sweep."""
    dates = panel["dates"]
    mats = panel["mats"]
    inds = panel["industries"]
    idx_bull = panel["idx_bull"]
    regime_tier = panel["regime_tier"]
    slip = slip_bps / 10000.0
    daily_rf = ((1.0 + liquid_yield_pct / 100.0) ** (1.0 / 252.0) - 1.0) if liquid_yield_pct > 0 else 0.0

    n_days = len(dates)
    open_m, close_m, mtm_m = mats["open"], mats["close"], mats["close_mtm"]
    sma100_m, score_m, to_m = mats["sma100"], mats[score_field], mats["med_to_cr"]
    vol60_m, maxret_m, gapq_m = mats["vol_60"], mats["max_abs_ret20"], mats["gap_quarantined"]

    cash = capital_inr
    positions: dict[int, dict] = {}
    pending_sells: set[int] = set()
    pending_target_slots = 0
    pending_rebal_buy = False
    pending_ranked_cands: list[tuple[int, float]] = []  # (sym_idx, vol60_at_signal)

    equity_curve: list[float] = []
    invested_weight_sum = 0.0
    closed_trades: list[dict] = []
    total_explicit_charges = 0.0
    total_slip_cost = 0.0
    total_cash_yield = 0.0

    def get_target_slots(t: int) -> int:
        if not use_smooth_regime:
            return max_slots if idx_bull[t] else 0
        tier = int(regime_tier[t])
        if tier >= 2:
            return max_slots
        if tier == 1:
            return max(1, max_slots // 2)
        return 0

    def compute_ranking(t: int) -> tuple[list[tuple[int, float]], dict[int, int]]:
        scores: list[tuple[float, int, float]] = []
        for j in range(len(inds)):
            c_val = close_m[t, j]
            s100 = sma100_m[t, j]
            ms = score_m[t, j]
            to_v = to_m[t, j]
            mr = maxret_m[t, j]
            gq = gapq_m[t, j]
            v60 = vol60_m[t, j]
            if (
                math.isfinite(c_val)
                and math.isfinite(s100)
                and math.isfinite(ms)
                and math.isfinite(to_v)
                and math.isfinite(mr)
                and (not (math.isfinite(gq) and gq > 0))
                and to_v >= MIN_DAILY_TURNOVER_CR
                and c_val > s100
                and ms > 0.0
                and mr < 0.25
            ):
                scores.append((ms, j, v60 if (math.isfinite(v60) and v60 > 0.10) else 0.30))
        scores.sort(key=lambda x: x[0], reverse=True)
        ranked = [(j, v60) for _, j, v60 in scores]
        rank_map = {j: r + 1 for r, (j, _) in enumerate(ranked)}
        return ranked, rank_map

    # Initial deployment from start_idx - 1 close -> start_idx open
    if start_idx > 0:
        tgt0 = get_target_slots(start_idx - 1)
        if tgt0 > 0:
            ranked0, _ = compute_ranking(start_idx - 1)
            pending_ranked_cands = ranked0
            pending_target_slots = tgt0
            pending_rebal_buy = True

    for t in range(start_idx, n_days):
        # 0. Overnight liquid ETF cash yield accrual on idle cash above ₹1,000 operational buffer
        if t > start_idx and daily_rf > 0.0 and cash > 1000.0:
            y_amt = (cash - 1000.0) * daily_rf
            cash += y_amt
            total_cash_yield += y_amt

        # 1. Execute scheduled sells at Day t Open
        for j in list(pending_sells):
            if j not in positions:
                pending_sells.discard(j)
                continue
            op = open_m[t, j]
            if not (math.isfinite(op) and op > 0):
                continue
            pos = positions.pop(j)
            pending_sells.discard(j)
            sell_fill = op * (1.0 - slip)
            gross_sell = pos["qty"] * sell_fill
            chg = compute_cnc_sell_charges(gross_sell)
            cash += gross_sell - chg
            total_explicit_charges += chg
            total_slip_cost += pos["qty"] * (op - sell_fill)
            net_pnl = (gross_sell - chg) - pos["entry_cost"]
            closed_trades.append(
                {
                    "entry_date": pos["entry_date"],
                    "exit_date": dates[t],
                    "hold_days": t - pos["entry_idx"],
                    "ret_pct": (net_pnl / pos["entry_cost"]) * 100.0,
                    "net_pnl": net_pnl,
                }
            )

        # 2. Execute scheduled rebalance buys at Day t Open (no trimming of kept holdings)
        if pending_rebal_buy:
            vacant = pending_target_slots - len(positions)
            held_val = sum(
                p["qty"] * (open_m[t, pj] if math.isfinite(open_m[t, pj]) else mtm_m[t, pj])
                for pj, p in positions.items()
            )
            cur_eq = cash + held_val
            target_eq_val = cur_eq * (pending_target_slots / max_slots)
            buy_budget = min(cash, max(0.0, target_eq_val - held_val))

            if vacant > 0 and buy_budget > 1500.0:
                ind_counts: dict[str, int] = {}
                for pj in positions:
                    ind = inds[pj]
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

                to_buy: list[tuple[int, float]] = []
                for j, v60 in pending_ranked_cands:
                    if len(to_buy) >= vacant:
                        break
                    if j in positions:
                        continue
                    op = open_m[t, j]
                    if not (math.isfinite(op) and op > 0):
                        continue
                    ind = inds[j]
                    if ind != "Unknown" and ind_counts.get(ind, 0) >= max_per_ind:
                        continue
                    to_buy.append((j, v60))
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

                if to_buy:
                    if use_ivol_sizing:
                        raw_w = np.array([1.0 / max(0.15, v60) for _, v60 in to_buy], dtype="float64")
                        rel_w = np.clip(raw_w / np.mean(raw_w), 0.65, 1.45)
                        norm_w = rel_w / np.sum(rel_w)
                    else:
                        norm_w = np.full(len(to_buy), 1.0 / len(to_buy), dtype="float64")

                    max_single_cap = 1.50 * (cur_eq / max_slots)
                    for idx_b, (j, _) in enumerate(to_buy):
                        op = open_m[t, j]
                        alloc = min(buy_budget * float(norm_w[idx_b]), max_single_cap)
                        qty, fill, spent, chg = buy_shares_exact(cash, alloc, op, slip)
                        if qty > 0:
                            cash -= spent
                            total_explicit_charges += chg
                            total_slip_cost += qty * (fill - op)
                            positions[j] = {
                                "qty": qty,
                                "entry_price": fill,
                                "entry_cost": spent,
                                "entry_date": dates[t],
                                "entry_idx": t,
                            }
            pending_rebal_buy = False
            pending_ranked_cands = []

        # 3. Mark-to-market EOD equity & average invested exposure
        pos_val = 0.0
        for j, pos in positions.items():
            px = close_m[t, j] if math.isfinite(close_m[t, j]) else mtm_m[t, j]
            if math.isfinite(px):
                pos_val += pos["qty"] * px
        tot_eq = cash + pos_val
        equity_curve.append(tot_eq)
        if tot_eq > 0:
            invested_weight_sum += pos_val / tot_eq

        # 4. Month-end signal evaluation -> execute on first trading day of next month open
        if t + 1 < n_days and dates[t].month != dates[t + 1].month:
            tgt_slots = get_target_slots(t)
            if tgt_slots == 0:
                for j in positions:
                    pending_sells.add(j)
                pending_rebal_buy = False
                pending_target_slots = 0
            else:
                ranked, rank_map = compute_ranking(t)
                eff_buf = max(tgt_slots + 5, int(round(buffer_rank * tgt_slots / max_slots)))
                surviving: list[int] = []
                for j in positions:
                    rk = rank_map.get(j, 9999)
                    c_val = close_m[t, j]
                    s100 = sma100_m[t, j]
                    if rk > eff_buf or not (math.isfinite(c_val) and math.isfinite(s100) and c_val > s100):
                        pending_sells.add(j)
                    else:
                        surviving.append(j)

                # Step down cleanly when regime transitions from Tier 2 (10 slots) -> Tier 1 (5 slots)
                if len(surviving) > tgt_slots:
                    surviving.sort(key=lambda j: rank_map.get(j, 9999), reverse=True)
                    for j in surviving[: len(surviving) - tgt_slots]:
                        pending_sells.add(j)

                pending_ranked_cands = ranked
                pending_target_slots = tgt_slots
                pending_rebal_buy = True

    return {
        "dates": dates[start_idx:],
        "equity": np.array(equity_curve, dtype="float64"),
        "trades": closed_trades,
        "avg_exp_pct": (invested_weight_sum / max(1, len(equity_curve))) * 100.0,
        "explicit_charges": total_explicit_charges,
        "slip_cost": total_slip_cost,
        "cash_yield": total_cash_yield,
    }


def simulate_coil20d_v2(
    panel: dict,
    start_idx: int,
    capital_inr: float,
    slip_bps: float,
    liquid_yield_pct: float,
    max_slots: int = 6,
    max_per_ind: int = 2,
) -> dict:
    """Engine 2 (V2): 20D Volatility Coil Trend with Smooth 2-Tier Regime Tightening, Inverse-Vol Sizing & Liquid Sweep."""
    dates = panel["dates"]
    mats = panel["mats"]
    inds = panel["industries"]
    regime_tier = panel["regime_tier"]
    slip = slip_bps / 10000.0
    daily_rf = ((1.0 + liquid_yield_pct / 100.0) ** (1.0 / 252.0) - 1.0) if liquid_yield_pct > 0 else 0.0

    n_days = len(dates)
    open_m, close_m, mtm_m = mats["open"], mats["close"], mats["close_mtm"]
    sma50_m, sma100_m = mats["sma50"], mats["sma100"]
    atr14_m, atr14_pct_m = mats["atr14"], mats["atr14_pct"]
    coil_m, h20_m, ph20_m = mats["coil_prev"], mats["high20_prev"], mats["prev_high20_prev"]
    prev_c_m, to_m, rvol_m = mats["prev_close"], mats["med_to_cr"], mats["vol_rvol"]
    cpos_m, gapq_m = mats["close_pos"], mats["gap_quarantined"]

    cash = capital_inr
    positions: dict[int, dict] = {}
    pending_sells: set[int] = set()
    pending_buys: list[tuple[int, float, float]] = []  # (sym_idx, entry_atr, atr_pct)
    pending_slot_cap = max_slots

    equity_curve: list[float] = []
    invested_weight_sum = 0.0
    closed_trades: list[dict] = []
    total_explicit_charges = 0.0
    total_slip_cost = 0.0
    total_cash_yield = 0.0

    for t in range(start_idx, n_days):
        if t > start_idx and daily_rf > 0.0 and cash > 1000.0:
            y_amt = (cash - 1000.0) * daily_rf
            cash += y_amt
            total_cash_yield += y_amt

        # 1. Execute pending sells at Day t Open
        for j in list(pending_sells):
            if j not in positions:
                pending_sells.discard(j)
                continue
            op = open_m[t, j]
            if not (math.isfinite(op) and op > 0):
                continue
            pos = positions.pop(j)
            pending_sells.discard(j)
            sell_fill = op * (1.0 - slip)
            gross_sell = pos["qty"] * sell_fill
            chg = compute_cnc_sell_charges(gross_sell)
            cash += gross_sell - chg
            total_explicit_charges += chg
            total_slip_cost += pos["qty"] * (op - sell_fill)
            net_pnl = (gross_sell - chg) - pos["entry_cost"]
            closed_trades.append(
                {
                    "entry_date": pos["entry_date"],
                    "exit_date": dates[t],
                    "hold_days": t - pos["entry_idx"],
                    "ret_pct": (net_pnl / pos["entry_cost"]) * 100.0,
                    "net_pnl": net_pnl,
                }
            )

        # 2. Execute pending buys at Day t Open (inverse-ATR% sizing, bounded by smooth regime slot cap)
        if pending_buys:
            held_val = sum(
                p["qty"] * (open_m[t, pj] if math.isfinite(open_m[t, pj]) else mtm_m[t, pj])
                for pj, p in positions.items()
            )
            cur_eq = cash + held_val
            base_slot = cur_eq / max_slots
            ind_counts: dict[str, int] = {}
            for pj in positions:
                ind = inds[pj]
                ind_counts[ind] = ind_counts.get(ind, 0) + 1

            for j, sig_atr, sig_atr_pct in pending_buys:
                if len(positions) >= pending_slot_cap or cash < 2000.0:
                    break
                if j in positions:
                    continue
                op = open_m[t, j]
                if not (math.isfinite(op) and op > 0):
                    continue
                ind = inds[j]
                if ind != "Unknown" and ind_counts.get(ind, 0) >= max_per_ind:
                    continue

                vol_mult = min(1.45, max(0.65, 2.5 / max(1.0, sig_atr_pct)))
                alloc = min(cash, base_slot * vol_mult)
                qty, fill, spent, chg = buy_shares_exact(cash, alloc, op, slip)
                if qty > 0:
                    cash -= spent
                    total_explicit_charges += chg
                    total_slip_cost += qty * (fill - op)
                    positions[j] = {
                        "qty": qty,
                        "entry_price": fill,
                        "entry_cost": spent,
                        "entry_atr": sig_atr,
                        "highest_close": fill,
                        "entry_date": dates[t],
                        "entry_idx": t,
                    }
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1
            pending_buys = []

        # 3. Mark-to-market EOD equity & exposure
        pos_val = 0.0
        for j, pos in positions.items():
            px = close_m[t, j] if math.isfinite(close_m[t, j]) else mtm_m[t, j]
            if math.isfinite(px):
                pos_val += pos["qty"] * px
                if px > pos["highest_close"]:
                    pos["highest_close"] = px
        tot_eq = cash + pos_val
        equity_curve.append(tot_eq)
        if tot_eq > 0:
            invested_weight_sum += pos_val / tot_eq

        if t + 1 >= n_days:
            break

        # 4. Regime-Adaptive EOD Exits (3.0x ATR in Bull -> 2.0x ATR in Chop -> 1.5x ATR / SMA50 in Bear)
        tier = int(regime_tier[t])
        trail_mult = 3.0 if tier >= 2 else (2.0 if tier == 1 else 1.5)
        for j, pos in positions.items():
            if j in pending_sells:
                continue
            c_val = close_m[t, j]
            if not math.isfinite(c_val):
                continue
            atr_t = atr14_m[t, j]
            eff_atr = atr_t if math.isfinite(atr_t) else pos["entry_atr"]
            init_stop = pos["entry_price"] - 2.5 * pos["entry_atr"]
            trail_stop = pos["highest_close"] - trail_mult * eff_atr
            s50 = sma50_m[t, j]
            bear_break = (tier == 0) and math.isfinite(s50) and (c_val < s50)
            if c_val < max(init_stop, trail_stop) or bear_break:
                pending_sells.add(j)

        # 5. EOD Coil Entry Signals (Tier 2 -> 6 slots, Tier 1 -> 3 slots, Tier 0 -> 0 new entries)
        slot_cap_t = max_slots if tier >= 2 else (max(1, max_slots // 2) if tier == 1 else 0)
        pending_slot_cap = slot_cap_t
        projected_open = len(positions) - len(pending_sells)
        if slot_cap_t > 0 and projected_open < slot_cap_t:
            scored: list[tuple[float, int, float, float]] = []
            for j in range(len(inds)):
                if j in positions:
                    continue
                c_val = close_m[t, j]
                pc = prev_c_m[t, j]
                to_v = to_m[t, j]
                atr_t = atr14_m[t, j]
                apct = atr14_pct_m[t, j]
                gq = gapq_m[t, j]
                s100 = sma100_m[t, j]
                h20, ph20 = h20_m[t, j], ph20_m[t, j]
                rv, cp, cl = rvol_m[t, j], cpos_m[t, j], coil_m[t, j]
                if (
                    math.isfinite(c_val)
                    and math.isfinite(pc)
                    and math.isfinite(to_v)
                    and math.isfinite(atr_t)
                    and math.isfinite(apct)
                    and math.isfinite(s100)
                    and math.isfinite(h20)
                    and math.isfinite(ph20)
                    and math.isfinite(rv)
                    and math.isfinite(cp)
                    and math.isfinite(cl)
                    and atr_t > 0
                    and to_v >= MIN_DAILY_TURNOVER_CR
                    and not (math.isfinite(gq) and gq > 0)
                    and cl > 0.5
                    and c_val > s100
                    and c_val > h20
                    and pc <= ph20
                    and rv >= 1.5
                    and cp >= 0.60
                ):
                    scored.append((rv, j, atr_t, apct))

            scored.sort(key=lambda x: x[0], reverse=True)
            pending_buys = [(j, atr_t, apct) for _, j, atr_t, apct in scored[: max_slots * 2]]

    return {
        "dates": dates[start_idx:],
        "equity": np.array(equity_curve, dtype="float64"),
        "trades": closed_trades,
        "avg_exp_pct": (invested_weight_sum / max(1, len(equity_curve))) * 100.0,
        "explicit_charges": total_explicit_charges,
        "slip_cost": total_slip_cost,
        "cash_yield": total_cash_yield,
    }


def simulate_niftybees_bh(panel: dict, start_idx: int, capital_inr: float, slip_bps: float) -> dict:
    dates = panel["dates"][start_idx:]
    b_open = panel["bench_open"][start_idx:]
    b_close = panel["bench_close"][start_idx:]
    slip = slip_bps / 10000.0
    qty, fill, spent, chg = buy_shares_exact(capital_inr, capital_inr, float(b_open[0]), slip)
    cash_rem = capital_inr - spent
    eq = cash_rem + qty * b_close
    return {
        "dates": dates,
        "equity": eq,
        "trades": [],
        "avg_exp_pct": 100.0,
        "explicit_charges": chg,
        "slip_cost": qty * (fill - float(b_open[0])),
        "cash_yield": 0.0,
    }


def simulate_ew200_monthly_bh(panel: dict, start_idx: int, capital_inr: float) -> dict:
    """Zero-Cost Monthly-Rebalanced Equal-Weight NIFTY 200 Hurdle (removes daily mean-reversion boost)."""
    dates = panel["dates"]
    ret1_m = panel["mats"]["ret1"]
    close_m = panel["mats"]["close"]
    n_days, n_syms = ret1_m.shape

    eq_curve: list[float] = []
    month_base_eq = capital_inr
    active_mask = np.isfinite(close_m[start_idx - 1])
    units = np.ones(n_syms, dtype="float64")

    for t in range(start_idx, n_days):
        if t > start_idx and dates[t].month != dates[t - 1].month:
            month_base_eq = eq_curve[-1]
            active_mask = np.isfinite(close_m[t - 1])
            units = np.ones(n_syms, dtype="float64")

        r_day = np.where(np.isfinite(ret1_m[t]), ret1_m[t], 0.0)
        units = np.where(active_mask, units * (1.0 + r_day), units)
        n_act = int(active_mask.sum())
        cur_eq = month_base_eq * (float(units[active_mask].sum()) / n_act) if n_act > 0 else month_base_eq
        eq_curve.append(cur_eq)

    return {
        "dates": dates[start_idx:],
        "equity": np.array(eq_curve, dtype="float64"),
        "trades": [],
        "avg_exp_pct": 100.0,
        "explicit_charges": 0.0,
        "slip_cost": 0.0,
        "cash_yield": 0.0,
    }


def blend_results(dates: list[date], sleeves: list[tuple[dict, float]], capital_inr: float) -> dict:
    """Blends sleeve equity curves using static initial capital weights (zero artificial rebalancing)."""
    total_eq = np.zeros_like(sleeves[0][0]["equity"], dtype="float64")
    avg_exp = 0.0
    tot_chg = 0.0
    tot_slip = 0.0
    tot_yield = 0.0
    for res, w in sleeves:
        total_eq += (res["equity"] / res["equity"][0]) * (capital_inr * w)
        avg_exp += res["avg_exp_pct"] * w
        tot_chg += res["explicit_charges"] * w
        tot_slip += res["slip_cost"] * w
        tot_yield += res["cash_yield"] * w
    return {
        "dates": dates,
        "equity": total_eq,
        "trades": [],
        "avg_exp_pct": avg_exp,
        "explicit_charges": tot_chg,
        "slip_cost": tot_slip,
        "cash_yield": tot_yield,
    }


def compute_curve_metrics(dates: list[date], eq: np.ndarray) -> dict:
    if len(eq) < 2 or eq[0] <= 0:
        return {"cagr": 0.0, "tot_ret": 0.0, "max_dd": 0.0, "calmar": 0.0, "sharpe": 0.0}
    days_span = max(1, (dates[-1] - dates[0]).days)
    years = days_span / 365.25
    tot_ret = (eq[-1] / eq[0] - 1.0) * 100.0
    cagr = ((eq[-1] / eq[0]) ** (1.0 / years) - 1.0) * 100.0 if years > 0.05 else tot_ret

    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak * 100.0
    max_dd = float(dd.max())
    calmar = (cagr / max_dd) if max_dd > 0.01 else float("inf")

    rets = np.diff(eq) / eq[:-1]
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (float(np.mean(rets)) / std * math.sqrt(252.0)) if std > 1e-12 else 0.0
    return {"cagr": cagr, "tot_ret": tot_ret, "max_dd": max_dd, "calmar": calmar, "sharpe": sharpe}


def compute_yearly_returns(dates: list[date], eq: np.ndarray) -> dict[int, float]:
    s = pd.Series(eq, index=pd.to_datetime(dates))
    years = sorted(s.index.year.unique().tolist())
    out: dict[int, float] = {}
    prev_end = float(s.iloc[0])
    for yr in years:
        sub = s[s.index.year == yr]
        if sub.empty:
            continue
        end_v = float(sub.iloc[-1])
        out[yr] = (end_v / prev_end - 1.0) * 100.0
        prev_end = end_v
    return out


def summarize_trades(trades: list[dict]) -> tuple[int, float, float]:
    if not trades:
        return 0, 0.0, 0.0
    n = len(trades)
    win = sum(1 for tr in trades if tr["net_pnl"] > 0) / n * 100.0
    avg_hold = sum(tr["hold_days"] for tr in trades) / n
    return n, win, avg_hold


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 2 Daily Quant Portfolio V2 (5Y NIFTY 200)")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results/daily_quant_v2")
    parser.add_argument("--capital-inr", type=float, default=100000.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--stress-bps", type=float, default=20.0)
    parser.add_argument("--liquid-yield-pct", type=float, default=6.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pass 1: Resampling 5m Parquets, repairing quote glitches/splits & computing causal factors...")
    panel = build_daily_panel(data_dir)
    dates = panel["dates"]
    if len(dates) <= WARMUP_DAYS + 30:
        raise RuntimeError(f"Insufficient trading days ({len(dates)}) for {WARMUP_DAYS}-day warm-up.")

    start_idx = WARMUP_DAYS
    eval_dates = dates[start_idx:]
    eval_tiers = panel["regime_tier"][start_idx:]
    t2_pct = float((eval_tiers == 2).mean() * 100.0)
    t1_pct = float((eval_tiers == 1).mean() * 100.0)
    t0_pct = float((eval_tiers == 0).mean() * 100.0)

    def run_suite(slip: float, liq_pct: float) -> dict[str, dict]:
        res = {
            "BM1_NIFTYBEES_BH": simulate_niftybees_bh(panel, start_idx, args.capital_inr, slip),
            "BM2_EW200_MTHLY": simulate_ew200_monthly_bh(panel, start_idx, args.capital_inr),
            "V2_E1_MOM10_CTRL": simulate_momentum_v2(
                panel, start_idx, args.capital_inr, slip, liq_pct,
                score_field="mom_6_12_ctrl", use_smooth_regime=False, use_ivol_sizing=False,
                max_slots=10, buffer_rank=20, max_per_ind=2,
            ),
            "V2_E1_MOM10_SMOOTH_6M12M": simulate_momentum_v2(
                panel, start_idx, args.capital_inr, slip, liq_pct,
                score_field="mom_6_12_s5", use_smooth_regime=True, use_ivol_sizing=True,
                max_slots=10, buffer_rank=20, max_per_ind=2,
            ),
            "V2_E1_MOM10_SMOOTH_3M6M": simulate_momentum_v2(
                panel, start_idx, args.capital_inr, slip, liq_pct,
                score_field="mom_3_6_s5", use_smooth_regime=True, use_ivol_sizing=True,
                max_slots=10, buffer_rank=20, max_per_ind=2,
            ),
            "V2_E2_COIL20D_SMOOTH": simulate_coil20d_v2(
                panel, start_idx, args.capital_inr, slip, liq_pct,
                max_slots=6, max_per_ind=2,
            ),
        }
        res["BLEND_50_MOM612_50_COIL"] = blend_results(
            eval_dates, [(res["V2_E1_MOM10_SMOOTH_6M12M"], 0.50), (res["V2_E2_COIL20D_SMOOTH"], 0.50)],
            args.capital_inr,
        )
        res["BLEND_50_MOM36_50_COIL"] = blend_results(
            eval_dates, [(res["V2_E1_MOM10_SMOOTH_3M6M"], 0.50), (res["V2_E2_COIL20D_SMOOTH"], 0.50)],
            args.capital_inr,
        )
        res["BLEND_60_MOM612_40_COIL"] = blend_results(
            eval_dates, [(res["V2_E1_MOM10_SMOOTH_6M12M"], 0.60), (res["V2_E2_COIL20D_SMOOTH"], 0.40)],
            args.capital_inr,
        )
        return res

    print(f"Pass 2: Running V2 suite ({eval_dates[0]} -> {eval_dates[-1]}, {len(eval_dates)} sessions)...")
    base_res = run_suite(args.slippage_bps, args.liquid_yield_pct)
    zero_cash_res = run_suite(args.slippage_bps, 0.0)
    stress_res = run_suite(args.stress_bps, args.liquid_yield_pct)

    # Save daily equity curves CSV
    eq_df = pd.DataFrame({"date": eval_dates})
    for k, v in base_res.items():
        eq_df[k] = np.round(v["equity"], 2)
    eq_df.to_csv(out_dir / "daily_equity_curves_v2.csv", index=False)

    is_mask = np.array([d <= IS_END_DATE for d in eval_dates])
    oos_mask = np.array([d >= OOS_START_DATE for d in eval_dates])
    is_dates = [d for d, m in zip(eval_dates, is_mask) if m]
    oos_dates = [d for d, m in zip(eval_dates, oos_mask) if m]

    bm1_cagr = compute_curve_metrics(eval_dates, base_res["BM1_NIFTYBEES_BH"]["equity"])["cagr"]
    bm2_cagr = compute_curve_metrics(eval_dates, base_res["BM2_EW200_MTHLY"]["equity"])["cagr"]
    bm2_oos = compute_curve_metrics(oos_dates, base_res["BM2_EW200_MTHLY"]["equity"][oos_mask])["cagr"]

    ordered_keys = list(base_res.keys())
    summary_rows: list[dict] = []
    isoos_rows: list[dict] = []
    yearly_map: dict[str, dict[int, float]] = {}

    for k in ordered_keys:
        r = base_res[k]
        zr = zero_cash_res[k]
        sr = stress_res[k]
        m = compute_curve_metrics(eval_dates, r["equity"])
        zm = compute_curve_metrics(eval_dates, zr["equity"])
        sm = compute_curve_metrics(eval_dates, sr["equity"])
        m_is = compute_curve_metrics(is_dates, r["equity"][is_mask]) if len(is_dates) > 5 else m
        m_oos = compute_curve_metrics(oos_dates, r["equity"][oos_mask]) if len(oos_dates) > 5 else m
        n_tr, win_pct, avg_hold = summarize_trades(r["trades"])
        tot_cost = r["explicit_charges"] + r["slip_cost"]

        summary_rows.append(
            {
                "strategy": k,
                "cagr": round(m["cagr"], 2),
                "cagr_0cash": round(zm["cagr"], 2),
                "stress_cagr": round(sm["cagr"], 2),
                "tot_ret": round(m["tot_ret"], 1),
                "max_dd": round(m["max_dd"], 1),
                "calmar": round(m["calmar"], 2) if math.isfinite(m["calmar"]) else 99.0,
                "sharpe": round(m["sharpe"], 2),
                "exp_pct": round(r["avg_exp_pct"], 0),
                "trades": n_tr,
                "win_pct": round(win_pct, 1),
                "avg_hold": round(avg_hold, 1),
                "costs_inr": round(tot_cost, 0),
                "cash_y_inr": round(r["cash_yield"], 0),
            }
        )
        isoos_rows.append(
            {
                "strategy": k,
                "is_cagr": m_is["cagr"],
                "is_dd": m_is["max_dd"],
                "oos_cagr": m_oos["cagr"],
                "oos_dd": m_oos["max_dd"],
                "alpha_bm1": m["cagr"] - bm1_cagr,
                "alpha_bm2": m["cagr"] - bm2_cagr,
                "oos_alpha_bm2": m_oos["cagr"] - bm2_oos,
            }
        )
        yearly_map[k] = compute_yearly_returns(eval_dates, r["equity"])

    pd.DataFrame(summary_rows).to_csv(out_dir / "daily_quant_v2_summary.csv", index=False)

    corr_keys = ["BM1_NIFTYBEES_BH", "V2_E1_MOM10_SMOOTH_6M12M", "V2_E1_MOM10_SMOOTH_3M6M", "V2_E2_COIL20D_SMOOTH"]
    ret_df = pd.DataFrame({k: pd.Series(base_res[k]["equity"]).pct_change() for k in corr_keys}).dropna()
    corr_mat = ret_df.corr()

    all_years = sorted({yr for ym in yearly_map.values() for yr in ym.keys()})
    elapsed = time.monotonic() - t0

    md = [
        f"# Round 2 Daily Quant Portfolio (V2) — NIFTY 200 Cash Delivery ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        f"- **Eval Window:** `{eval_dates[0]}` → `{eval_dates[-1]}` ({len(eval_dates):,} trading days, {len(panel['syms'])} equities) | Smooth Regime Split: `Tier 2 Bull {t2_pct:.0f}%` / `Tier 1 Chop {t1_pct:.0f}%` / `Tier 0 Bear {t0_pct:.0f}%`",
        f"- **Costs & Liquid Sweep:** Initial Capital `₹{args.capital_inr:,.0f}` | 2026 Angel One + NSE CNC Delivery + `{args.slippage_bps:.0f} bps/side` (`{args.stress_bps:.0f} bps/side` stress) | Idle Cash Sweep: `{args.liquid_yield_pct:.1f}%` p.a. net (vs. `0%` Cash column for pure equity alpha check) | Runtime: `{elapsed:.1f}s`\n",
        "## 1. Full-Period Performance (Net of 2026 CNC Costs)",
        f"| Strategy / Benchmark | **CAGR ({args.liquid_yield_pct:.0f}% Cash)** | CAGR (0% Cash) | Stress ({args.stress_bps:.0f}bp) | Total Ret% | **Max DD%** | **Calmar** | **Sharpe** | Avg Exp% | Trades | Win% | Costs ₹ / Cash Yield ₹ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        tr_str = str(r["trades"]) if r["trades"] > 0 else "—"
        win_str = f"{r['win_pct']:.1f}%" if r["trades"] > 0 else "—"
        md.append(
            f"| `{r['strategy']}` | **{r['cagr']:+.2f}%** | {r['cagr_0cash']:+.2f}% | {r['stress_cagr']:+.2f}% | "
            f"{r['tot_ret']:+.1f}% | **{r['max_dd']:.1f}%** | **{r['calmar']:.2f}** | **{r['sharpe']:.2f}** | "
            f"{r['exp_pct']:.0f}% | {tr_str} | {win_str} | ₹{r['costs_inr']:,.0f} / +₹{r['cash_y_inr']:,.0f} |"
        )

    md.extend(
        [
            "\n## 2. In-Sample vs. Out-of-Sample & Survivorship-Adjusted Alpha",
            "| Strategy / Benchmark | IS CAGR (<=24) | IS Max DD | **OOS CAGR (25–26)** | **OOS Max DD** | Alpha vs NIFTYBEES | **Alpha vs EW-200** | **OOS Alpha vs EW-200** |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in isoos_rows:
        md.append(
            f"| `{r['strategy']}` | {r['is_cagr']:+.1f}% | {r['is_dd']:.1f}% | **{r['oos_cagr']:+.1f}%** | "
            f"**{r['oos_dd']:.1f}%** | {r['alpha_bm1']:+.1f}% | **{r['alpha_bm2']:+.1f}%** | **{r['oos_alpha_bm2']:+.1f}%** |"
        )

    yr_hdr = " | ".join(str(y) for y in all_years)
    yr_sep = " | ".join("---:" for _ in all_years)
    md.extend(
        [
            "\n## 3. Calendar Year-by-Year Net Returns (%)",
            f"| Strategy / Benchmark | {yr_hdr} |",
            f"| :--- | {yr_sep} |",
        ]
    )
    for k in ordered_keys:
        vals = " | ".join(f"{yearly_map[k].get(y, 0.0):+.1f}%" for y in all_years)
        md.append(f"| `{k}` | {vals} |")

    short_n = {
        "BM1_NIFTYBEES_BH": "NIFTY",
        "V2_E1_MOM10_SMOOTH_6M12M": "MOM_6M12M",
        "V2_E1_MOM10_SMOOTH_3M6M": "MOM_3M6M",
        "V2_E2_COIL20D_SMOOTH": "COIL_20D",
    }
    md.extend(
        [
            "\n## 4. Daily Return Correlation Matrix",
            "| Sleeve | " + " | ".join(short_n[k] for k in corr_keys) + " |",
            "| :--- | " + " | ".join("---:" for _ in corr_keys) + " |",
        ]
    )
    for k1 in corr_keys:
        row_c = " | ".join(f"{corr_mat.loc[k1, k2]:.2f}" for k2 in corr_keys)
        md.append(f"| `{short_n[k1]}` | {row_c} |")

    md.extend(
        [
            "\n## 5. Data Hygiene Audit (Glitches Repaired, Splits Adjusted & Real Gaps Kept)",
            f"- **Isolated pre-split quote glitches repaired:** `{len(panel['glitches_repaired'])}` events",
            f"- **One-way >=45% splits/bonuses adjusted:** `{len(panel['splits_applied'])}` events",
            f"- **Real >=20% overnight gaps retained:** `{len(panel['large_gaps_kept'])}` events",
        ]
    )
    if panel["glitches_repaired"]:
        g_str = ", ".join(
            f"{x['symbol']} ({x['start_date']}..{x['end_date']}, up={x['up_ratio']}x/dn={x['dn_ratio']}x → *{x['factor']})"
            for x in panel["glitches_repaired"]
        )
        md.append(f"- **Repaired Glitches:** {g_str}")
    if panel["splits_applied"]:
        sp_str = ", ".join(
            f"{x['symbol']} ({x['date']}, ratio={x['raw_ratio']}→{x['factor']})"
            for x in panel["splits_applied"][:15]
        )
        md.append(f"- **Adjusted Splits:** {sp_str}")
    if panel["large_gaps_kept"]:
        gp_str = ", ".join(
            f"{x['symbol']} ({x['date']}, {x['gap_pct']:+.1f}%)"
            for x in sorted(panel["large_gaps_kept"], key=lambda x: abs(x["gap_pct"]), reverse=True)[:12]
        )
        md.append(f"- **Retained Real Gaps:** {gp_str}")

    report = "\n".join(md) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(report)

    active = [r for r in summary_rows if not r["strategy"].startswith("BM")]
    best = max(active, key=lambda x: (x["calmar"], x["cagr"]))
    tg_msg = (
        f"🚀 <b>Round 2 Daily Quant Portfolio (V2) Done</b>\n"
        f"Benchmarks: NIFTYBEES <b>{bm1_cagr:+.1f}%</b> | EW-200 Monthly <b>{bm2_cagr:+.1f}%</b>\n"
        f"Top System: <code>{html.escape(best['strategy'])}</code>\n"
        f"CAGR=<b>{best['cagr']:+.1f}%</b> (0% Cash: {best['cagr_0cash']:+.1f}%) | "
        f"Max DD=<b>{best['max_dd']:.1f}%</b> | Calmar=<b>{best['calmar']:.2f}</b> | Sharpe=<b>{best['sharpe']:.2f}</b>\n"
        f"<i>Full 5-table audit + OOS alpha in GitHub Actions Summary.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>Daily Quant V2 Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
