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
STD_SPLIT_FACTORS = (0.10, 0.20, 0.25, 1.0 / 3.0, 0.50)


def compute_cnc_buy_charges(buy_val: float) -> float:
    """2026 Angel One + NSE Cash Equity Delivery (CNC) Buy-Side Charges."""
    if buy_val <= 0:
        return 0.0
    brok = min(20.0, max(5.0, 0.001 * buy_val))
    stt = 0.001 * buy_val              # 0.1% delivery STT on buy
    nse_txn = 0.0000307 * buy_val      # NSE txn + IPFT
    sebi = 0.000001 * buy_val          # SEBI turnover fee
    stamp = 0.00015 * buy_val          # 0.015% buy stamp duty
    gst = 0.18 * (brok + nse_txn + sebi)
    return brok + stt + nse_txn + sebi + stamp + gst


def compute_cnc_sell_charges(sell_val: float) -> float:
    """2026 Angel One + NSE Cash Equity Delivery (CNC) Sell-Side Charges (incl. ₹20 + GST DP)."""
    if sell_val <= 0:
        return 0.0
    brok = min(20.0, max(5.0, 0.001 * sell_val))
    stt = 0.001 * sell_val             # 0.1% delivery STT on sell
    nse_txn = 0.0000307 * sell_val
    sebi = 0.000001 * sell_val
    dp = 20.0                          # Flat ₹20 DP debit charge per scrip sell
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

    # Regular NSE hours only (drops 1-hour Muhurat evening sessions)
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


def clean_unadjusted_splits(
    sym: str,
    daily: pd.DataFrame,
    ca_dates: set[date],
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """
    Backward-adjust ONLY unmistakable >=45% overnight splits/bonuses (1:10, 1:5, 1:4, 1:3, 1:2)
    so real earnings/news crashes are NEVER erased. Logs every split & >=20% gap for audit.
    """
    df = daily.copy()
    o = df["open"].to_numpy(dtype="float64").copy()
    h = df["high"].to_numpy(dtype="float64").copy()
    l = df["low"].to_numpy(dtype="float64").copy()
    c = df["close"].to_numpy(dtype="float64").copy()
    v = df["volume"].to_numpy(dtype="float64").copy()
    dates = df.index.tolist()

    splits_applied: list[dict] = []
    large_gaps_kept: list[dict] = []

    for k in range(1, len(dates)):
        if c[k - 1] <= 0 or o[k] <= 0:
            continue
        ratio = o[k] / c[k - 1]
        if abs(ratio - 1.0) < 0.20:
            continue

        nearest = min(STD_SPLIT_FACTORS, key=lambda f: abs(ratio - f) / f)
        rel_err = abs(ratio - nearest) / nearest
        is_obvious_split = (ratio <= 0.55) and (rel_err <= 0.06)

        if is_obvious_split:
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
    return df, splits_applied, large_gaps_kept


def compute_wilder_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_l == 0.0) & (avg_g > 0.0), 100.0, rsi)
    rsi = np.where((avg_g == 0.0) & (avg_l > 0.0), 0.0, rsi)
    return pd.Series(rsi, index=close.index, dtype="float64")


def build_daily_panel(data_dir: Path) -> dict:
    """Resamples 5m Parquets to regular-session Daily OHLCV and precomputes causal features."""
    meta_map, parquets = load_manifest_metadata(data_dir)
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    eq_raw: dict[str, pd.DataFrame] = {}
    eq_ind: dict[str, str] = {}
    bench_df: pd.DataFrame | None = None
    all_splits: list[dict] = []
    all_large_gaps: list[dict] = []

    for pq_path in parquets:
        sym = pq_path.stem.upper()
        meta = meta_map[sym]
        daily = read_daily_from_5m_parquet(pq_path)
        if daily.empty or len(daily) < 30:
            continue

        if meta["is_benchmark"]:
            bench_df, sp_b, _ = clean_unadjusted_splits(sym, daily, meta["ca_dates"])
            all_splits.extend(sp_b)
            continue

        daily_clean, sp_log, gap_log = clean_unadjusted_splits(sym, daily, meta["ca_dates"])
        all_splits.extend(sp_log)
        all_large_gaps.extend(gap_log)

        # Compute all causal indicators on each stock's own trading calendar BEFORE master alignment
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

        vol_126 = ret1.rolling(126, min_periods=110).std() * math.sqrt(252.0)
        vol_252 = ret1.rolling(252, min_periods=220).std() * math.sqrt(252.0)
        ret_126 = c / c.shift(126) - 1.0
        ret_252 = c / c.shift(252) - 1.0
        sh_126 = np.where(vol_126 > 0.05, ret_126 / vol_126, np.nan)
        sh_252 = np.where(vol_252 > 0.05, ret_252 / vol_252, np.nan)

        dates_ser = pd.Series(pd.to_datetime(daily_clean.index), index=daily_clean.index)
        gap_days = dates_ser.diff().dt.days.fillna(0)
        gap_quarantine = (gap_days > INTERIOR_GAP_DAYS).astype(int).rolling(20, min_periods=1).max() > 0

        daily_clean["ret1"] = ret1
        daily_clean["sma100"] = c.rolling(100, min_periods=100).mean()
        daily_clean["sma200"] = c.rolling(200, min_periods=200).mean()
        daily_clean["atr5"] = atr5
        daily_clean["atr14"] = atr14
        daily_clean["atr20"] = atr20
        daily_clean["atr14_pct"] = (atr14 / c) * 100.0
        daily_clean["coil_prev"] = (atr5.shift(1) / atr20.shift(1).replace(0.0, np.nan)) <= 0.85
        daily_clean["high20_prev"] = h.shift(1).rolling(20, min_periods=20).max()
        daily_clean["high55_prev"] = h.shift(1).rolling(55, min_periods=55).max()
        daily_clean["low20_prev"] = l.shift(1).rolling(20, min_periods=20).min()
        daily_clean["high5_prev"] = h.shift(1).rolling(5, min_periods=5).max()
        daily_clean["prev_close"] = prev_c
        daily_clean["prev_high20_prev"] = daily_clean["high20_prev"].shift(1)
        daily_clean["prev_high55_prev"] = daily_clean["high55_prev"].shift(1)
        daily_clean["med_to_cr"] = daily_clean["to_cr"].rolling(20, min_periods=15).median()
        daily_clean["med_vol20_prev"] = v.shift(1).rolling(20, min_periods=15).median()
        daily_clean["vol_rvol"] = v / daily_clean["med_vol20_prev"].replace(0.0, np.nan)
        daily_clean["close_pos"] = np.where((h - l) > 0, (c - l) / (h - l), 0.5)
        daily_clean["rsi2"] = compute_wilder_rsi(c, 2)
        daily_clean["ret_126"] = ret_126
        daily_clean["mom_score"] = 0.5 * sh_126 + 0.5 * sh_252
        daily_clean["max_abs_ret20"] = ret1.abs().rolling(20, min_periods=15).max()
        daily_clean["gap_quarantined"] = gap_quarantine

        eq_raw[sym] = daily_clean
        eq_ind[sym] = meta["industry"]

    # Master trading calendar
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

    # Align key arrays to (n_days, n_syms) matrices for ultra-fast, bug-free daily simulation
    fields = [
        "open", "high", "low", "close", "ret1", "sma100", "sma200", "atr14", "atr14_pct",
        "coil_prev", "high20_prev", "high55_prev", "low20_prev", "high5_prev", "prev_close",
        "prev_high20_prev", "prev_high55_prev", "med_to_cr", "vol_rvol", "close_pos",
        "rsi2", "ret_126", "mom_score", "max_abs_ret20", "gap_quarantined",
    ]
    mats: dict[str, np.ndarray] = {}
    for f in fields:
        mat = np.full((n_days, n_syms), np.nan, dtype="float64")
        for j, sym in enumerate(syms):
            ser = eq_raw[sym][f].reindex(idx_master)
            mat[:, j] = ser.to_numpy(dtype="float64")
        mats[f] = mat

    # Forward-filled close solely for marking-to-market on rare single-day stock halts
    close_ffill = pd.DataFrame(mats["close"], index=idx_master, columns=syms).ffill().to_numpy(dtype="float64")
    mats["close_mtm"] = close_ffill

    # Build Equal-Weight NIFTY 200 Daily Return series (Survivorship-Bias Hurdle)
    with np.errstate(invalid="ignore"):
        ew_daily_ret = np.nanmean(mats["ret1"], axis=1)
    ew_daily_ret = np.where(np.isfinite(ew_daily_ret), ew_daily_ret, 0.0)
    ew_index = np.cumprod(1.0 + ew_daily_ret) * 100.0

    # Benchmark series & Regime Gate (NIFTYBEES > 200 DMA, fallback to EW Index > 200 DMA)
    if has_niftybees and bench_df is not None:
        b_aligned = bench_df.reindex(idx_master).ffill()
        bench_open = b_aligned["open"].to_numpy(dtype="float64")
        bench_close = b_aligned["close"].to_numpy(dtype="float64")
        bench_sma200 = pd.Series(bench_close).rolling(200, min_periods=200).mean().to_numpy(dtype="float64")
        regime_bull = np.isfinite(bench_sma200) & (bench_close > bench_sma200)
    else:
        bench_open = ew_index.copy()
        bench_close = ew_index.copy()
        bench_sma200 = pd.Series(ew_index).rolling(200, min_periods=200).mean().to_numpy(dtype="float64")
        regime_bull = np.isfinite(bench_sma200) & (ew_index > bench_sma200)

    return {
        "dates": master_dates,
        "syms": syms,
        "industries": [eq_ind[s] for s in syms],
        "mats": mats,
        "ew_daily_ret": ew_daily_ret,
        "bench_open": bench_open,
        "bench_close": bench_close,
        "regime_bull": regime_bull,
        "has_niftybees": has_niftybees,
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


def simulate_momentum_rotation(
    panel: dict,
    start_idx: int,
    capital_inr: float,
    slip_bps: float,
    max_slots: int,
    buffer_rank: int,
    max_per_ind: int = 2,
) -> dict:
    """Engine 1: Volatility-Adjusted 6M+12M Momentum Rotation (Monthly Rebalance, No-Trim Buffer, 200 DMA Regime)."""
    dates = panel["dates"]
    mats = panel["mats"]
    inds = panel["industries"]
    regime_bull = panel["regime_bull"]
    slip = slip_bps / 10000.0

    n_days = len(dates)
    open_m, close_m, mtm_m = mats["open"], mats["close"], mats["close_mtm"]
    sma100_m, mom_m, to_m = mats["sma100"], mats["mom_score"], mats["med_to_cr"]
    maxret_m, gapq_m = mats["max_abs_ret20"], mats["gap_quarantined"]

    cash = capital_inr
    positions: dict[int, dict] = {}
    pending_sells: set[int] = set()
    pending_rebal_buy = False
    pending_ranked_cands: list[int] = []

    equity_curve: list[float] = []
    invested_days = 0
    closed_trades: list[dict] = []
    total_explicit_charges = 0.0
    total_slip_cost = 0.0

    # Helper to compute month-end eligible ranking strictly from day t close
    def compute_ranking(t: int) -> tuple[list[int], dict[int, int]]:
        scores: list[tuple[float, int]] = []
        for j in range(len(inds)):
            c_val = close_m[t, j]
            s100 = sma100_m[t, j]
            ms = mom_m[t, j]
            to_v = to_m[t, j]
            mr = maxret_m[t, j]
            gq = gapq_m[t, j]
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
                scores.append((ms, j))
        scores.sort(key=lambda x: x[0], reverse=True)
        ranked = [j for _, j in scores]
        rank_map = {j: r + 1 for r, j in enumerate(ranked)}
        return ranked, rank_map

    # Trigger initial allocation at start_idx - 1 close -> start_idx open
    if start_idx > 0 and regime_bull[start_idx - 1]:
        ranked0, _ = compute_ranking(start_idx - 1)
        pending_ranked_cands = ranked0
        pending_rebal_buy = True

    for t in range(start_idx, n_days):
        # 1. Execute scheduled sells at Day t Open
        for j in list(pending_sells):
            if j not in positions:
                pending_sells.discard(j)
                continue
            op = open_m[t, j]
            if not (math.isfinite(op) and op > 0):
                continue  # Defer to next traded day if halted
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
            vacant = max_slots - len(positions)
            if vacant > 0 and cash > 1000.0:
                ind_counts: dict[str, int] = {}
                for pj in positions:
                    ind = inds[pj]
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

                to_buy: list[int] = []
                for j in pending_ranked_cands:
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
                    to_buy.append(j)
                    ind_counts[ind] = ind_counts.get(ind, 0) + 1

                rem_slots = len(to_buy)
                for j in to_buy:
                    op = open_m[t, j]
                    alloc = cash / rem_slots
                    qty, fill, spent, chg = buy_shares_exact(cash, alloc, op, slip)
                    rem_slots -= 1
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

        # 3. Mark-to-market end-of-day equity
        pos_val = 0.0
        for j, pos in positions.items():
            px = close_m[t, j] if math.isfinite(close_m[t, j]) else mtm_m[t, j]
            if math.isfinite(px):
                pos_val += pos["qty"] * px
        equity_curve.append(cash + pos_val)
        if positions:
            invested_days += 1

        # 4. Month-end signal check (last trading day of month -> execute on next trading day open)
        if t + 1 < n_days and dates[t].month != dates[t + 1].month:
            if not regime_bull[t]:
                for j in positions:
                    pending_sells.add(j)
                pending_rebal_buy = False
            else:
                ranked, rank_map = compute_ranking(t)
                for j in positions:
                    rk = rank_map.get(j, 9999)
                    c_val = close_m[t, j]
                    s100 = sma100_m[t, j]
                    if rk > buffer_rank or not (math.isfinite(c_val) and math.isfinite(s100) and c_val > s100):
                        pending_sells.add(j)
                pending_ranked_cands = ranked
                pending_rebal_buy = True

    return {
        "dates": dates[start_idx:],
        "equity": np.array(equity_curve, dtype="float64"),
        "trades": closed_trades,
        "time_in_mkt": (invested_days / max(1, len(equity_curve))) * 100.0,
        "explicit_charges": total_explicit_charges,
        "slip_cost": total_slip_cost,
    }


def simulate_event_swing_engine(
    panel: dict,
    start_idx: int,
    capital_inr: float,
    slip_bps: float,
    mode: str,                 # "COIL20D", "DONCHIAN55", "RSI2_MR"
    max_slots: int = 5,
    max_per_ind: int = 2,
) -> dict:
    """Engines 2A, 2B, and 3: Strict EOD signal -> Next-Day Open execution with exact 2026 CNC costs."""
    dates = panel["dates"]
    mats = panel["mats"]
    inds = panel["industries"]
    regime_bull = panel["regime_bull"]
    slip = slip_bps / 10000.0

    n_days = len(dates)
    open_m, close_m, mtm_m = mats["open"], mats["close"], mats["close_mtm"]
    sma100_m, sma200_m = mats["sma100"], mats["sma200"]
    atr14_m, atr14_pct_m = mats["atr14"], mats["atr14_pct"]
    coil_m = mats["coil_prev"]
    h20_m, ph20_m = mats["high20_prev"], mats["prev_high20_prev"]
    h55_m, ph55_m = mats["high55_prev"], mats["prev_high55_prev"]
    l20_m, h5_m = mats["low20_prev"], mats["high5_prev"]
    prev_c_m = mats["prev_close"]
    to_m, rvol_m, cpos_m = mats["med_to_cr"], mats["vol_rvol"], mats["close_pos"]
    rsi2_m, ret126_m, gapq_m = mats["rsi2"], mats["ret_126"], mats["gap_quarantined"]

    cash = capital_inr
    positions: dict[int, dict] = {}
    pending_sells: set[int] = set()
    pending_buys: list[tuple[int, float]] = []  # (sym_idx, entry_atr)

    equity_curve: list[float] = []
    invested_days = 0
    closed_trades: list[dict] = []
    total_explicit_charges = 0.0
    total_slip_cost = 0.0

    for t in range(start_idx, n_days):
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

        # 2. Execute pending buys at Day t Open
        if pending_buys:
            cur_eq = cash + sum(
                p["qty"] * (open_m[t, pj] if math.isfinite(open_m[t, pj]) else mtm_m[t, pj])
                for pj, p in positions.items()
            )
            slot_cap = cur_eq / max_slots
            ind_counts: dict[str, int] = {}
            for pj in positions:
                ind = inds[pj]
                ind_counts[ind] = ind_counts.get(ind, 0) + 1

            for j, sig_atr in pending_buys:
                if len(positions) >= max_slots or cash < 2000.0:
                    break
                if j in positions:
                    continue
                op = open_m[t, j]
                if not (math.isfinite(op) and op > 0):
                    continue
                ind = inds[j]
                if ind != "Unknown" and ind_counts.get(ind, 0) >= max_per_ind:
                    continue

                vacant_now = max_slots - len(positions)
                alloc = min(slot_cap, cash / max(1, vacant_now))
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

        # 3. Mark-to-market EOD equity
        pos_val = 0.0
        for j, pos in positions.items():
            px = close_m[t, j] if math.isfinite(close_m[t, j]) else mtm_m[t, j]
            if math.isfinite(px):
                pos_val += pos["qty"] * px
                if px > pos["highest_close"]:
                    pos["highest_close"] = px
        equity_curve.append(cash + pos_val)
        if positions:
            invested_days += 1

        if t + 1 >= n_days:
            break

        # 4. EOD Exit Checks (strictly at Day t Close -> execute Day t+1 Open)
        for j, pos in positions.items():
            if j in pending_sells:
                continue
            c_val = close_m[t, j]
            if not math.isfinite(c_val):
                continue
            atr_t = atr14_m[t, j]
            init_stop = pos["entry_price"] - 2.5 * pos["entry_atr"]

            if mode == "COIL20D":
                trail_stop = pos["highest_close"] - (3.0 * atr_t if math.isfinite(atr_t) else 3.0 * pos["entry_atr"])
                if c_val < max(init_stop, trail_stop):
                    pending_sells.add(j)
            elif mode == "DONCHIAN55":
                l20 = l20_m[t, j]
                if (math.isfinite(l20) and c_val < l20) or (c_val < init_stop):
                    pending_sells.add(j)
            elif mode == "RSI2_MR":
                h5 = h5_m[t, j]
                hold_d = t - pos["entry_idx"]
                if (math.isfinite(h5) and c_val > h5) or (hold_d >= 10) or (c_val < init_stop):
                    pending_sells.add(j)

        # 5. EOD Entry Signals (strictly when market regime is bullish and slots will be available)
        projected_open = len(positions) - len(pending_sells)
        if regime_bull[t] and projected_open < max_slots:
            scored: list[tuple[float, int, float]] = []
            for j in range(len(inds)):
                if j in positions:
                    continue
                c_val = close_m[t, j]
                pc = prev_c_m[t, j]
                to_v = to_m[t, j]
                atr_t = atr14_m[t, j]
                gq = gapq_m[t, j]
                if not (
                    math.isfinite(c_val)
                    and math.isfinite(pc)
                    and math.isfinite(to_v)
                    and math.isfinite(atr_t)
                    and atr_t > 0
                    and to_v >= MIN_DAILY_TURNOVER_CR
                    and not (math.isfinite(gq) and gq > 0)
                ):
                    continue

                if mode == "COIL20D":
                    s100 = sma100_m[t, j]
                    h20, ph20 = h20_m[t, j], ph20_m[t, j]
                    rv, cp, cl = rvol_m[t, j], cpos_m[t, j], coil_m[t, j]
                    if (
                        math.isfinite(s100)
                        and math.isfinite(h20)
                        and math.isfinite(ph20)
                        and math.isfinite(rv)
                        and math.isfinite(cp)
                        and math.isfinite(cl)
                        and cl > 0.5
                        and c_val > s100
                        and c_val > h20
                        and pc <= ph20
                        and rv >= 1.5
                        and cp >= 0.60
                    ):
                        scored.append((rv, j, atr_t))

                elif mode == "DONCHIAN55":
                    s100 = sma100_m[t, j]
                    h55, ph55 = h55_m[t, j], ph55_m[t, j]
                    r126 = ret126_m[t, j]
                    if (
                        math.isfinite(s100)
                        and math.isfinite(h55)
                        and math.isfinite(ph55)
                        and math.isfinite(r126)
                        and c_val > s100
                        and c_val > h55
                        and pc <= ph55
                    ):
                        scored.append((r126, j, atr_t))

                elif mode == "RSI2_MR":
                    s200 = sma200_m[t, j]
                    r2 = rsi2_m[t, j]
                    apct = atr14_pct_m[t, j]
                    if (
                        math.isfinite(s200)
                        and math.isfinite(r2)
                        and math.isfinite(apct)
                        and c_val > s200
                        and apct >= 2.0
                        and r2 < 10.0
                        and c_val < pc
                    ):
                        scored.append((-r2, j, atr_t))  # Most oversold RSI(2) first

            scored.sort(key=lambda x: x[0], reverse=True)
            pending_buys = [(j, atr_t) for _, j, atr_t in scored[: max_slots * 2]]

    return {
        "dates": dates[start_idx:],
        "equity": np.array(equity_curve, dtype="float64"),
        "trades": closed_trades,
        "time_in_mkt": (invested_days / max(1, len(equity_curve))) * 100.0,
        "explicit_charges": total_explicit_charges,
        "slip_cost": total_slip_cost,
    }


def simulate_niftybees_bh(panel: dict, start_idx: int, capital_inr: float, slip_bps: float) -> dict:
    """Benchmark 1: Buy & Hold NIFTYBEES from start_idx open."""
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
        "time_in_mkt": 100.0,
        "explicit_charges": chg,
        "slip_cost": qty * (fill - float(b_open[0])),
    }


def simulate_ew_nifty200_bh(panel: dict, start_idx: int, capital_inr: float) -> dict:
    """Benchmark 2: Zero-Cost Equal-Weight NIFTY 200 Bundle Index (Exact Survivorship-Bias Hurdle)."""
    dates = panel["dates"][start_idx:]
    ew_ret = panel["ew_daily_ret"][start_idx:].copy()
    eq = capital_inr * np.cumprod(1.0 + ew_ret)
    return {
        "dates": dates,
        "equity": eq,
        "trades": [],
        "time_in_mkt": 100.0,
        "explicit_charges": 0.0,
        "slip_cost": 0.0,
    }


def blend_equity_curves(dates: list[date], curves: list[tuple[np.ndarray, float]], capital_inr: float) -> dict:
    """Blends sleeve equity curves using static initial capital weights (zero artificial daily rebalancing)."""
    total_eq = np.zeros_like(curves[0][0], dtype="float64")
    for eq, w in curves:
        total_eq += (eq / eq[0]) * (capital_inr * w)
    return {
        "dates": dates,
        "equity": total_eq,
        "trades": [],
        "time_in_mkt": float("nan"),
        "explicit_charges": 0.0,
        "slip_cost": 0.0,
    }


def compute_curve_metrics(dates: list[date], eq: np.ndarray) -> dict:
    if len(eq) < 2 or eq[0] <= 0:
        return {"cagr": 0.0, "tot_ret": 0.0, "max_dd": 0.0, "calmar": 0.0, "sharpe": 0.0, "ann_vol": 0.0}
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
    ann_vol = std * math.sqrt(252.0) * 100.0
    sharpe = (float(np.mean(rets)) / std * math.sqrt(252.0)) if std > 1e-12 else 0.0
    return {
        "cagr": cagr,
        "tot_ret": tot_ret,
        "max_dd": max_dd,
        "calmar": calmar,
        "sharpe": sharpe,
        "ann_vol": ann_vol,
    }


def compute_yearly_returns(dates: list[date], eq: np.ndarray) -> dict[int, float]:
    s = pd.Series(eq, index=pd.to_datetime(dates))
    years = sorted(s.index.year.unique().tolist())
    out: dict[int, float] = {}
    prev_end_val = float(s.iloc[0])
    for yr in years:
        sub = s[s.index.year == yr]
        if sub.empty:
            continue
        end_val = float(sub.iloc[-1])
        out[yr] = (end_val / prev_end_val - 1.0) * 100.0
        prev_end_val = end_val
    return out


def summarize_trades(trades: list[dict]) -> tuple[int, float, float]:
    if not trades:
        return 0, 0.0, 0.0
    n = len(trades)
    win = sum(1 for tr in trades if tr["net_pnl"] > 0) / n * 100.0
    avg_hold = sum(tr["hold_days"] for tr in trades) / n
    return n, win, avg_hold


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Engine Daily CNC Quant Showdown (5Y NIFTY 200)")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results/daily_quant_showdown")
    parser.add_argument("--capital-inr", type=float, default=100000.0)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    parser.add_argument("--stress-bps", type=float, default=20.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pass 1: Resampling 5m Parquets to Daily OHLCV & computing causal factors from {data_dir}...")
    panel = build_daily_panel(data_dir)
    dates = panel["dates"]
    if len(dates) <= WARMUP_DAYS + 30:
        raise RuntimeError(f"Insufficient trading days ({len(dates)}) for {WARMUP_DAYS}-day warm-up.")

    start_idx = WARMUP_DAYS
    eval_dates = dates[start_idx:]
    print(
        f"Pass 2: Simulating 5 strategies + 2 benchmarks over {eval_dates[0]} -> {eval_dates[-1]} "
        f"({len(eval_dates)} trading days, {len(panel['syms'])} equities)..."
    )

    def run_all(slip: float) -> dict[str, dict]:
        res = {
            "BM1_NIFTYBEES_BH": simulate_niftybees_bh(panel, start_idx, args.capital_inr, slip),
            "BM2_EW_NIFTY200_BH": simulate_ew_nifty200_bh(panel, start_idx, args.capital_inr),
            "E1A_MOM_ROT_5SLOT": simulate_momentum_rotation(
                panel, start_idx, args.capital_inr, slip, max_slots=5, buffer_rank=12, max_per_ind=2
            ),
            "E1B_MOM_ROT_10SLOT": simulate_momentum_rotation(
                panel, start_idx, args.capital_inr, slip, max_slots=10, buffer_rank=20, max_per_ind=2
            ),
            "E2A_COIL20D_TREND": simulate_event_swing_engine(
                panel, start_idx, args.capital_inr, slip, mode="COIL20D", max_slots=5, max_per_ind=2
            ),
            "E2B_BREAKOUT55_TREND": simulate_event_swing_engine(
                panel, start_idx, args.capital_inr, slip, mode="DONCHIAN55", max_slots=5, max_per_ind=2
            ),
            "E3_RSI2_PULLBACK_MR": simulate_event_swing_engine(
                panel, start_idx, args.capital_inr, slip, mode="RSI2_MR", max_slots=5, max_per_ind=1
            ),
        }
        return res

    base_res = run_all(args.slippage_bps)
    stress_res = run_all(args.stress_bps)

    # Multi-Engine Portfolio Blends (Static Capital Sleeves, Net of Base Costs)
    blend_res = {
        "BLEND_50_E1A_50_E2A": blend_equity_curves(
            eval_dates, [(base_res["E1A_MOM_ROT_5SLOT"]["equity"], 0.50), (base_res["E2A_COIL20D_TREND"]["equity"], 0.50)],
            args.capital_inr,
        ),
        "BLEND_50_E1A_50_E2B": blend_equity_curves(
            eval_dates, [(base_res["E1A_MOM_ROT_5SLOT"]["equity"], 0.50), (base_res["E2B_BREAKOUT55_TREND"]["equity"], 0.50)],
            args.capital_inr,
        ),
        "BLEND_40E1A_40E2A_20E3": blend_equity_curves(
            eval_dates,
            [
                (base_res["E1A_MOM_ROT_5SLOT"]["equity"], 0.40),
                (base_res["E2A_COIL20D_TREND"]["equity"], 0.40),
                (base_res["E3_RSI2_PULLBACK_MR"]["equity"], 0.20),
            ],
            args.capital_inr,
        ),
    }

    # Save daily equity curves CSV
    eq_df = pd.DataFrame({"date": eval_dates})
    for k, v in {**base_res, **blend_res}.items():
        eq_df[k] = np.round(v["equity"], 2)
    eq_df.to_csv(out_dir / "daily_equity_curves.csv", index=False)

    # Metrics assembly
    is_mask = np.array([d <= IS_END_DATE for d in eval_dates])
    oos_mask = np.array([d >= OOS_START_DATE for d in eval_dates])
    is_dates = [d for d, m in zip(eval_dates, is_mask) if m]
    oos_dates = [d for d, m in zip(eval_dates, oos_mask) if m]

    bm1_cagr = compute_curve_metrics(eval_dates, base_res["BM1_NIFTYBEES_BH"]["equity"])["cagr"]
    bm2_cagr = compute_curve_metrics(eval_dates, base_res["BM2_EW_NIFTY200_BH"]["equity"])["cagr"]

    ordered_keys = list(base_res.keys())
    summary_rows: list[dict] = []
    isoos_rows: list[dict] = []
    yearly_map: dict[str, dict[int, float]] = {}

    for k in ordered_keys:
        r = base_res[k]
        sr = stress_res[k]
        m = compute_curve_metrics(eval_dates, r["equity"])
        sm = compute_curve_metrics(eval_dates, sr["equity"])
        m_is = compute_curve_metrics(is_dates, r["equity"][is_mask]) if len(is_dates) > 5 else m
        m_oos = compute_curve_metrics(oos_dates, r["equity"][oos_mask]) if len(oos_dates) > 5 else m
        n_tr, win_pct, avg_hold = summarize_trades(r["trades"])
        tot_cost = r["explicit_charges"] + r["slip_cost"]

        summary_rows.append(
            {
                "engine": k,
                "cagr": round(m["cagr"], 2),
                "stress_cagr": round(sm["cagr"], 2),
                "tot_ret": round(m["tot_ret"], 1),
                "max_dd": round(m["max_dd"], 1),
                "calmar": round(m["calmar"], 2) if math.isfinite(m["calmar"]) else 99.0,
                "sharpe": round(m["sharpe"], 2),
                "mkt_pct": round(r["time_in_mkt"], 1),
                "trades": n_tr,
                "win_pct": round(win_pct, 1),
                "avg_hold": round(avg_hold, 1),
                "costs_inr": round(tot_cost, 0),
                "costs_pct": round(tot_cost / args.capital_inr * 100.0, 1),
            }
        )
        isoos_rows.append(
            {
                "engine": k,
                "is_cagr": m_is["cagr"],
                "is_dd": m_is["max_dd"],
                "oos_cagr": m_oos["cagr"],
                "oos_dd": m_oos["max_dd"],
                "alpha_bm1": m["cagr"] - bm1_cagr,
                "alpha_bm2": m["cagr"] - bm2_cagr,
            }
        )
        yearly_map[k] = compute_yearly_returns(eval_dates, r["equity"])

    for k, r in blend_res.items():
        yearly_map[k] = compute_yearly_returns(eval_dates, r["equity"])

    pd.DataFrame(summary_rows).to_csv(out_dir / "daily_quant_summary.csv", index=False)

    # Correlation Matrix on Daily Returns
    corr_keys = ["BM1_NIFTYBEES_BH", "E1A_MOM_ROT_5SLOT", "E2A_COIL20D_TREND", "E2B_BREAKOUT55_TREND", "E3_RSI2_PULLBACK_MR"]
    ret_df = pd.DataFrame({k: pd.Series(base_res[k]["equity"]).pct_change() for k in corr_keys}).dropna()
    corr_mat = ret_df.corr()

    all_years = sorted({yr for ym in yearly_map.values() for yr in ym.keys()})
    elapsed = time.monotonic() - t0

    md = [
        f"# 3-Engine Daily Quant Showdown — NIFTY 200 Cash Delivery ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        f"- **Eval Window (Post-252D Warm-Up):** `{eval_dates[0]}` → `{eval_dates[-1]}` ({len(eval_dates):,} trading days, {len(panel['syms'])} equities) | Regime Gate: `{'NIFTYBEES' if panel['has_niftybees'] else 'EW Index'} > 200 DMA`",
        f"- **Execution & 2026 CNC Costs:** Strictly EOD signal → Next-Day Open fill | Initial Capital: `₹{args.capital_inr:,.0f}` | 2026 Angel One (`0.1% min ₹5 max ₹20` brok + `₹20+GST` DP sell) + NSE Delivery (`0.1%` both-sides STT, `0.015%` buy stamp, txn, SEBI, `18%` GST) + `{args.slippage_bps:.0f} bps/side` baseline (`{args.stress_bps:.0f} bps/side` stress) | Idle Cash: `0%` | Runtime: `{elapsed:.1f}s`\n",
        "## 1. Full-Period Performance vs. Benchmarks (Net of All 2026 CNC Costs)",
        f"| Engine / Benchmark | **CAGR%** | Stress CAGR ({args.stress_bps:.0f}bp) | Total Ret% | **Max DD%** | **Calmar** | **Sharpe** | Mkt% | Trades | Win% | Avg Hold | Costs (₹ / %Cap) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['engine']}` | **{r['cagr']:+.2f}%** | {r['stress_cagr']:+.2f}% | {r['tot_ret']:+.1f}% | "
            f"**{r['max_dd']:.1f}%** | **{r['calmar']:.2f}** | **{r['sharpe']:.2f}** | {r['mkt_pct']:.0f}% | "
            f"{r['trades']} | {r['win_pct']:.1f}% | {r['avg_hold']:.1f}d | ₹{r['costs_inr']:,.0f} ({r['costs_pct']:.1f}%) |"
        )

    md.extend(
        [
            "\n## 2. In-Sample vs. Out-of-Sample & True Alpha (Survivorship-Bias Audit)",
            "| Engine / Benchmark | IS CAGR (<=24) | IS Max DD | **OOS CAGR (25–26)** | **OOS Max DD** | Alpha vs NIFTYBEES | **Alpha vs EW-200 Hurdle** |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in isoos_rows:
        md.append(
            f"| `{r['engine']}` | {r['is_cagr']:+.1f}% | {r['is_dd']:.1f}% | **{r['oos_cagr']:+.1f}%** | "
            f"**{r['oos_dd']:.1f}%** | {r['alpha_bm1']:+.1f}% | **{r['alpha_bm2']:+.1f}%** |"
        )

    yr_hdr = " | ".join(str(y) for y in all_years)
    yr_sep = " | ".join("---:" for _ in all_years)
    md.extend(
        [
            "\n## 3. Calendar Year-by-Year Net Returns (%)",
            f"| Engine / Blend | {yr_hdr} |",
            f"| :--- | {yr_sep} |",
        ]
    )
    for k in ordered_keys + list(blend_res.keys()):
        vals = " | ".join(f"{yearly_map[k].get(y, 0.0):+.1f}%" for y in all_years)
        md.append(f"| `{k}` | {vals} |")

    md.extend(
        [
            "\n## 4. Multi-Engine Portfolio Blends & Daily Return Correlations",
            "| Portfolio Blend | **CAGR%** | Total Ret% | **Max DD%** | **Calmar** | **Sharpe** | OOS CAGR (25–26) | OOS Max DD |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, r in blend_res.items():
        m = compute_curve_metrics(eval_dates, r["equity"])
        m_oos = compute_curve_metrics(oos_dates, r["equity"][oos_mask]) if len(oos_dates) > 5 else m
        md.append(
            f"| `{k}` | **{m['cagr']:+.2f}%** | {m['tot_ret']:+.1f}% | **{m['max_dd']:.1f}%** | "
            f"**{m['calmar']:.2f}** | **{m['sharpe']:.2f}** | {m_oos['cagr']:+.1f}% | {m_oos['max_dd']:.1f}% |"
        )

    short_names = {"BM1_NIFTYBEES_BH": "NIFTY", "E1A_MOM_ROT_5SLOT": "E1A_MOM", "E2A_COIL20D_TREND": "E2A_COIL", "E2B_BREAKOUT55_TREND": "E2B_55D", "E3_RSI2_PULLBACK_MR": "E3_RSI2"}
    md.append("\n**Daily Return Correlation Matrix:**")
    md.append("| Engine | " + " | ".join(short_names[k] for k in corr_keys) + " |")
    md.append("| :--- | " + " | ".join("---:" for _ in corr_keys) + " |")
    for k1 in corr_keys:
        row_c = " | ".join(f"{corr_mat.loc[k1, k2]:.2f}" for k2 in corr_keys)
        md.append(f"| `{short_names[k1]}` | {row_c} |")

    md.extend(
        [
            "\n## 5. Data Hygiene Audit (Splits Adjusted & Large Overnight Gaps Kept)",
            f"- **Auto-adjusted >=45% splits/bonuses:** `{len(panel['splits_applied'])}` events",
            f"- **Unadjusted >=20% overnight gaps retained (not erased):** `{len(panel['large_gaps_kept'])}` events",
        ]
    )
    if panel["splits_applied"]:
        sample_sp = ", ".join(
            f"{x['symbol']} ({x['date']}, ratio={x['raw_ratio']}→{x['factor']})"
            for x in panel["splits_applied"][:15]
        )
        md.append(f"- **Splits Log (up to 15):** {sample_sp}")
    if panel["large_gaps_kept"]:
        top_gaps = sorted(panel["large_gaps_kept"], key=lambda x: abs(x["gap_pct"]), reverse=True)[:12]
        sample_gp = ", ".join(
            f"{x['symbol']} ({x['date']}, {x['gap_pct']:+.1f}%)"
            for x in top_gaps
        )
        md.append(f"- **Largest Kept Gaps (up to 12):** {sample_gp}")

    report = "\n".join(md) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(report)

    eng_rows = [r for r in summary_rows if not r["engine"].startswith("BM")]
    best = max(eng_rows, key=lambda x: (x["calmar"], x["cagr"]))
    tg_msg = (
        f"📈 <b>3-Engine Daily Quant Showdown Done</b>\n"
        f"Benchmarks: NIFTYBEES <b>{bm1_cagr:+.1f}%</b> | EW-200 Hurdle <b>{bm2_cagr:+.1f}%</b>\n"
        f"Top Engine: <code>{html.escape(best['engine'])}</code>\n"
        f"CAGR=<b>{best['cagr']:+.1f}%</b> | Max DD=<b>{best['max_dd']:.1f}%</b> | "
        f"Calmar=<b>{best['calmar']:.2f}</b> | Sharpe=<b>{best['sharpe']:.2f}</b>\n"
        f"<i>Full 5-table audit + yearly returns in GitHub Actions Summary.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>Daily Quant Showdown Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
