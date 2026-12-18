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

# Data Hygiene & Portfolio Caps
CA_JUMP_PCT = 15.0             # Tightened from 25% to catch unadjusted 1:5 / 1:4 bonuses & demergers
INTERIOR_GAP_DAYS = 15
QUARANTINE_SESSIONS = 20
MAX_OVERNIGHT_GAP_PCT = 12.0
MIN_DAILY_TURNOVER_CR = 25.0
MAX_TRADES_PER_DAY = 2
DAILY_LOSS_STOP_R = -1.95
EXIT_HHMM = 1510
ATR_BUFFER_MULT = 0.20
MAX_ADVERSE_OPEN_GAP_PCT = 0.0015
MIN_ACTUAL_RISK_RATIO = 0.85   # Prevents margin-cap / share-rounding R distortion
IS_END_DATE = date(2024, 12, 31)
OOS_START_DATE = date(2025, 1, 1)


@dataclass(frozen=True)
class RadarSpec:
    name: str
    trigger: str               # "BOX60" or "SESS_HILO"
    start_hhmm: int
    end_hhmm: int
    min_bar_rvol: float
    min_bar_to_cr: float
    min_sl_pct: float
    max_sl_pct: float
    max_fric_r: float
    use_trail: bool


def compute_nse_angel_charges(buy_val: float, sell_val: float) -> float:
    """2026 NSE Cash Intraday (MIS) + Angel One statutory & brokerage schedule."""
    turnover = buy_val + sell_val
    brok_buy = min(20.0, max(5.0, 0.001 * buy_val))
    brok_sell = min(20.0, max(5.0, 0.001 * sell_val))
    brokerage = brok_buy + brok_sell

    stt = 0.00025 * sell_val           # 0.025% sell-side only (equity intraday unchanged post-Apr 2026)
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


def read_regular_session_parquet(pq_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(pq_path, columns=["datetime", "open", "high", "low", "close", "volume"])
    if df.empty:
        return df
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    dt = dt.dt.tz_localize(IST) if dt.dt.tz is None else dt.dt.tz_convert(IST)
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"]).sort_values("datetime")
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    hhmm = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
    df = df[(hhmm >= 915) & (hhmm <= 1530)].reset_index(drop=True)
    return df


def hhmm_to_mins(t_hhmm: int) -> int:
    return (t_hhmm // 100) * 60 + (t_hhmm % 100)


def time_window_label(entry_t: int) -> str:
    if entry_t < 1130:
        return "MORNING (09:30-11:30)"
    if entry_t < 1330:
        return "MIDDAY (11:30-13:30)"
    return "AFTERNOON (13:30-14:30)"


def compute_net_r(
    side: str,
    raw_entry: float,
    raw_exit: float,
    qty: int,
    slip_frac: float,
    actual_risk: float,
) -> tuple[float, float, float]:
    fill_entry = raw_entry * (1.0 + slip_frac) if side == "LONG" else raw_entry * (1.0 - slip_frac)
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
    return raw_pnl / actual_risk, net_pnl / actual_risk, (raw_pnl - net_pnl) / actual_risk


def simulate_event_path(
    d_val: date,
    sym: str,
    industry: str,
    side: str,
    sig_c: float,
    sl_price: float,
    tod_bar_rvol: float,
    entry_idx: int,
    hhmm: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr5: np.ndarray,
    spec: RadarSpec,
    risk_inr: float,
    capital_inr: float,
    base_slip: float,
    stress_slip: float,
) -> dict | None:
    """Strictly causal next-bar open fill, pre-trade cost gate, and intrabar path simulation."""
    entry_t = int(hhmm[entry_idx])
    bo = float(o[entry_idx])
    bh = float(h[entry_idx])
    bl = float(l[entry_idx])
    if bh <= bl or bo <= 0:
        return None

    adv_gap = ((bo - sig_c) / sig_c) if side == "LONG" else ((sig_c - bo) / sig_c)
    if adv_gap > MAX_ADVERSE_OPEN_GAP_PCT:
        return None

    open_sl = (bo - sl_price) if side == "LONG" else (sl_price - bo)
    if open_sl <= 0:
        return None
    open_sl_pct = open_sl / bo
    if open_sl_pct < spec.min_sl_pct or open_sl_pct > spec.max_sl_pct:
        return None

    qty = min(int(risk_inr // open_sl), int((capital_inr * 2.5) // bo))
    actual_risk = qty * open_sl
    if qty < 1 or actual_risk < MIN_ACTUAL_RISK_RATIO * risk_inr:
        return None

    # Pre-trade Cost-to-Risk Gate (evaluated strictly at entry open before accepting trade)
    est_val = qty * bo
    est_fric = compute_nse_angel_charges(est_val, est_val) + 2.0 * base_slip * est_val
    if (est_fric / actual_risk) > spec.max_fric_r:
        return None

    curr_sl = sl_price
    trail_active = False
    raw_exit = None
    exit_t = None
    reason = None

    for k in range(entry_idx, len(hhmm)):
        kt = int(hhmm[k])
        ko, kh, kl, kc = float(o[k]), float(h[k]), float(l[k]), float(c[k])
        is_entry_bar = k == entry_idx

        if kt >= EXIT_HHMM:
            raw_exit, exit_t, reason = ko, kt, "TIME_1510"
            break
        if side == "LONG" and kl <= curr_sl:
            raw_exit = curr_sl if is_entry_bar else min(ko, curr_sl)
            exit_t = kt
            reason = "TRAIL_SL" if trail_active else "SL"
            break
        if side == "SHORT" and kh >= curr_sl:
            raw_exit = curr_sl if is_entry_bar else max(ko, curr_sl)
            exit_t = kt
            reason = "TRAIL_SL" if trail_active else "SL"
            break

        # Causal post-close trailing stop update (enforced only from bar k+1 onward)
        if spec.use_trail:
            atr_k = float(atr5[k])
            if math.isfinite(atr_k) and atr_k > 0:
                if side == "LONG":
                    if (kc - bo) >= 1.5 * open_sl:
                        trail_active = True
                    if trail_active:
                        w0 = max(entry_idx, k - 11)
                        cand_sl = float(np.min(l[w0 : k + 1])) - 0.10 * atr_k
                        if cand_sl > curr_sl:
                            curr_sl = cand_sl
                else:
                    if (bo - kc) >= 1.5 * open_sl:
                        trail_active = True
                    if trail_active:
                        w0 = max(entry_idx, k - 11)
                        cand_sl = float(np.max(h[w0 : k + 1])) + 0.10 * atr_k
                        if cand_sl < curr_sl:
                            curr_sl = cand_sl

    if raw_exit is None:
        valid_idx = np.where(hhmm <= EXIT_HHMM)[0]
        li = int(valid_idx[-1]) if len(valid_idx) > 0 else len(hhmm) - 1
        raw_exit = float(c[li])
        exit_t = int(hhmm[li])
        reason = "TIME_1510"

    raw_r, net_r, fric_r = compute_net_r(side, bo, raw_exit, qty, base_slip, actual_risk)
    _, stress_net_r, _ = compute_net_r(side, bo, raw_exit, qty, stress_slip, actual_risk)

    return {
        "date": d_val,
        "symbol": sym,
        "industry": industry,
        "side": side,
        "entry_t": entry_t,
        "exit_t": exit_t,
        "window": time_window_label(entry_t),
        "rvol": tod_bar_rvol,
        "sl_pct": open_sl_pct * 100.0,
        "exit_reason": reason,
        "raw_r": raw_r,
        "net_r": net_r,
        "stress_net_r": stress_net_r,
        "fric_r": fric_r,
    }


def scan_universe_events(
    data_dir: Path,
    specs: list[RadarSpec],
    risk_inr: float,
    capital_inr: float,
    slippage_bps: float,
    stress_bps: float,
) -> tuple[dict[str, list[dict]], dict]:
    """Pass 1: Per-symbol continuous all-day present-tense radar (zero ADR, strictly causal TOD_BAR_RVOL)."""
    meta_map, parquets = load_manifest_metadata(data_dir)
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    base_slip = slippage_bps / 10000.0
    stress_slip = stress_bps / 10000.0
    events_by_spec: dict[str, list[dict]] = {sp.name: [] for sp in specs}

    equity_count = 0
    quarantined_total = 0
    all_dates: set[date] = set()

    for pq_path in parquets:
        sym = pq_path.stem.upper()
        meta = meta_map[sym]
        if meta["is_benchmark"]:
            continue

        df = read_regular_session_parquet(pq_path)
        if df.empty:
            continue

        d_col = df["datetime"].dt.date
        hhmm_col = df["datetime"].dt.hour * 100 + df["datetime"].dt.minute
        o_arr = df["open"].to_numpy(dtype="float64")
        h_arr = df["high"].to_numpy(dtype="float64")
        l_arr = df["low"].to_numpy(dtype="float64")
        c_arr = df["close"].to_numpy(dtype="float64")
        v_arr = df["volume"].to_numpy(dtype="float64")
        hlc3_arr = (h_arr + l_arr + c_arr) / 3.0
        to_cr_arr = (hlc3_arr * v_arr) / 1e7

        # Continuous 5m ATR(14) purely for micro-buffer on structural stop
        prev_c = np.empty_like(c_arr)
        prev_c[0] = c_arr[0]
        prev_c[1:] = c_arr[:-1]
        tr5 = np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - prev_c), np.abs(l_arr - prev_c)))
        atr5_arr = pd.Series(tr5).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy()

        # Layer 0 EOD Hygiene (Liquidity + CA/Gap Quarantine only — zero ADR/ATR stock filtering)
        work = pd.DataFrame(
            {
                "d": d_col,
                "hhmm": hhmm_col,
                "open": o_arr,
                "close": c_arr,
                "volume": v_arr,
                "to_cr": to_cr_arr,
            }
        )
        daily = work.groupby("d", sort=True).agg(
            day_open=("open", "first"),
            day_close=("close", "last"),
            day_to_cr=("to_cr", "sum"),
        )
        if len(daily) < 25:
            continue

        equity_count += 1
        all_dates.update(daily.index.tolist())

        daily["prev_close"] = daily["day_close"].shift(1)
        daily["med_daily_to_cr"] = daily["day_to_cr"].shift(1).rolling(20, min_periods=15).median()
        dates_ser = pd.Series(pd.to_datetime(daily.index), index=daily.index)
        cal_gap_days = dates_ser.diff().dt.days.fillna(0)
        overnight_gap_pct = ((daily["day_open"] - daily["prev_close"]) / daily["prev_close"]).abs() * 100.0
        ca_event = (
            (overnight_gap_pct >= CA_JUMP_PCT)
            | (cal_gap_days > INTERIOR_GAP_DAYS)
            | daily.index.isin(meta["ca_dates"])
        )
        quarantined = ca_event.astype(int).rolling(QUARANTINE_SESSIONS + 1, min_periods=1).max() > 0
        quarantined_total += int(quarantined.sum())

        eligible_dates = set(
            daily[
                (~quarantined)
                & (daily["med_daily_to_cr"] >= MIN_DAILY_TURNOVER_CR)
                & (overnight_gap_pct <= MAX_OVERNIGHT_GAP_PCT)
            ].index.tolist()
        )
        if not eligible_dates:
            continue

        # Strictly causal Time-of-Day Single-Bar RVOL (5m bar vol at minute t / prior 15-day median at minute t)
        piv_vol = work.pivot_table(index="d", columns="hhmm", values="volume", aggfunc="last").sort_index()
        med_bar_vol = piv_vol.shift(1).rolling(15, min_periods=10).median().replace(0.0, np.nan)
        tod_bar_rvol_piv = piv_vol / med_bar_vol

        # Group indices by date for fast NumPy slicing
        df["d"] = d_col
        df["hhmm"] = hhmm_col
        df["atr5"] = atr5_arr
        df["to_cr"] = to_cr_arr
        df["hlc3_vol"] = hlc3_arr * v_arr

        min_rvol_any = min(sp.min_bar_rvol for sp in specs)
        min_to_any = min(sp.min_bar_to_cr for sp in specs)

        for d_val, grp in df.groupby("d", sort=False):
            if d_val not in eligible_dates or d_val not in tod_bar_rvol_piv.index:
                continue

            hhmm = grp["hhmm"].to_numpy(dtype="int32")
            n_bars = len(hhmm)
            if n_bars < 15:
                continue

            o = grp["open"].to_numpy(dtype="float64")
            h = grp["high"].to_numpy(dtype="float64")
            l = grp["low"].to_numpy(dtype="float64")
            c = grp["close"].to_numpy(dtype="float64")
            v = grp["volume"].to_numpy(dtype="float64")
            atr5 = grp["atr5"].to_numpy(dtype="float64")
            to_cr = grp["to_cr"].to_numpy(dtype="float64")
            tod_rvol = tod_bar_rvol_piv.loc[d_val].reindex(hhmm).to_numpy(dtype="float64")

            # Fast pre-filter: skip the entire day if no bar in 09:30..14:30 hits minimum volume ignition
            cand_mask = (
                (hhmm >= 930)
                & (hhmm <= 1430)
                & np.isfinite(tod_rvol)
                & (tod_rvol >= min_rvol_any)
                & (to_cr >= min_to_any)
            )
            cand_indices = np.flatnonzero(cand_mask)
            if len(cand_indices) == 0:
                continue

            cum_v = np.cumsum(v)
            cum_pv = np.cumsum(grp["hlc3_vol"].to_numpy(dtype="float64"))
            vwap = np.where(cum_v > 0, cum_pv / cum_v, c)
            sess_h = np.maximum.accumulate(h)
            sess_l = np.minimum.accumulate(l)

            for i in cand_indices:
                if i < 3 or i + 1 >= n_bars:
                    continue
                t = int(hhmm[i])
                nxt_t = int(hhmm[i + 1])
                prev_t = int(hhmm[i - 1])
                if (
                    (hhmm_to_mins(t) - hhmm_to_mins(prev_t)) > 10
                    or (hhmm_to_mins(nxt_t) - hhmm_to_mins(t)) > 10
                    or nxt_t >= EXIT_HHMM
                ):
                    continue

                bo, bh, bl, bc = float(o[i]), float(h[i]), float(l[i]), float(c[i])
                bar_rng = bh - bl
                atr_i = float(atr5[i])
                if bar_rng <= 0 or not (math.isfinite(atr_i) and atr_i > 0):
                    continue

                pc = float(c[i - 1])
                bvwap = float(vwap[i])
                rvol_i = float(tod_rvol[i])
                to_i = float(to_cr[i])

                # Present-tense bar directional strength + VWAP alignment
                strong_bull = (bc > bo) and (bc > bvwap) and ((bc - bl) / bar_rng >= 0.65)
                strong_bear = (bc < bo) and (bc < bvwap) and ((bh - bc) / bar_rng >= 0.65)
                if not (strong_bull or strong_bear):
                    continue

                # Precompute Session High/Low break state once
                prev_sh = float(sess_h[i - 1])
                prev_sl = float(sess_l[i - 1])
                sess_side = None
                sess_sl = None
                if strong_bull and pc <= prev_sh and bc > prev_sh:
                    sess_side = "LONG"
                    sess_sl = float(np.min(l[max(0, i - 11) : i + 1])) - ATR_BUFFER_MULT * atr_i
                elif strong_bear and pc >= prev_sl and bc < prev_sl:
                    sess_side = "SHORT"
                    sess_sl = float(np.max(h[max(0, i - 11) : i + 1])) + ATR_BUFFER_MULT * atr_i

                # Precompute Rolling 60-Min (12-bar) Intraday Box break state once
                box_side = None
                box_sl = None
                if i >= 12 and t >= 1015 and (hhmm_to_mins(t) - hhmm_to_mins(int(hhmm[i - 12]))) <= 70:
                    box_h = float(np.max(h[i - 12 : i]))
                    box_l = float(np.min(l[i - 12 : i]))
                    if box_l > 0 and 0.0060 <= ((box_h - box_l) / box_l) <= 0.0250:
                        if strong_bull and pc <= box_h and bc > box_h:
                            box_side = "LONG"
                            box_sl = min(box_l, bl) - ATR_BUFFER_MULT * atr_i
                        elif strong_bear and pc >= box_l and bc < box_l:
                            box_side = "SHORT"
                            box_sl = max(box_h, bh) + ATR_BUFFER_MULT * atr_i

                for sp in specs:
                    if t < sp.start_hhmm or t > sp.end_hhmm:
                        continue
                    if rvol_i < sp.min_bar_rvol or to_i < sp.min_bar_to_cr:
                        continue

                    if sp.trigger == "BOX60":
                        side, sl_price = box_side, box_sl
                    else:
                        side, sl_price = sess_side, sess_sl

                    if side is None or sl_price is None:
                        continue

                    ev = simulate_event_path(
                        d_val, sym, meta["industry"], side, bc, sl_price, rvol_i,
                        i + 1, hhmm, o, h, l, c, atr5, sp,
                        risk_inr, capital_inr, base_slip, stress_slip,
                    )
                    if ev is not None:
                        events_by_spec[sp.name].append(ev)

    audit_info = {
        "equity_count": equity_count,
        "quarantined_symbol_days": quarantined_total,
        "date_min": min(all_dates) if all_dates else None,
        "date_max": max(all_dates) if all_dates else None,
        "trading_days": len(all_dates),
    }
    return events_by_spec, audit_info


def arbitrate_portfolio(events: list[dict]) -> pd.DataFrame:
    """Pass 2: Chronological causal portfolio simulation (Max 2/day, 1/industry/day, realized daily loss stop)."""
    if not events:
        return pd.DataFrame()

    by_date: dict[date, list[dict]] = {}
    for ev in events:
        by_date.setdefault(ev["date"], []).append(ev)

    accepted_all: list[dict] = []
    for d_val in sorted(by_date.keys()):
        day_evs = sorted(by_date[d_val], key=lambda x: (x["entry_t"], -x["rvol"], x["symbol"]))
        day_acc: list[dict] = []
        used_syms: set[str] = set()
        used_inds: set[str] = set()

        for ev in day_evs:
            if len(day_acc) >= MAX_TRADES_PER_DAY:
                break
            sym = ev["symbol"]
            ind = ev["industry"]
            if sym in used_syms:
                continue
            if ind != "Unknown" and ind in used_inds:
                continue

            # Strictly causal realized PnL check: only trades exited strictly BEFORE entry_t bar
            realized_r = sum(tr["net_r"] for tr in day_acc if tr["exit_t"] < ev["entry_t"])
            if realized_r <= DAILY_LOSS_STOP_R:
                continue

            day_acc.append(ev)
            used_syms.add(sym)
            used_inds.add(ind)

        accepted_all.extend(day_acc)

    return pd.DataFrame(accepted_all)


def summarize(df: pd.DataFrame, col: str = "net_r") -> dict:
    if df.empty:
        return {
            "n": 0, "days": 0, "win": 0.0, "sl_pct": 0.0, "raw_pf": 0.0,
            "net_pf": 0.0, "exp_r": 0.0, "tot_r": 0.0, "dd_r": 0.0,
            "fric_r": 0.0, "avg_sl_pct": 0.0,
        }
    rw = float(df.loc[df["raw_r"] > 0, "raw_r"].sum())
    rl = float(-df.loc[df["raw_r"] < 0, "raw_r"].sum())
    nw = float(df.loc[df[col] > 0, col].sum())
    nl = float(-df.loc[df[col] < 0, col].sum())

    cum_r = df[col].to_numpy(dtype="float64").cumsum()
    eq = np.concatenate(([0.0], cum_r))
    dd_r = float((np.maximum.accumulate(eq) - eq).max())
    return {
        "n": int(len(df)),
        "days": int(df["date"].nunique()),
        "win": float((df[col] > 0).mean() * 100.0),
        "sl_pct": float(df["exit_reason"].isin(("SL", "TRAIL_SL")).mean() * 100.0),
        "raw_pf": (rw / rl) if rl > 0 else float("inf"),
        "net_pf": (nw / nl) if nl > 0 else float("inf"),
        "exp_r": float(df[col].mean()),
        "tot_r": float(df[col].sum()),
        "dd_r": dd_r,
        "fric_r": float(df["fric_r"].mean()),
        "avg_sl_pct": float(df["sl_pct"].mean()),
    }


def fmt_pf(v: float) -> str:
    return "inf" if math.isinf(v) else f"{v:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Present-Tense Intraday MIS Radar Backtest (5Y NIFTY 200)")
    parser.add_argument("--data-dir", type=str, default="data/nifty200_5m")
    parser.add_argument("--out-dir", type=str, default="results/present_tense_intraday")
    parser.add_argument("--risk-inr", type=float, default=1000.0)
    parser.add_argument("--capital-inr", type=float, default=100000.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--stress-bps", type=float, default=10.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        RadarSpec("R1_BOX60_VOL3X_HOLD", "BOX60", 1015, 1430, 3.0, 1.5, 0.0080, 0.0250, 0.25, False),
        RadarSpec("R2_SESS_HILO_VOL3X_HOLD", "SESS_HILO", 930, 1430, 3.0, 1.5, 0.0080, 0.0250, 0.25, False),
        RadarSpec("R3_SESS_HILO_VOL5X_HOLD", "SESS_HILO", 930, 1430, 5.0, 2.5, 0.0080, 0.0250, 0.25, False),
        RadarSpec("R4_BOX60_VOL3X_TRAIL", "BOX60", 1015, 1430, 3.0, 1.5, 0.0080, 0.0250, 0.25, True),
        RadarSpec("R5_SESS_VOL3X_COSTGATE", "SESS_HILO", 930, 1430, 3.0, 1.5, 0.0115, 0.0250, 0.16, False),
    ]

    print(f"Pass 1: Scanning 199-stock continuous present-tense events in {data_dir}...")
    events_by_spec, audit_info = scan_universe_events(
        data_dir, specs, args.risk_inr, args.capital_inr, args.slippage_bps, args.stress_bps
    )

    print("Pass 2: Running causal chronological portfolio arbitration...")
    summary_rows: list[dict] = []
    window_rows: list[dict] = []
    side_rows: list[dict] = []
    outlier_rows: list[dict] = []

    for sp in specs:
        tdf = arbitrate_portfolio(events_by_spec[sp.name])
        if not tdf.empty:
            tdf.to_csv(out_dir / f"trades_{sp.name}.csv", index=False)

        full_s = summarize(tdf, "net_r")
        stress_s = summarize(tdf, "stress_net_r")
        is_s = summarize(tdf[tdf["date"] <= IS_END_DATE], "net_r") if not tdf.empty else summarize(tdf)
        oos_s = summarize(tdf[tdf["date"] >= OOS_START_DATE], "net_r") if not tdf.empty else summarize(tdf)

        summary_rows.append(
            {
                "variant": sp.name,
                "raw_events": len(events_by_spec[sp.name]),
                "n": full_s["n"],
                "win_pct": round(full_s["win"], 1),
                "sl_pct": round(full_s["sl_pct"], 1),
                "avg_sl_pct": round(full_s["avg_sl_pct"], 2),
                "raw_pf": 999.0 if math.isinf(full_s["raw_pf"]) else round(full_s["raw_pf"], 3),
                "net_pf": 999.0 if math.isinf(full_s["net_pf"]) else round(full_s["net_pf"], 3),
                "stress_pf": 999.0 if math.isinf(stress_s["net_pf"]) else round(stress_s["net_pf"], 3),
                "exp_r": round(full_s["exp_r"], 4),
                "tot_r": round(full_s["tot_r"], 2),
                "dd_r": round(full_s["dd_r"], 2),
                "fric_r": round(full_s["fric_r"], 4),
                "is_pf": fmt_pf(is_s["net_pf"]),
                "oos_pf": fmt_pf(oos_s["net_pf"]),
                "oos_r": round(oos_s["tot_r"], 2),
                "_raw_pf_fmt": fmt_pf(full_s["raw_pf"]),
                "_net_pf_fmt": fmt_pf(full_s["net_pf"]),
                "_stress_pf_fmt": fmt_pf(stress_s["net_pf"]),
            }
        )

        # Time-of-Day split
        win_entry = {"variant": sp.name}
        for key, lbl in (
            ("morn", "MORNING (09:30-11:30)"),
            ("mid", "MIDDAY (11:30-13:30)"),
            ("aft", "AFTERNOON (13:30-14:30)"),
        ):
            sub = tdf[tdf["window"] == lbl] if not tdf.empty else tdf
            ws = summarize(sub, "net_r")
            win_entry[f"{key}_n"] = ws["n"]
            win_entry[f"{key}_raw"] = fmt_pf(ws["raw_pf"])
            win_entry[f"{key}_net"] = fmt_pf(ws["net_pf"])
            win_entry[f"{key}_r"] = ws["tot_r"]
        window_rows.append(win_entry)

        # Long vs Short split
        ls = summarize(tdf[tdf["side"] == "LONG"], "net_r") if not tdf.empty else summarize(tdf)
        ss = summarize(tdf[tdf["side"] == "SHORT"], "net_r") if not tdf.empty else summarize(tdf)
        side_rows.append(
            {
                "variant": sp.name,
                "l_n": ls["n"], "l_raw": fmt_pf(ls["raw_pf"]), "l_net": fmt_pf(ls["net_pf"]), "l_r": ls["tot_r"],
                "s_n": ss["n"], "s_raw": fmt_pf(ss["raw_pf"]), "s_net": fmt_pf(ss["net_pf"]), "s_r": ss["tot_r"],
            }
        )

        # Outlier Concentration Audit (Remove Top 5 Net R trades)
        if len(tdf) > 5:
            top5_idx = tdf["net_r"].nlargest(5).index
            ex5_df = tdf.drop(index=top5_idx)
            ex5_s = summarize(ex5_df, "net_r")
            top5_sum = float(tdf.loc[top5_idx, "net_r"].sum())
        else:
            ex5_s = summarize(pd.DataFrame(), "net_r")
            top5_sum = 0.0
        outlier_rows.append(
            {
                "variant": sp.name,
                "tot_r": full_s["tot_r"],
                "top5_r": top5_sum,
                "ex5_net_pf": fmt_pf(ex5_s["net_pf"]),
                "ex5_tot_r": ex5_s["tot_r"],
            }
        )

    csv_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in summary_rows])
    csv_df.to_csv(out_dir / "present_tense_summary.csv", index=False)

    elapsed = time.monotonic() - t0
    md = [
        f"# Continuous Present-Tense Intraday (MIS) Radar — 5Y NIFTY 200 ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})\n",
        f"- **Data:** `{audit_info['date_min']}` → `{audit_info['date_max']}` ({audit_info['trading_days']:,} regular sessions, {audit_info['equity_count']} equities) | Quarantined (`>=15%` CA/gap): `{audit_info['quarantined_symbol_days']:,}`",
        f"- **Architecture:** Zero ADR | Zero `09:30` lock | Continuous all-day scan (`09:30–14:30`) using causal `TOD_BAR_RVOL` + live bar rupee turnover + VWAP alignment | Next-bar open fill (`<=0.15%` adverse gap) | `actual_risk >= 85%` of `1R = ₹{args.risk_inr:,.0f}` | Max 2/day, 1/industry/day | Exit `15:10 IST`",
        f"- **Costs:** 2026 Angel One/NSE MIS + `{args.slippage_bps:.1f} bps/side` baseline (`{args.stress_bps:.1f} bps/side` stress test) | Runtime: `{elapsed:.1f}s`\n",
        "## 1. Overall Performance & Slippage Stress Test",
        f"| Variant | N | Win% | SL% | Avg SL | **Raw PF** | **Net PF ({args.slippage_bps:.0f}bp)** | **Stress PF ({args.stress_bps:.0f}bp)** | Exp (R) | Total R | Max DD | Fric/Tr | IS PF | **OOS PF (25–26)** | OOS R |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['variant']}` | {r['n']} | {r['win_pct']:.1f}% | {r['sl_pct']:.1f}% | {r['avg_sl_pct']:.2f}% | "
            f"**{r['_raw_pf_fmt']}** | **{r['_net_pf_fmt']}** | **{r['_stress_pf_fmt']}** | {r['exp_r']:+.3f}R | "
            f"{r['tot_r']:+.1f}R | {r['dd_r']:.1f}R | {r['fric_r']:.3f}R | {r['is_pf']} | **{r['oos_pf']}** | {r['oos_r']:+.1f}R |"
        )

    md.extend(
        [
            "\n## 2. Time-of-Day Breakdown (Morning vs. Midday vs. Afternoon)",
            "| Variant | Morn N | Morn Raw / Net | Morn R | Mid N | Mid Raw / Net | Mid R | Aft N | Aft Raw / Net | Aft R |",
            "| :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for w in window_rows:
        md.append(
            f"| `{w['variant']}` | {w['morn_n']} | {w['morn_raw']} / {w['morn_net']} | {w['morn_r']:+.1f}R | "
            f"{w['mid_n']} | {w['mid_raw']} / {w['mid_net']} | {w['mid_r']:+.1f}R | "
            f"{w['aft_n']} | {w['aft_raw']} / {w['aft_net']} | {w['aft_r']:+.1f}R |"
        )

    md.extend(
        [
            "\n## 3. Long vs. Short Symmetry Audit",
            "| Variant | Long N | Long Raw / Net | Long R | Short N | Short Raw / Net | Short R |",
            "| :--- | ---: | :---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for sr in side_rows:
        md.append(
            f"| `{sr['variant']}` | {sr['l_n']} | {sr['l_raw']} / {sr['l_net']} | {sr['l_r']:+.1f}R | "
            f"{sr['s_n']} | {sr['s_raw']} / {sr['s_net']} | {sr['s_r']:+.1f}R |"
        )

    md.extend(
        [
            "\n## 4. Outlier Concentration Audit (Top 5 Winning Trades Removed)",
            "| Variant | Full Total R | Top 5 Trades Sum | Ex-Top-5 Net PF | Ex-Top-5 Total R |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for o in outlier_rows:
        md.append(
            f"| `{o['variant']}` | {o['tot_r']:+.1f}R | {o['top5_r']:+.1f}R | **{o['ex5_net_pf']}** | {o['ex5_tot_r']:+.1f}R |"
        )

    report = "\n".join(md) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with open(gh_sum, "a", encoding="utf-8") as fh:
            fh.write(report)

    elig = [r for r in summary_rows if r["n"] >= 30]
    best = max(elig, key=lambda x: (x["net_pf"], x["tot_r"])) if elig else summary_rows[0]
    tg_msg = (
        f"📡 <b>Present-Tense Intraday Radar Done (5Y)</b>\n"
        f"Top Variant: <code>{html.escape(best['variant'])}</code>\n"
        f"Raw PF=<b>{best['_raw_pf_fmt']}</b> | Net PF=<b>{best['_net_pf_fmt']}</b> | "
        f"10bp Stress=<b>{best['_stress_pf_fmt']}</b> (N={best['n']}, {best['tot_r']:+.1f}R, OOS={best['oos_pf']})\n"
        f"<i>Full 4-table audit in GitHub Actions Summary.</i>"
    )
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>Present-Tense Intraday Radar Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
