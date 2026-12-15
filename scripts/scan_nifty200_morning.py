import html
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi.smartConnect import SmartConnect

IST = ZoneInfo("Asia/Kolkata")
BASELINE_CSV = Path("data/nifty200_baseline.csv")
BENCHMARK_SYMBOL = "NIFTYBEES"

# Core Liquidity & Volatility Thresholds
MIN_PRICE = 150.0
MIN_ADR_PCT = 2.5
MIN_TOD_RVOL = 1.5
MIN_ABS_CHG_PCT = 1.0
MAX_ABS_CHG_PCT = 4.0
MIN_TURNOVER_INR = 50_000_000  # Rs 5 Crore minimum turnover
CIRCUIT_BUFFER_PCT = 1.7       # Exclude stocks without 2R room from ORH/ORL before circuit limits

# Quality Pre-Filters (prevent stretched / trapped / duplicate slots)
REQUIRE_ATP_ALIGNMENT = True   # Longs >= ATP, Shorts <= ATP (fails closed if ATP missing)
MAX_MOVE_ADR_RATIO = 1.00      # Skip ORB opens that already burned >1.0x ADR
MAX_ORB_ADR_RATIO = 0.85       # Skip 15m ORB ranges wider than 0.85x ADR (09:30-09:32 IST only)
MAX_SL_ADR_RATIO = 0.30        # Pre-entry structural stop-loss ceiling (0.30x ADR)
CONFLUENCE_PCT = 0.40          # <=0.40% to PDH/PDL allowed as confluent ORB+PDH/PDL breakout
MIN_LEVEL_ROOM_PCT = 1.70      # Clears 2R runway for typical <=0.30x ADR stops (~0.85% stop x 2R)
MAX_PER_INDUSTRY = 1           # Diversify across sectors
TOP_N = 5
VWAP_WATCH_N = 2               # Compact watchlist for stretched leaders (VWAP pullback only)

BATCH_SIZE = 50
BATCH_SLEEP_SEC = 1.1


def send_telegram(text: str) -> None:
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    chat_id = os.environ["TELEGRAM_ID"].strip()
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )
    resp.raise_for_status()


def response_ok(resp: dict | None) -> bool:
    return bool(resp and (resp.get("status") or resp.get("success")))


def login_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    mpin = os.environ["ANGEL_MPIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].replace(" ", "").strip()

    obj = SmartConnect(api_key=api_key)
    last_err = None
    for attempt in range(1, 4):
        try:
            totp = pyotp.TOTP(totp_secret).now()
            res = obj.generateSession(client_id, mpin, totp)
            if response_ok(res):
                return obj
            last_err = res
        except Exception as exc:
            last_err = exc
        time.sleep(2 * attempt)
    raise RuntimeError(f"SmartAPI login failed: {last_err}")


def guard_early_trigger(skip_wait: bool) -> None:
    """Exit cleanly before SmartAPI login if triggered between 08:00 and 09:05 IST."""
    if skip_wait:
        return

    now = datetime.now(IST)
    early_cutoff = now.replace(hour=8, minute=0, second=0, microsecond=0)
    wait_start = now.replace(hour=9, minute=5, second=0, microsecond=0)

    if early_cutoff <= now < wait_start:
        msg = (
            f"⚠️ <b>Scanner triggered too early</b> ({now.strftime('%H:%M IST')}).\n"
            "Trigger between <b>09:15 and 09:24 IST</b> (e.g., ~09:20) so runner startup finishes "
            "before 09:30:08 without wasting minutes, or enable <code>skip_wait=true</code> for a test run."
        )
        send_telegram(msg)
        raise SystemExit(0)


def wait_until_scan_time(skip_wait: bool) -> None:
    if skip_wait:
        print("skip_wait=True -> scanning immediately.")
        return

    now = datetime.now(IST)
    wait_start = now.replace(hour=9, minute=5, second=0, microsecond=0)
    target = now.replace(hour=9, minute=30, second=8, microsecond=0)

    if wait_start <= now < target:
        remaining = int((target - now).total_seconds())
        print(f"Waiting {remaining}s until 09:30:08 IST...")
        while True:
            now = datetime.now(IST)
            diff = (target - now).total_seconds()
            if diff <= 0:
                break
            time.sleep(min(15.0, diff))
        print(f"Reached scan window at {datetime.now(IST).strftime('%H:%M:%S IST')}.")
    else:
        print(f"Current IST time is {now.strftime('%H:%M:%S')} -> scanning immediately.")


def expected_prev_trading_day(today_date: date) -> date:
    wd = today_date.weekday()
    if wd == 0:
        return today_date - timedelta(days=3)
    if wd == 6:
        return today_date - timedelta(days=2)
    return today_date - timedelta(days=1)


def audit_baseline_dates(
    stock_df: pd.DataFrame,
    today_date: date,
) -> tuple[str, int, int, pd.Timestamp]:
    """Audits last_candle_date uniformity and catches partial/mixed EOD baseline builds."""
    expected_prev = expected_prev_trading_day(today_date)
    expected_ts = pd.Timestamp(expected_prev)
    parsed_ts = pd.to_datetime(stock_df["last_candle_date"], errors="coerce").dt.normalize()
    stale_mask = parsed_ts.isna() | (parsed_ts < expected_ts)

    total_rows = len(stock_df)
    stale_count = int(stale_mask.sum())
    valid_ts = parsed_ts.dropna()

    if not valid_ts.empty:
        min_d = valid_ts.min().date()
        max_d = valid_ts.max().date()
        unique_dates = int(valid_ts.nunique())
        date_span = (
            max_d.strftime("%d %b")
            if min_d == max_d
            else f"{min_d.strftime('%d %b')}–{max_d.strftime('%d %b')}"
        )
    else:
        unique_dates = 0
        date_span = "Unknown"

    status = "OK" if stale_count == 0 and unique_dates == 1 else "CHECK"
    print(
        f"Baseline date audit: {total_rows} symbols | dates={date_span} "
        f"(unique={unique_dates}) | stale(<{expected_prev.strftime('%d %b')})={stale_count} [{status}]"
    )
    return date_span, stale_count, total_rows, expected_ts


def fetch_quotes_bulk(smart_api: SmartConnect, tokens: list[str]) -> tuple[dict[str, dict], list[str]]:
    fetched_map: dict[str, dict] = {}

    def _run_batches(token_list: list[str], client: SmartConnect) -> tuple[list[str], SmartConnect]:
        missed: list[str] = []
        for i in range(0, len(token_list), BATCH_SIZE):
            batch = token_list[i : i + BATCH_SIZE]
            resp = None
            try:
                resp = client.getMarketData("FULL", {"NSE": batch})
            except Exception as exc:
                print(f"Quote batch exception ({exc}); attempting re-login...")

            if not response_ok(resp):
                try:
                    client = login_smartapi()
                    time.sleep(BATCH_SLEEP_SEC)
                    resp = client.getMarketData("FULL", {"NSE": batch})
                except Exception as exc:
                    print(f"Retry after re-login failed: {exc}")
                    resp = None

            if response_ok(resp) and resp.get("data"):
                for item in resp["data"].get("fetched", []):
                    tok = str(item.get("symbolToken", "")).strip()
                    if tok:
                        fetched_map[tok] = item
                for item in resp["data"].get("unfetched", []):
                    tok = str(item.get("symbolToken", "")).strip()
                    if tok:
                        missed.append(tok)
            else:
                missed.extend(batch)
            time.sleep(BATCH_SLEEP_SEC)
        return missed, client

    unfetched_all, smart_api = _run_batches(tokens, smart_api)
    if unfetched_all:
        print(f"Retrying {len(unfetched_all)} unfetched tokens...")
        time.sleep(1.5)
        unfetched_all, smart_api = _run_batches(unfetched_all, smart_api)

    return fetched_map, unfetched_all


def get_tod_baseline_vol(row: dict, scan_dt: datetime) -> tuple[float, bool]:
    """
    Returns (expected_cum_vol, is_time_aligned) using linear interpolation on
    tod_vol_json across 09:30-11:32 IST (clamped to 11:30). Falls back safely to med_15m_vol.
    """
    med_15m = float(row.get("med_15m_vol") or 0.0)
    is_weekend = scan_dt.weekday() >= 5
    mins_from_0930 = (scan_dt.hour - 9) * 60 + (scan_dt.minute - 30) + scan_dt.second / 60.0

    if not is_weekend and 0.0 <= mins_from_0930 <= 122.0:
        raw_json = row.get("tod_vol_json")
        if raw_json and isinstance(raw_json, str):
            try:
                tod_map = json.loads(raw_json)
                clamped = min(mins_from_0930, 120.0)
                slot_idx = min(int(clamped // 5), 24)
                next_idx = min(slot_idx + 1, 24)
                frac = (clamped - slot_idx * 5) / 5.0 if next_idx > slot_idx else 0.0

                base = datetime(2000, 1, 1, 9, 30)
                k0 = (base + timedelta(minutes=5 * slot_idx)).strftime("%H:%M")
                k1 = (base + timedelta(minutes=5 * next_idx)).strftime("%H:%M")
                v0 = float(tod_map.get(k0) or 0.0)
                v1 = float(tod_map.get(k1) or v0)
                if v0 > 0:
                    return (v0 + frac * (v1 - v0), True)
            except Exception:
                pass

        if 0.0 <= mins_from_0930 <= 2.5 and med_15m > 0:
            return (med_15m, True)

    return (med_15m, False)


def check_level_runway(
    is_long: bool,
    high: float,
    low: float,
    pdh: float,
    pdl: float,
    is_orb_window: bool,
) -> tuple[bool, str]:
    """
    Directional runway check against PDH/PDL:
    - Beyond PDH (long) / PDL (short): clear runway.
    - Within <=0.40% of PDH/PDL: confluent ORH+PDH / ORL+PDL breakout (allowed).
    - Between 0.40% and 1.70%: trap zone (too far to merge, too tight for 2R).
    - >=1.70%: clear 2R runway.
    """
    hi_lbl = "ORH" if is_orb_window else "High"
    lo_lbl = "ORL" if is_orb_window else "Low"

    if is_long:
        if pdh > high > 0:
            room_pct = (pdh - high) / high * 100.0
            if room_pct <= CONFLUENCE_PCT:
                return (True, f"Confluent {hi_lbl}+PDH (+{room_pct:.2f}%)")
            if room_pct >= MIN_LEVEL_ROOM_PCT:
                return (True, f"PDH +{room_pct:.1f}% above {hi_lbl}")
            return (False, f"PDH +{room_pct:.1f}% above {hi_lbl}")
        return (True, "Clear above PDH")

    if 0 < pdl < low:
        room_pct = (low - pdl) / low * 100.0
        if room_pct <= CONFLUENCE_PCT:
            return (True, f"Confluent {lo_lbl}+PDL (-{room_pct:.2f}%)")
        if room_pct >= MIN_LEVEL_ROOM_PCT:
            return (True, f"PDL -{room_pct:.1f}% below {lo_lbl}")
        return (False, f"PDL -{room_pct:.1f}% below {lo_lbl}")
    return (True, "Clear below PDL")


def select_diversified(candidates: list[dict], top_n: int, max_per_industry: int) -> tuple[list[dict], int]:
    selected: list[dict] = []
    ind_counts: dict[str, int] = {}
    sector_skipped = 0

    for c in candidates:
        ind = c.get("industry", "Unknown")
        if ind != "Unknown" and ind_counts.get(ind, 0) >= max_per_industry:
            sector_skipped += 1
            continue
        selected.append(c)
        if ind != "Unknown":
            ind_counts[ind] = ind_counts.get(ind, 0) + 1
        if len(selected) >= top_n:
            break
    return selected, sector_skipped


def format_adr_budget_line(r: dict, indent: str = "   ") -> str:
    """Build a direction-aware, circuit-checked, decimal-formatted ADR budget line (Telegram HTML-safe)."""
    adr_pct = float(r.get("adr_pct") or 0.0)
    ref_price = float(r.get("prev_close") or r.get("ltp") or 0.0)
    if adr_pct <= 0.0 or ref_price <= 0.0:
        return ""

    adr_rs = ref_price * (adr_pct / 100.0)
    max_sl_rs = adr_rs * MAX_SL_ADR_RATIO
    is_long = float(r.get("chg_pct") or 0.0) > 0.0
    has_hl = bool(r.get("has_hl", False))
    day_low = float(r.get("low") or 0.0)
    day_high = float(r.get("high") or 0.0)
    uc = float(r.get("uc") or 0.0)
    lc = float(r.get("lc") or 0.0)

    if not has_hl:
        level_part = "1x Level: N/A"
    elif is_long and day_low > 0.0:
        one_x = day_low + adr_rs
        flags: list[str] = []
        if day_high >= one_x:
            flags.append("hit")
        if uc > 0.0 and one_x > uc:
            flags.append(f"UC ₹{uc:,.2f}")
        suffix = f" ({', '.join(flags)})" if flags else ""
        level_part = f"1x Ceiling: ₹{one_x:,.2f}{suffix}"
    elif (not is_long) and day_high > 0.0:
        one_x = max(0.0, day_high - adr_rs)
        flags = []
        if day_low <= one_x:
            flags.append("hit")
        if lc > 0.0 and one_x < lc:
            flags.append(f"LC ₹{lc:,.2f}")
        suffix = f" ({', '.join(flags)})" if flags else ""
        level_part = f"1x Floor: ₹{one_x:,.2f}{suffix}"
    else:
        level_part = "1x Level: N/A"

    return (
        f"{indent}ADR: {adr_pct:.1f}% (₹{adr_rs:,.2f}) | "
        f"Max SL ≤ ₹{max_sl_rs:,.2f} | {level_part}"
    )


def format_alert(
    scan_dt: datetime,
    benchmark: dict | None,
    selected: list[dict],
    total_qualified: int,
    vwap_watch: list[dict],
    runners_up: list[dict],
    drop_counts: dict[str, int],
    total_fetched: int,
    unfetched_count: int,
    pdh_date_str: str,
    stale_count: int,
    total_baseline: int,
    rvol_aligned: bool,
    is_orb_window: bool,
) -> str:
    is_weekend = scan_dt.weekday() >= 5
    in_market_hours = (
        not is_weekend
        and (
            (scan_dt.hour == 9 and scan_dt.minute >= 15)
            or (10 <= scan_dt.hour <= 14)
            or (scan_dt.hour == 15 and scan_dt.minute <= 30)
        )
    )

    range_label = "15m ORB" if is_orb_window else f"Session ({scan_dt.strftime('%H:%M')})"
    range_short = "ORB" if is_orb_window else "Rng"

    warnings = []
    if not in_market_hours:
        warnings.append("Off-market run (last session quotes)")
    if not rvol_aligned:
        warnings.append("RVOL outside 09:30-11:32 curve (vs 09:30 median)")
    if not is_orb_window:
        warnings.append("ORB-width cap skipped outside 09:30-09:32")
    if stale_count >= total_baseline and total_baseline > 0:
        warnings.append(f"PDH/PDL from {pdh_date_str} (run Baseline workflow after 16:30)")
    elif stale_count > 0:
        warnings.append(
            f"Mixed/stale PDH/PDL: {stale_count}/{total_baseline} symbols ({pdh_date_str}; re-run Baseline after 16:30)"
        )
    if unfetched_count > 0:
        warnings.append(f"{unfetched_count} symbols unfetched")

    lines = [
        f"<b>NIFTY 200 SCAN | {scan_dt.strftime('%d %b %H:%M:%S IST')}</b>",
        (
            f"<i>Scanned {total_fetched} | ADR&gt;={MIN_ADR_PCT}% | RVOL&gt;={MIN_TOD_RVOL}x | "
            f"Chg {MIN_ABS_CHG_PCT}-{MAX_ABS_CHG_PCT}% (&lt;={MAX_MOVE_ADR_RATIO:.1f}x ADR)</i>"
        ),
    ]

    if benchmark:
        b_side = "🟢" if benchmark["chg_pct"] >= 0 else "🔴"
        if benchmark["has_atp"]:
            b_atp_str = (
                f"{'Above ATP' if benchmark['ltp'] >= benchmark['atp'] else 'Below ATP'} "
                f"(₹{benchmark['atp']:,.2f})"
            )
        else:
            b_atp_str = "ATP N/A"
        b_hl_str = (
            f"₹{benchmark['low']:,.2f}–₹{benchmark['high']:,.2f}"
            if benchmark.get("has_hl", False)
            else "N/A"
        )
        lines.append(
            f"📊 {b_side} <b>{html.escape(benchmark['symbol'])}</b>: "
            f"₹{benchmark['ltp']:,.2f} ({benchmark['chg_pct']:+.2f}%) | "
            f"{b_atp_str} | "
            f"{range_label}: {b_hl_str}"
        )

    if warnings:
        lines.append("⚠️ " + " | ".join(html.escape(w) for w in warnings))
    lines.append("")

    if selected:
        lines.append(f"<b>Top {len(selected)} ORB / Breakout Candidates ({total_qualified} clean passed):</b>")
        for idx, r in enumerate(selected, start=1):
            side = "🟢" if r["chg_pct"] > 0 else "🔴"
            atp_str = (
                f"{'Above ATP' if r['ltp'] >= r['atp'] else 'Below ATP'} (₹{r['atp']:,.2f})"
                if r["has_atp"]
                else "ATP N/A"
            )
            ind_tag = f" [{html.escape(r['industry'])}]" if r["industry"] != "Unknown" else ""
            row_pdh_lbl = f"PDL/PDH ({r['stale_date']})" if r.get("stale_date") else "PDL/PDH"
            hl_str = f"₹{r['low']:,.2f}–₹{r['high']:,.2f}" if r.get("has_hl", False) else "N/A"
            rng_ratio_str = f"{range_short} {r['range_adr']:.2f}x" if r.get("has_hl", False) else f"{range_short} N/A"
            adr_line = format_adr_budget_line(r, indent="   ")
            adr_block = f"\n{adr_line}" if adr_line else ""
            lines.append(
                f"{idx}. {side} <b>{html.escape(r['symbol'])}</b>{ind_tag} | "
                f"₹{r['ltp']:,.2f} ({r['chg_pct']:+.2f}%)\n"
                f"   RVOL: <b>{r['tod_rvol']:.2f}x</b> | "
                f"Move {r['move_adr']:.2f}x / {rng_ratio_str} ADR | TO: ₹{r['turnover_cr']:.1f}Cr"
                f"{adr_block}\n"
                f"   {atp_str} | {range_label}: {hl_str}\n"
                f"   {row_pdh_lbl}: ₹{r['pdl']:,.2f} / ₹{r['pdh']:,.2f} ({html.escape(r['runway_note'])})"
            )
    else:
        lines.append("<b>No stocks met all strict ORB quality criteria.</b>")
        if runners_up:
            lines.append("\n<b>Closest Runners-Up (by TOD-RVOL):</b>")
            for idx, r in enumerate(runners_up, start=1):
                reason = f" | Missed: {html.escape(r['reject_reason'])}" if r.get("reject_reason") else ""
                lines.append(
                    f"{idx}. <b>{html.escape(r['symbol'])}</b> | "
                    f"₹{r['ltp']:,.2f} ({r['chg_pct']:+.2f}%) | "
                    f"RVOL: {r['tod_rvol']:.2f}x | ADR: {r['adr_pct']:.1f}%{reason}"
                )

    if vwap_watch:
        lines.append("\n<b>Extended Watch (VWAP Pullback Only — Do Not Chase Open):</b>")
        for r in vwap_watch:
            side = "🟢" if r["chg_pct"] > 0 else "🔴"
            ind_tag = f" [{html.escape(r['industry'])}]" if r["industry"] != "Unknown" else ""
            row_pdh_lbl = f"PDL/PDH ({r['stale_date']})" if r.get("stale_date") else "PDL/PDH"
            hl_str = f"₹{r['low']:,.2f}–₹{r['high']:,.2f}" if r.get("has_hl", False) else "N/A"
            rng_ratio_str = f"{range_short} {r['range_adr']:.2f}x" if r.get("has_hl", False) else f"{range_short} N/A"
            adr_line = format_adr_budget_line(r, indent="  ")
            adr_block = f"\n{adr_line}" if adr_line else ""
            lines.append(
                f"• {side} <b>{html.escape(r['symbol'])}</b>{ind_tag} | "
                f"₹{r['ltp']:,.2f} ({r['chg_pct']:+.2f}%)\n"
                f"  RVOL: <b>{r['tod_rvol']:.2f}x</b> | "
                f"Move {r['move_adr']:.2f}x / {rng_ratio_str} ADR | "
                f"ATP: ₹{r['atp']:,.2f}"
                f"{adr_block}\n"
                f"  {range_label}: {hl_str} | "
                f"{row_pdh_lbl}: ₹{r['pdl']:,.2f} / ₹{r['pdh']:,.2f} ({html.escape(r['runway_note'])})"
            )

    nonzero_drops = [f"{k}({v})" for k, v in drop_counts.items() if v > 0]
    if nonzero_drops:
        lines.append(f"\n<i>Primary filter drops: {', '.join(nonzero_drops)}</i>")

    lines.append("<i>Confirm VWAP (hlc3), closed 5m candle &amp; broker MIS eligibility before entry.</i>")
    return "\n".join(lines)


def main() -> None:
    skip_wait = os.environ.get("SKIP_WAIT", "false").lower() == "true"

    # Guard early manual triggers (08:00-09:05 IST) before hitting SmartAPI login
    guard_early_trigger(skip_wait)

    if not BASELINE_CSV.exists():
        raise FileNotFoundError("data/nifty200_baseline.csv not found. Run Build Baseline workflow first.")

    df = pd.read_csv(BASELINE_CSV, dtype={"token": str})
    if df.empty:
        raise RuntimeError("data/nifty200_baseline.csv is empty.")

    # Backward-compatible handling if optional new columns are absent
    if "industry" not in df.columns:
        df["industry"] = "Unknown"
    else:
        df["industry"] = df["industry"].fillna("Unknown").astype(str).str.strip()

    if "is_benchmark" in df.columns:
        is_bench_mask = df["is_benchmark"].fillna(False).astype(str).str.lower() == "true"
    else:
        is_bench_mask = df["symbol"].astype(str).str.strip().str.upper() == BENCHMARK_SYMBOL

    bench_df = df[is_bench_mask]
    stock_df = df[~is_bench_mask]
    if stock_df.empty:
        raise RuntimeError("No equity rows found in data/nifty200_baseline.csv.")

    now_ist = datetime.now(IST)
    pdh_date_str, stale_count, total_baseline, expected_ts = audit_baseline_dates(stock_df, now_ist.date())

    # Fail-fast SmartAPI login at ~09:15-09:24 IST (accepted from 09:05 onward)
    smart_api = login_smartapi()
    print(f"Pre-flight OK ({len(stock_df)} equities + {len(bench_df)} benchmark loaded, SmartAPI authenticated).")

    wait_until_scan_time(skip_wait)

    scan_dt = datetime.now(IST)
    all_tokens = df["token"].astype(str).str.strip().drop_duplicates().tolist()
    quotes, unfetched = fetch_quotes_bulk(smart_api, all_tokens)

    if not quotes:
        raise RuntimeError("Zero quotes returned from SmartAPI /market/v1/quote/. Check API key / Static IP / session.")

    # Extract benchmark market bias
    benchmark_info = None
    benchmark_fetched = False
    if not bench_df.empty:
        b_row = bench_df.iloc[0].to_dict()
        b_q = quotes.get(str(b_row["token"]).strip())
        if b_q:
            benchmark_fetched = True
            b_ltp = float(b_q.get("ltp") or 0)
            b_prev = float(b_q.get("close") or b_row["prev_close"] or 0)
            if b_ltp > 0 and b_prev > 0:
                b_atp = float(b_q.get("avgPrice") or 0)
                b_raw_high = float(b_q.get("high") or 0.0)
                b_raw_low = float(b_q.get("low") or 0.0)
                b_has_hl = b_raw_high > 0.0 and b_raw_low > 0.0
                benchmark_info = {
                    "symbol": b_row["symbol"],
                    "ltp": b_ltp,
                    "chg_pct": (b_ltp - b_prev) / b_prev * 100.0,
                    "atp": b_atp,
                    "has_atp": b_atp > 0,
                    "has_hl": b_has_hl,
                    "high": max(b_raw_high, b_ltp) if b_has_hl else b_ltp,
                    "low": min(b_raw_low, b_ltp) if b_has_hl else b_ltp,
                }

    is_weekend = scan_dt.weekday() >= 5
    is_orb_window = (not is_weekend) and (scan_dt.hour == 9 and 30 <= scan_dt.minute <= 32)
    enforce_orb_width = is_orb_window

    passed: list[dict] = []
    vwap_watch_pool: list[dict] = []
    runners_up: list[dict] = []
    rvol_aligned_any = False
    drop_counts = {"ATP": 0, "PDH/PDL-Wall": 0, "ADR-Move": 0, "ORB-Width": 0, "Sector-dup": 0}

    for row in stock_df.to_dict("records"):
        tok = str(row["token"]).strip()
        q = quotes.get(tok)
        if not q:
            continue

        ltp = float(q.get("ltp") or 0)
        raw_high = float(q.get("high") or 0.0)
        raw_low = float(q.get("low") or 0.0)
        prev_close = float(q.get("close") or row["prev_close"] or 0)
        atp = float(q.get("avgPrice") or 0)
        vol = float(q.get("tradeVolume") or 0)
        uc = float(q.get("upperCircuit") or 0)
        lc = float(q.get("lowerCircuit") or 0)
        adr_pct = float(row["adr_pct"] or 0)
        pdh = float(row["pdh"])
        pdl = float(row["pdl"])

        baseline_vol, is_aligned = get_tod_baseline_vol(row, scan_dt)
        if is_aligned:
            rvol_aligned_any = True

        if ltp < MIN_PRICE or prev_close <= 0 or baseline_vol <= 0 or vol <= 0 or adr_pct <= 0:
            continue

        has_hl = raw_high > 0.0 and raw_low > 0.0
        high = max(raw_high, ltp) if has_hl else ltp
        low = min(raw_low, ltp) if has_hl else ltp

        has_atp = atp > 0
        eff_atp = atp if has_atp else ltp
        chg_pct = (ltp - prev_close) / prev_close * 100.0
        tod_rvol = vol / baseline_vol
        turnover = eff_atp * vol

        is_long = chg_pct > 0
        if is_long:
            if uc > 0 and ((uc - high) / high * 100.0) <= CIRCUIT_BUFFER_PCT:
                continue
        else:
            if lc > 0 and ((low - lc) / low * 100.0) <= CIRCUIT_BUFFER_PCT:
                continue

        move_adr = abs(chg_pct) / adr_pct
        range_pct = (high - low) / prev_close * 100.0 if has_hl and high >= low else 0.0
        range_adr = range_pct / adr_pct
        atp_ok = has_atp and ((ltp >= atp) if is_long else (ltp <= atp))
        runway_ok, runway_note = check_level_runway(is_long, high, low, pdh, pdl, is_orb_window)

        row_ts = pd.to_datetime(row.get("last_candle_date"), errors="coerce")
        if pd.isna(row_ts):
            row_stale_date = "Unknown"
        elif row_ts.normalize() < expected_ts:
            row_stale_date = row_ts.strftime("%d %b")
        else:
            row_stale_date = ""

        entry = {
            "symbol": row["symbol"],
            "industry": row.get("industry", "Unknown"),
            "ltp": ltp,
            "prev_close": prev_close,
            "chg_pct": chg_pct,
            "tod_rvol": tod_rvol,
            "adr_pct": adr_pct,
            "move_adr": move_adr,
            "range_adr": range_adr,
            "turnover_cr": turnover / 1e7,
            "atp": atp,
            "has_atp": has_atp,
            "has_hl": has_hl,
            "high": high,
            "low": low,
            "uc": uc,
            "lc": lc,
            "pdh": pdh,
            "pdl": pdl,
            "stale_date": row_stale_date,
            "runway_note": runway_note,
            "core_ok": False,
            "reject_reason": "",
        }

        core_ok = (
            turnover >= MIN_TURNOVER_INR
            and adr_pct >= MIN_ADR_PCT
            and tod_rvol >= MIN_TOD_RVOL
            and MIN_ABS_CHG_PCT <= abs(chg_pct) <= MAX_ABS_CHG_PCT
        )
        entry["core_ok"] = core_ok

        if core_ok:
            fail_pairs: list[tuple[str, str]] = []
            if REQUIRE_ATP_ALIGNMENT and not atp_ok:
                fail_pairs.append(("ATP", "ATP missing" if not has_atp else "ATP conflict"))
            if not runway_ok:
                fail_pairs.append(("PDH/PDL-Wall", runway_note))
            if move_adr > MAX_MOVE_ADR_RATIO:
                fail_pairs.append(("ADR-Move", f"Move {move_adr:.2f}x ADR"))
            if enforce_orb_width and (not has_hl or range_adr > MAX_ORB_ADR_RATIO):
                orb_msg = "H/L missing" if not has_hl else f"ORB {range_adr:.2f}x ADR"
                fail_pairs.append(("ORB-Width", orb_msg))

            if not fail_pairs:
                passed.append(entry)
            else:
                # Count each dropped stock once under its primary failure key
                drop_counts[fail_pairs[0][0]] += 1
                entry["reject_reason"] = ", ".join(msg for _, msg in fail_pairs)
                runners_up.append(entry)

                # Surface clean, aligned, unobstructed stretched leaders for VWAP pullback watch
                only_stretched = has_hl and all(k in ("ADR-Move", "ORB-Width") for k, _ in fail_pairs)
                if only_stretched and has_atp:
                    vwap_watch_pool.append(entry)
        elif turnover >= MIN_TURNOVER_INR and 0.75 <= abs(chg_pct) <= MAX_ABS_CHG_PCT:
            core_misses = []
            if adr_pct < MIN_ADR_PCT:
                core_misses.append(f"ADR < {MIN_ADR_PCT}%")
            if tod_rvol < MIN_TOD_RVOL:
                core_misses.append(f"RVOL < {MIN_TOD_RVOL}x")
            if abs(chg_pct) < MIN_ABS_CHG_PCT:
                core_misses.append(f"Chg < {MIN_ABS_CHG_PCT}%")
            entry["reject_reason"] = ", ".join(core_misses) or "Core filter"
            runners_up.append(entry)

    passed.sort(key=lambda x: x["tod_rvol"], reverse=True)
    vwap_watch_pool.sort(key=lambda x: x["tod_rvol"], reverse=True)
    runners_up.sort(key=lambda x: (0 if x["core_ok"] else 1, -x["tod_rvol"]))

    selected, sector_skipped = select_diversified(passed, TOP_N, MAX_PER_INDUSTRY)
    drop_counts["Sector-dup"] = sector_skipped

    vwap_watch, _ = select_diversified(vwap_watch_pool, VWAP_WATCH_N, MAX_PER_INDUSTRY)
    vwap_syms = {r["symbol"] for r in vwap_watch}
    runners_up_clean = [r for r in runners_up if r["symbol"] not in vwap_syms]

    equities_fetched = len(quotes) - (1 if benchmark_fetched else 0)
    msg = format_alert(
        scan_dt=scan_dt,
        benchmark=benchmark_info,
        selected=selected,
        total_qualified=len(passed),
        vwap_watch=vwap_watch,
        runners_up=runners_up_clean[:3],
        drop_counts=drop_counts,
        total_fetched=max(equities_fetched, 0),
        unfetched_count=len(unfetched),
        pdh_date_str=pdh_date_str,
        stale_count=stale_count,
        total_baseline=total_baseline,
        rvol_aligned=rvol_aligned_any,
        is_orb_window=is_orb_window,
    )
    print(msg)
    send_telegram(msg)
    print("Telegram alert sent successfully.")
    # Intentionally not calling terminateSession() to avoid logging out other scripts sharing this client ID.


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        try:
            send_telegram(
                f"❌ <b>Morning Scanner Failed</b> ({datetime.now(IST).strftime('%H:%M IST')}):\n"
                f"<code>{html.escape(str(err)[:600])}</code>"
            )
        except Exception as tg_err:
            print(f"Could not send Telegram failure alert: {tg_err}", file=sys.stderr)
        sys.exit(1)
