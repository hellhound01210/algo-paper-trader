import argparse
import html
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

from orvwb_bot import (
    IST,
    MAX_SHARE_PRICE,
    MAX_SPLIT_GAP,
    MAX_WATCHLIST_STOCKS,
    MIN_SHARE_PRICE,
    SCREENER_FILE,
    _extract_error_code,
    fetch_5m_candles,
    get_angel_session,
    load_token_map,
    resolve_token,
)

BASELINE_FILE = "ORVWB_TOD_Baselines.csv"
HISTORY_FILE = "ORVWB_Screener_History.csv"

# Static Baseline Gates (20-session EOD filter)
BASELINE_FETCH_CAL_DAYS = 40   # ~25-28 trading sessions; trims cleanly to last 20 valid days
BASELINE_SESSIONS = 20
MIN_BASELINE_SESSIONS = 12
MIN_BARS_PER_DAY = 60          # Excludes Muhurat / half-day anomalies
MIN_DAILY_TURNOVER_CR = 50.0   # 20d median daily traded value floor (₹50 Cr)
MIN_ADR_PCT = 2.0              # 20d median daily range floor (% of open)

# Live Morning Scan Gates (09:30 IST snapshot)
MIN_MORNING_TURNOVER_CR = 5.0  # Live rupee turnover floor at 09:30 IST (scales with elapsed mins)
MAX_SCALED_TURNOVER_CR = 15.0  # Cap on time-scaled turnover floor
MIN_TRVOL = 1.50               # Clock-normalized Time-of-Day Relative Volume floor
MIN_DAY_RANGE_PCT = 0.15       # Skips frozen / circuit-locked stocks
MAX_ADR_USED_RATIO = 0.75      # Exhaustion guard: skips stocks that burned >75% of 20d ADR early
SCAN_CUTOFF_HHMM = "10:15"     # Hard cutoff to prevent late-day runs overwriting morning CSV
QUOTE_BATCH_SIZE = 50          # SmartAPI getMarketData max tokens per request
QUOTE_BATCH_SLEEP_SEC = 1.15   # SmartAPI quote endpoint cap: 1 req/sec

# Cumulative volume checkpoints: (elapsed_minutes_from_0915, last_5m_bar_hhmm, column_name)
TOD_CHECKPOINTS = [
    (5, "09:15", "Vol_0920"),
    (10, "09:20", "Vol_0925"),
    (15, "09:25", "Vol_0930"),
    (20, "09:30", "Vol_0935"),
    (25, "09:35", "Vol_0940"),
    (30, "09:40", "Vol_0945"),
    (45, "09:55", "Vol_1000"),
    (60, "10:10", "Vol_1015"),
    (120, "11:10", "Vol_1115"),
    (240, "13:10", "Vol_1315"),
    (375, "15:25", "Vol_1530"),
]

# Full Liquid NSE Institutional Universe (corrected symbols: TMPV, HINDPETRO; excludes >₹15k SHREECEM)
INSTITUTIONAL_UNIVERSE = [
    # Commodities, Exchanges & Capital Markets
    "MCX", "CDSL", "BSE", "ANGELONE", "CAMS", "KFINTECH", "IEX", "MANAPPURAM", "MUTHOOTFIN",
    # Metals & Mining
    "VEDL", "JINDALSTEL", "TATASTEEL", "HINDALCO", "JSWSTEEL", "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO",
    # Banking & PSU Grinders
    "SBIN", "ICICIBANK", "HDFCBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB",
    "CANBK", "UNIONBANK", "IDFCFIRSTB", "FEDERALBNK", "AUBANK", "BANDHANBNK", "RBLBANK", "KARURVYSYA",
    # NBFCs, Insurance & Asset Management
    "BAJAJFINSV", "BAJFINANCE", "CHOLAFIN", "HDFCAMC", "SHRIRAMFIN", "PFC", "RECLTD",
    "IRFC", "HUDCO", "LICHSGFIN", "LTF", "M&MFIN", "POONAWALLA", "SBICARD", "SBILIFE", "HDFCLIFE", "ICICIPRULI",
    # Defense, Aerospace & Heavy Engineering
    "HAL", "BEL", "BHEL", "MAZDOCK", "COCHINSHIP", "BDL", "PARAS", "DATAPATTNS", "BEML",
    # Energy, Power & Oil/Gas
    "RELIANCE", "ONGC", "NTPC", "POWERGRID", "COALINDIA", "TATAPOWER", "ADANIPOWER", "ADANIGREEN",
    "ADANIENSOL", "JSWENERGY", "NHPC", "SJVN", "TORNTPOWER", "CESC", "BPCL", "HINDPETRO", "IOC", "GAIL", "PETRONET", "IGL",
    # Retail, Consumer & New-Age Tech
    "TRENT", "ETERNAL", "NYKAA", "PAYTM", "POLICYBZR", "DELHIVERY", "TITAN", "DMART", "INDHOTEL",
    "JUBLFOOD", "DEVYANI", "VBL", "GODREJCP", "DABUR", "MARICO", "COLPAL", "ITC", "HINDUNILVR", "NESTLEIND", "TATACONSUM",
    # EMS, Cables & Industrials
    "DIXON", "KAYNES", "AMBER", "SYRMA", "POLYCAB", "KEI", "HAVELLS", "VOLTAS", "BLUESTARCO",
    "CUMMINSIND", "SIEMENS", "ABB", "CGPOWER", "THERMAX", "ASTRAL", "SUPREMEIND", "PIIND",
    # Infrastructure, Ports & Real Estate
    "LT", "ADANIENT", "ADANIPORTS", "DLF", "GODREJPROP", "LODHA", "PRESTIGE", "OBEROIRLTY",
    "PHOENIXLTD", "NCC", "IRCON", "RVNL", "IRB", "GMRAIRPORT", "CONCOR", "ULTRACEMCO", "AMBUJACEM",
    # Automobiles & EV Supply Chain
    "TMPV", "M&M", "MARUTI", "BAJAJ-AUTO", "TVSMOTOR", "EICHERMOT", "HEROMOTOCO",
    "ASHOKLEY", "BHARATFORG", "SONACOMS", "MOTHERSON", "EXIDEIND", "ARE&M", "BALKRISIND", "APOLLOTYRE",
    # IT, Software & Telecom
    "BHARTIARTL", "INDUSTOWER", "TATACOMM", "PERSISTENT", "COFORGE", "TCS", "INFY",
    "HCLTECH", "WIPRO", "TECHM", "LTIM", "MPHASIS", "KPITTECH", "TATAELXSI", "OFSS", "CYIENT",
    # Pharma & Healthcare
    "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA", "BIOCON", "ZYDUSLIFE",
    "TORNTPHARM", "ALKEM", "LAURUSLABS", "GRANULES", "APOLLOHOSP", "MAXHEALTH", "FORTIS", "SYNGENE",
]
INSTITUTIONAL_UNIVERSE = list(dict.fromkeys(INSTITUTIONAL_UNIVERSE))


def _to_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def send_telegram_alert(msg: str):
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id:
        print("Screener Telegram alert skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": msg, "parse_mode": "HTML"}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"Screener Telegram alert skipped: HTTP {e.code} | {body}")
    except Exception as e:
        print(f"Screener Telegram alert skipped: {e}")


def build_tod_baselines():
    """Job A (Off-Hours): Builds 20-session median Turnover, ADR%, and TOD volume curve via single 5m fetch/stock."""
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    drop_today = (now_ist.weekday() < 5) and (now_ist.strftime("%H:%M") < "15:35")

    print(f"=== Job A: Building 20d Median TOD Baselines for {len(INSTITUTIONAL_UNIVERSE)} NSE Stocks ===")
    smart_api = get_angel_session()
    scrip_df = load_token_map()

    rows = []
    skipped_filters = 0
    missing_data = 0

    for idx, sym in enumerate(INSTITUTIONAL_UNIVERSE, 1):
        token = resolve_token(scrip_df, {"symbol": sym, "exchange": "NSE", "token": None})
        if not token:
            missing_data += 1
            continue

        candles = fetch_5m_candles(
            smart_api, "NSE", token, days_back=BASELINE_FETCH_CAL_DAYS, drop_unclosed=True
        )
        if candles.empty:
            missing_data += 1
            continue

        day_records = []
        prev_day_close = None
        grouped_days = sorted(candles.groupby(candles.index.date), key=lambda x: x[0])

        for d, day_df in grouped_days:
            d_str = str(d)
            if drop_today and d_str >= today_str:
                continue
            if len(day_df) < MIN_BARS_PER_DAY:
                continue

            day_open = float(day_df["Open"].iloc[0])
            day_close = float(day_df["Close"].iloc[-1])

            # Split / corporate-action gap filter inside baseline window
            if prev_day_close is not None and prev_day_close > 0:
                if abs(day_open / prev_day_close - 1.0) > MAX_SPLIT_GAP:
                    prev_day_close = day_close
                    continue
            prev_day_close = day_close

            or_bars = day_df.between_time("09:15", "09:25")
            if len(or_bars) < 3:
                continue

            day_high = float(day_df["High"].max())
            day_low = float(day_df["Low"].min())
            day_vol = float(day_df["Volume"].sum())
            if day_open <= 0 or day_close <= 0 or day_vol <= 0:
                continue

            hlc3 = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
            day_turnover_cr = float((hlc3 * day_df["Volume"]).sum() / 1e7)
            day_adr_pct = ((day_high - day_low) / day_open) * 100.0

            rec = {
                "Date": d_str,
                "High": day_high,
                "Low": day_low,
                "Close": day_close,
                "Turnover_Cr": day_turnover_cr,
                "ADR_Pct": day_adr_pct,
            }
            for _, cutoff_hhmm, col_name in TOD_CHECKPOINTS:
                rec[col_name] = float(day_df.between_time("09:15", cutoff_hhmm)["Volume"].sum())
            day_records.append(rec)

        if len(day_records) < MIN_BASELINE_SESSIONS:
            missing_data += 1
            continue

        ddf = pd.DataFrame(day_records).sort_values("Date").tail(BASELINE_SESSIONS)
        last_row = ddf.iloc[-1]
        last_close = float(last_row["Close"])
        med_turnover_cr = float(ddf["Turnover_Cr"].median())
        med_adr_pct_20d = float(ddf["ADR_Pct"].median())
        vol_0930 = float(ddf["Vol_0930"].median())

        if (
            last_close < MIN_SHARE_PRICE
            or last_close > MAX_SHARE_PRICE
            or med_turnover_cr < MIN_DAILY_TURNOVER_CR
            or med_adr_pct_20d < MIN_ADR_PCT
            or vol_0930 <= 0
        ):
            skipped_filters += 1
        else:
            out_row = {
                "Symbol": sym,
                "Ticker": f"{sym}.NSE",
                "Token": str(token),
                "Last_Close": round(last_close, 2),
                "PDH": round(float(last_row["High"]), 2),
                "PDL": round(float(last_row["Low"]), 2),
                "Med_Daily_Turnover_Cr": round(med_turnover_cr, 2),
                "Med_ADR_Pct_20d": round(med_adr_pct_20d, 2),
                "Sessions_Used": len(ddf),
                "Baseline_Date": str(last_row["Date"]),
            }
            for _, _, col_name in TOD_CHECKPOINTS:
                out_row[col_name] = round(float(ddf[col_name].median()), 1)
            rows.append(out_row)

        if idx % 25 == 0 or idx == len(INSTITUTIONAL_UNIVERSE):
            print(
                f"  Baseline progress: {idx}/{len(INSTITUTIONAL_UNIVERSE)} "
                f"(eligible: {len(rows)} | filtered: {skipped_filters} | missing: {missing_data})"
            )

    if not rows:
        print("⚠️ No symbols passed baseline builder; preserving existing baseline CSV.")
        sys.exit(1)

    base_df = pd.DataFrame(rows).sort_values(
        by=["Med_Daily_Turnover_Cr", "Med_ADR_Pct_20d"], ascending=[False, False]
    )
    base_df.to_csv(BASELINE_FILE, index=False)
    print(f"Saved {BASELINE_FILE} with {len(base_df)} liquid, volatile NSE stocks!")


def _fetch_quote_chunk(smart_api, batch: list[str], start_label: str) -> tuple[dict, list[str]]:
    fetched_map = {}
    unfetched_tokens = []
    for attempt in range(4):
        try:
            if attempt > 0:
                time.sleep(1.5 + attempt * 1.5)
            res = smart_api.getMarketData("FULL", {"NSE": batch})
            if isinstance(res, dict) and (res.get("status") or res.get("success")) and res.get("data"):
                data = res["data"]
                for item in data.get("fetched") or []:
                    tok = str(item.get("symbolToken") or "").strip()
                    if tok:
                        fetched_map[tok] = item
                for item in data.get("unfetched") or []:
                    tok = str(item.get("symbolToken") or "").strip()
                    if tok:
                        unfetched_tokens.append(tok)
                return fetched_map, unfetched_tokens
            err_code = _extract_error_code(res)
            if err_code in ("AB1004", "AB1010", "AB1021", "AB2001"):
                time.sleep(2.5 + attempt * 1.5)
            else:
                print(f"Quote chunk retry {attempt + 1} ({start_label}): {res}")
        except Exception as e:
            print(f"Quote chunk exception {attempt + 1} ({start_label}): {e}")
            time.sleep(1.5)
    return fetched_map, list(batch)


def fetch_full_quotes_batched(smart_api, tokens: list[str]) -> dict:
    """Fetches SmartAPI FULL quotes in batches of 50 tokens at <= 1 req/sec with unfetched retry."""
    quotes = {}
    retry_queue = []

    for start in range(0, len(tokens), QUOTE_BATCH_SIZE):
        if start > 0:
            time.sleep(QUOTE_BATCH_SLEEP_SEC)
        batch = tokens[start : start + QUOTE_BATCH_SIZE]
        got, missed = _fetch_quote_chunk(smart_api, batch, f"batch_{start}")
        quotes.update(got)
        retry_queue.extend(missed)

    # Single clean retry pass for any unfetched tokens
    retry_queue = [t for t in dict.fromkeys(retry_queue) if t not in quotes]
    if retry_queue:
        print(f"Retrying {len(retry_queue)} unfetched tokens after 1.5s backoff...")
        time.sleep(1.5)
        still_missing = []
        for start in range(0, len(retry_queue), QUOTE_BATCH_SIZE):
            if start > 0:
                time.sleep(QUOTE_BATCH_SLEEP_SEC)
            batch = retry_queue[start : start + QUOTE_BATCH_SIZE]
            got, missed = _fetch_quote_chunk(smart_api, batch, f"retry_{start}")
            quotes.update(got)
            still_missing.extend(missed)
        still_missing = [t for t in dict.fromkeys(still_missing) if t not in quotes]
        if still_missing:
            print(f"⚠️ {len(still_missing)} tokens remained unfetched: {still_missing[:10]}")

    return quotes


def wait_until_scan_time(target_hhmmss: str = "09:30:05"):
    """Sleeps cleanly if cron or manual trigger fires between 08:30:00 and target_hhmmss IST."""
    h, m, s = [int(x) for x in target_hhmmss.split(":")]
    while True:
        now_ist = datetime.now(IST)
        if now_ist.weekday() >= 5:
            return
        target_dt = now_ist.replace(hour=h, minute=m, second=s, microsecond=0)
        early_guard = now_ist.replace(hour=8, minute=30, second=0, microsecond=0)
        if early_guard <= now_ist < target_dt:
            rem = (target_dt - now_ist).total_seconds()
            print(f"[{now_ist.strftime('%H:%M:%S')} IST] Waiting {rem:.1f}s for {target_hhmmss} IST snapshot...")
            time.sleep(min(rem, 20.0))
        else:
            return


def _quotes_match_today(quotes: dict, snap_ist: datetime) -> tuple[bool, str]:
    """Detects NSE holidays by verifying non-zero volume AND today's exchFeedTime when available."""
    nonzero_vols = sum(1 for q in quotes.values() if _to_float(q.get("tradeVolume")) > 0)
    min_needed = max(5, int(0.10 * len(quotes)))
    if nonzero_vols < min_needed:
        return False, f"only {nonzero_vols}/{len(quotes)} stocks have non-zero volume"

    today_feed_prefix = snap_ist.strftime("%d-%b-%Y").lower()  # SmartAPI format: "09-Dec-2026 09:30:05"
    feed_dates_seen = []
    today_matches = 0
    for q in quotes.values():
        ft = str(q.get("exchFeedTime") or "").strip()
        if ft:
            feed_dates_seen.append(ft)
            if ft.lower().startswith(today_feed_prefix):
                today_matches += 1

    if feed_dates_seen and today_matches < min_needed:
        sample_ft = feed_dates_seen[0]
        return False, f"stale holiday/prior-day feed timestamps (sample: {sample_ft}, expected: {today_feed_prefix})"

    return True, "ok"


def append_screener_history(res_df: pd.DataFrame):
    """Appends PASS rows with Rank to an immutable daily history CSV for backtest parity."""
    pass_df = res_df[res_df["Quality_Gate"] == "PASS"].copy()
    if pass_df.empty:
        return
    pass_df.insert(2, "Rank", np.arange(1, len(pass_df) + 1))

    if os.path.exists(HISTORY_FILE):
        try:
            old_hist = pd.read_csv(HISTORY_FILE)
            combined = pd.concat([old_hist, pass_df], ignore_index=True)
        except Exception:
            combined = pass_df
    else:
        combined = pass_df

    combined = combined.drop_duplicates(subset=["Scan_Date", "Ticker"], keep="last")
    combined = combined.sort_values(by=["Scan_Date", "Rank", "Ticker"]).reset_index(drop=True)
    combined.to_csv(HISTORY_FILE, index=False)
    print(f"Updated {HISTORY_FILE} (total historical PASS rows: {len(combined)}).")


def send_live_screener_telegram(
    res_df: pd.DataFrame,
    scan_date: str,
    scan_time: str,
    universe_size: int,
    req_turnover_cr: float,
):
    passed = res_df[res_df["Quality_Gate"] == "PASS"].head(MAX_WATCHLIST_STOCKS)
    lines = [
        f"⚡ <b>ORVWB Live T-RVOL Screener ({html.escape(scan_date)} | {html.escape(scan_time)} IST)</b>",
        f"• <b>Eligible Pool:</b> {universe_size} NSE (20d Med ≥ ₹{MIN_DAILY_TURNOVER_CR:.0f}Cr, ADR ≥ {MIN_ADR_PCT:.1f}%)",
        f"• <b>Live Gates:</b> T-RVOL ≥ {MIN_TRVOL:.2f}x | Flow ≥ ₹{req_turnover_cr:.1f}Cr | ADR Used ≤ {int(MAX_ADR_USED_RATIO*100)}%",
    ]

    if passed.empty:
        lines.append("\n⏸️ <b>Stand-Down:</b> 0 stocks cleared live T-RVOL &amp; liquidity gates today.")
    else:
        lines.append(f"\n<b>Top {len(passed)} In-Play Leaders (Cap: {MAX_WATCHLIST_STOCKS}):</b>")
        for idx, (_, r) in enumerate(passed.iterrows(), 1):
            lines.append(
                f"{idx}. <code>{html.escape(str(r['Ticker']))}</code>: "
                f"<b>{r['T_RVOL']:.2f}x</b> | ₹{r['Morning_Turnover_Cr']:.1f}Cr | "
                f"ADR {r['Med_ADR_Pct_20d']:.1f}% ({int(round(r['ADR_Used_Ratio']*100))}% used) | "
                f"LTP ₹{r['LTP']:,.1f}"
            )

    send_telegram_alert("\n".join(lines))


def run_live_trvol_scan(
    wait_for_open: bool = True,
    target_time: str = "09:30:05",
    dry_run: bool = False,
):
    """Job B (09:30 IST): Snaps live quotes in 2-3 calls, computes clock-interpolated T-RVOL, writes CSV."""
    if not os.path.exists(BASELINE_FILE):
        print(f"❌ {BASELINE_FILE} not found. Run `python orvwb_screener.py --mode baseline` first.")
        sys.exit(1)

    base_df = pd.read_csv(BASELINE_FILE, dtype={"Token": str})
    base_df["Token"] = base_df["Token"].astype(str).str.strip()
    if base_df.empty:
        print(f"❌ {BASELINE_FILE} is empty.")
        sys.exit(1)

    if wait_for_open and not dry_run:
        wait_until_scan_time(target_time)

    now_check = datetime.now(IST)
    if not dry_run:
        if now_check.weekday() >= 5:
            print(f"⚠️ Weekend run ({now_check.strftime('%Y-%m-%d %H:%M')} IST) without --dry-run. Preserving CSV.")
            return
        if now_check.strftime("%H:%M") > SCAN_CUTOFF_HHMM:
            print(
                f"⚠️ Past morning scan cutoff ({now_check.strftime('%H:%M')} > {SCAN_CUTOFF_HHMM} IST). "
                "Refusing to overwrite morning CSV (use --dry-run for afternoon testing)."
            )
            return

    print(f"=== Job B: Live T-RVOL Scan across {len(base_df)} Baseline NSE Stocks (dry_run={dry_run}) ===")
    smart_api = get_angel_session()
    tokens = base_df["Token"].tolist()
    quotes = fetch_full_quotes_batched(smart_api, tokens)

    snap_ist = datetime.now(IST)
    scan_date = snap_ist.strftime("%Y-%m-%d")
    scan_time = snap_ist.strftime("%H:%M:%S")

    if not quotes:
        print("⚠️ No live quotes returned from SmartAPI; preserving existing screener CSV.")
        sys.exit(1)

    if not dry_run:
        is_live_today, reason = _quotes_match_today(quotes, snap_ist)
        if not is_live_today:
            print(f"⚠️ Skipping live scan ({reason}). Preserving existing CSV.")
            return

    market_open = snap_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    raw_elapsed = (snap_ist - market_open).total_seconds() / 60.0
    if raw_elapsed < 1.0 and not dry_run:
        print(f"⚠️ Snapshot taken before 09:16 IST ({scan_time}). Preserving CSV.")
        return
    elapsed_min = float(np.clip(raw_elapsed if raw_elapsed >= 1.0 else 375.0, 1.0, 375.0))
    req_turnover_cr = round(
        min(MAX_SCALED_TURNOVER_CR, MIN_MORNING_TURNOVER_CR * (max(elapsed_min, 5.0) / 15.0)), 2
    )

    xp = np.array([0.0] + [float(m) for m, _, _ in TOD_CHECKPOINTS], dtype=float)
    cp_cols = [col for _, _, col in TOD_CHECKPOINTS]

    rows = []
    for _, b in base_df.iterrows():
        q = quotes.get(b["Token"])
        if not q:
            continue

        ltp = _to_float(q.get("ltp"))
        open_px = _to_float(q.get("open"))
        high_px = _to_float(q.get("high"))
        low_px = _to_float(q.get("low"))
        avg_px = _to_float(q.get("avgPrice"))
        trade_vol = _to_float(q.get("tradeVolume"))
        if ltp <= 0 or open_px <= 0 or high_px <= 0 or low_px <= 0 or trade_vol <= 0:
            continue

        fp = np.array([0.0] + [float(b[c]) for c in cp_cols], dtype=float)
        expected_vol = float(np.interp(elapsed_min, xp, fp))
        if expected_vol <= 0:
            continue

        t_rvol = trade_vol / expected_vol
        val_px = avg_px if avg_px > 0 else ltp
        morning_turnover_cr = (trade_vol * val_px) / 1e7
        day_range_pct = ((high_px - low_px) / open_px) * 100.0
        med_adr_pct_20d = float(b["Med_ADR_Pct_20d"])
        adr_used_ratio = (day_range_pct / med_adr_pct_20d) if med_adr_pct_20d > 0 else 9.99
        last_close = float(b["Last_Close"])
        gap_pct = abs(open_px / last_close - 1.0) if last_close > 0 else 0.0

        quality_pass = (
            (MIN_SHARE_PRICE <= ltp <= MAX_SHARE_PRICE)
            and (morning_turnover_cr >= req_turnover_cr)
            and (t_rvol >= MIN_TRVOL)
            and (day_range_pct >= MIN_DAY_RANGE_PCT)
            and (adr_used_ratio <= MAX_ADR_USED_RATIO)
            and (gap_pct <= MAX_SPLIT_GAP)
        )

        rows.append({
            "Scan_Date": scan_date,
            "Scan_Time_IST": scan_time,
            "Ticker": str(b["Ticker"]),
            "Quality_Gate": "PASS" if quality_pass else "REJECT",
            "T_RVOL": round(t_rvol, 2),
            "Morning_Turnover_Cr": round(morning_turnover_cr, 2),
            "Req_Turnover_Cr": req_turnover_cr,
            "Med_Daily_Turnover_Cr": round(float(b["Med_Daily_Turnover_Cr"]), 1),
            "Med_ADR_Pct_20d": round(med_adr_pct_20d, 2),
            "Day_Range_Pct": round(day_range_pct, 2),
            "ADR_Used_Ratio": round(adr_used_ratio, 3),
            "LTP": round(ltp, 2),
            "Cum_Vol_Live": int(round(trade_vol)),
            "Expected_Vol_TOD": int(round(expected_vol)),
        })

    if not rows:
        print("⚠️ No valid live quote rows evaluated; preserving existing screener CSV.")
        return

    res_df = pd.DataFrame(rows)
    res_df["Gate_Rank"] = (res_df["Quality_Gate"] == "PASS").astype(int)
    res_df = (
        res_df.sort_values(
            by=["Gate_Rank", "T_RVOL", "Morning_Turnover_Cr"],
            ascending=[False, False, False],
        )
        .drop(columns=["Gate_Rank"])
        .reset_index(drop=True)
    )

    pass_cnt = int((res_df["Quality_Gate"] == "PASS").sum())
    print(
        f"Scan complete at {scan_time} IST (elapsed={elapsed_min:.1f}m | req_flow=₹{req_turnover_cr:.2f}Cr): "
        f"{pass_cnt} PASS / {len(res_df)} evaluated."
    )
    for _, r in res_df[res_df["Quality_Gate"] == "PASS"].head(MAX_WATCHLIST_STOCKS).iterrows():
        print(
            f"  PASS {r['Ticker']:14s} | T-RVOL: {r['T_RVOL']:5.2f}x | Flow: ₹{r['Morning_Turnover_Cr']:6.1f}Cr | "
            f"ADR: {r['Med_ADR_Pct_20d']:.1f}% ({r['ADR_Used_Ratio']*100:4.0f}% used) | LTP: ₹{r['LTP']:.1f}"
        )

    if dry_run:
        print("Dry-run enabled: skipped CSV writes and Telegram broadcast.")
        return

    res_df.to_csv(SCREENER_FILE, index=False)
    print(f"Saved {SCREENER_FILE}.")
    append_screener_history(res_df)
    send_live_screener_telegram(res_df, scan_date, scan_time, len(base_df), req_turnover_cr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ORVWB Live T-RVOL & Median TOD Baseline Screener")
    parser.add_argument(
        "--mode",
        choices=["baseline", "live-scan"],
        default="live-scan",
        help="baseline = off-hours 20d median builder | live-scan = 09:30 IST live T-RVOL ranker",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Skip waiting until 09:30:05 IST during live-scan",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate quotes and print to console without writing CSVs or sending Telegram",
    )
    parser.add_argument(
        "--target-time",
        default="09:30:05",
        help="Target IST snapshot time HH:MM:SS when waiting (default: 09:30:05)",
    )
    args = parser.parse_args()

    if args.mode == "baseline":
        build_tod_baselines()
    else:
        run_live_trvol_scan(
            wait_for_open=not args.no_wait,
            target_time=args.target_time,
            dry_run=args.dry_run,
        )
