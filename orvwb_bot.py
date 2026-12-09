import html
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyotp
from SmartApi import SmartConnect

LEDGER_FILE = "ORVWB_v6_Elite_Ledger.csv"
TRVOL_LEDGER_FILE = "ORVWB_TRVOL_Paper_Ledger.csv"
SCREENER_FILE = "ORVWB_Screener_Ranked.csv"
IST = timezone(timedelta(hours=5, minutes=30))
LOOKBACK_DAYS = 99
TRVOL_WARMUP_DAYS = 35     # ~22-25 trading sessions for causal TOD-RVOL entry bar warmup (single API call)
MIN_SHARE_PRICE = 100.0
MAX_SHARE_PRICE = 15000.0  # Ensures >= 3 shares on ₹50k for a valid 35/65 TP1 split
MAX_SPLIT_GAP = 0.25       # Guard against unadjusted corporate-action / split jumps

# Separate paper-trading start dates so T-RVOL metrics stay clean from Day 1
PAPER_TRADE_START_DATE = "2026-11-10"
TRVOL_PAPER_START_DATE = "2026-12-10"

# Master Switch: Keep False during shadow-live paper trading
LIVE_ORDER_EXECUTION = False

# Realistic Friction & Capital Settings (2026 NSE CAS & Angel One MIS Compliant)
CAPITAL_PER_TRADE = 100000.0
LIVE_START_CAPITAL_1X = 50000.0
MAX_DAILY_TRADES_CAP = 1
MAX_WATCHLIST_STOCKS = 10
SLIPPAGE_PER_SIDE = 0.0005    # 0.05% per side = 0.10% round-trip slippage
POLL_DELAY_SECONDS = 15       # Wait 15s after each 5m candle close so Angel One finalizes OHLCV
ENTRY_END_BAR_HHMM = "10:15"  # Last 5m entry bar is 10:15-10:20 IST (09:30-10:20 window)
EOD_EXIT_BAR_HHMM = "14:55"   # 14:55 5m bar closes at 15:00 IST (ahead of Angel One 3:05-3:10 PM CAS cutoff)

# Fallback Institutional Portfolio (used ONLY if ORVWB_Screener_Ranked.csv is missing/unreadable)
DEFAULT_WATCHLIST = [
    {"symbol": "POLICYBZR", "exchange": "NSE", "token": None},
    {"symbol": "MCX", "exchange": "NSE", "token": None},
    {"symbol": "JINDALSTEL", "exchange": "NSE", "token": None},
    {"symbol": "VEDL", "exchange": "NSE", "token": None},
    {"symbol": "LAURUSLABS", "exchange": "NSE", "token": None},
    {"symbol": "SHRIRAMFIN", "exchange": "NSE", "token": None},
    {"symbol": "HDFCAMC", "exchange": "NSE", "token": None},
    {"symbol": "BHARTIARTL", "exchange": "NSE", "token": None},
    {"symbol": "CDSL", "exchange": "NSE", "token": None},
    {"symbol": "TRENT", "exchange": "NSE", "token": None},
]

# Runtime state populated by init_watchlist() (no import-time side effects)
WATCHLIST: list = []
WATCHLIST_SOURCE: str = "Uninitialized"
WATCHLIST_RANK: dict = {}
IS_TRVOL_MODE: bool = False
SCAN_TIME_IST: str = ""

PSU_GRINDERS = ["SBIN", "BANKBARODA", "PNB", "CANBK", "NTPC", "POWERGRID", "COALINDIA"]

CONVICTION_CAP_MAP = {0: 70000.0, 1: 85000.0, 2: 115000.0, 3: 135000.0}
CONVICTION_LABEL_MAP = {
    0: "Tier C (0.70x)",
    1: "Tier B (0.85x)",
    2: "Tier A (1.15x)",
    3: "Tier A+ (1.35x)",
}
TIER_PRIORITY_MAP = {
    "Tier A+ (1.35x)": 1,
    "Tier A (1.15x)": 2,
    "Tier B (0.85x)": 3,
    "Tier C (0.70x)": 4,
}


def get_active_ledger_file(is_trvol_mode: bool | None = None) -> str:
    mode = IS_TRVOL_MODE if is_trvol_mode is None else is_trvol_mode
    return TRVOL_LEDGER_FILE if mode else LEDGER_FILE


def get_active_paper_start_date(is_trvol_mode: bool | None = None) -> str:
    mode = IS_TRVOL_MODE if is_trvol_mode is None else is_trvol_mode
    return TRVOL_PAPER_START_DATE if mode else PAPER_TRADE_START_DATE


def compute_causal_entry_start_hhmm(scan_time_str: str) -> str:
    """Returns earliest 5m bar HH:MM whose close time (bar + 5m) is strictly after scan_time_str."""
    if not scan_time_str or str(scan_time_str).strip().lower() == "nan":
        return "09:30"
    try:
        parts = [int(p) for p in str(scan_time_str).strip().split(":")]
        scan_sec = parts[0] * 3600 + parts[1] * 60 + (parts[2] if len(parts) > 2 else 0)
    except Exception:
        return "09:30"

    # 09:30 bar closes at 09:35:00 -> valid only if scan completed strictly before 09:35:00
    for total_min in range(9 * 60 + 30, 10 * 60 + 20, 5):
        bar_close_sec = (total_min + 5) * 60
        if bar_close_sec > scan_sec:
            return f"{total_min // 60:02d}:{total_min % 60:02d}"
    return "99:99"  # Scan occurred after entry window closed


def load_dynamic_watchlist(
    default_list: list,
    max_stocks: int = MAX_WATCHLIST_STOCKS,
    allow_stale: bool = False,
) -> tuple[list, str, bool, str]:
    fallback = default_list[:max_stocks]
    if not os.path.exists(SCREENER_FILE):
        return fallback, f"Fallback Default ({len(fallback)} NSE; screener CSV missing)", False, ""
    try:
        scr = pd.read_csv(SCREENER_FILE)
        if scr.empty or "Quality_Gate" not in scr.columns:
            return fallback, f"Fallback Default ({len(fallback)} NSE; invalid screener CSV)", False, ""

        # Live T-RVOL Screener schema (orvwb_screener.py is single source of truth for thresholds)
        if "T_RVOL" in scr.columns:
            now_ist = datetime.now(IST)
            today_str = now_ist.strftime("%Y-%m-%d")
            scan_date = str(scr["Scan_Date"].iloc[0]) if "Scan_Date" in scr.columns else "unknown"
            scan_time_str = (
                str(scr["Scan_Time_IST"].iloc[0]).strip()
                if "Scan_Time_IST" in scr.columns and pd.notna(scr["Scan_Time_IST"].iloc[0])
                else ""
            )

            # Fail closed on weekdays if today's morning T-RVOL scan did not run
            if now_ist.weekday() < 5 and scan_date != today_str and not allow_stale:
                return [], f"T-RVOL Screener STALE ({scan_date} != {today_str}; standing down)", True, ""

            scr_eval = scr.copy()
            scr_eval["_trvol_num"] = pd.to_numeric(scr_eval["T_RVOL"], errors="coerce")
            scr_eval["_flow_num"] = (
                pd.to_numeric(scr_eval["Morning_Turnover_Cr"], errors="coerce").fillna(0.0)
                if "Morning_Turnover_Cr" in scr_eval.columns
                else 0.0
            )
            passed = (
                scr_eval[
                    (scr_eval["Quality_Gate"] == "PASS")
                    & (scr_eval["_trvol_num"].notna())
                    & (scr_eval["Ticker"].astype(str).str.endswith(".NSE"))
                    & (~scr_eval["Ticker"].astype(str).str.startswith("IDEA."))
                ]
                .sort_values(by=["_trvol_num", "_flow_num"], ascending=[False, False])
                .head(max_stocks)
            )
            dynamic_list = []
            for ticker_str in passed["Ticker"].astype(str):
                if "." in ticker_str:
                    sym, exch = ticker_str.split(".", 1)
                    dynamic_list.append({"symbol": sym.strip(), "exchange": exch.strip(), "token": None})
            stale_note = " | STALE-OVERRIDE" if (now_ist.weekday() < 5 and scan_date != today_str) else ""
            time_note = f" @ {scan_time_str}" if scan_time_str else ""
            return (
                dynamic_list,
                f"T-RVOL Screener ({len(dynamic_list)} NSE | {scan_date}{time_note}{stale_note})",
                True,
                scan_time_str,
            )

        # Legacy 99-day audited CSV fallback
        sort_cols = [c for c in ("Composite_Score_INR", "Profit_Factor", "Recent_45d_PnL_INR") if c in scr.columns]
        if not sort_cols:
            sort_cols = ["Profit_Factor"]

        passed = (
            scr[
                (scr["Quality_Gate"] == "PASS")
                & (scr["Profit_Factor"] >= 1.50)
                & (scr["Win_Rate_Pct"] >= 52.5)
                & (scr["Recent_45d_PnL_INR"] > 0)
                & (scr["Recent_30d_PnL_INR"] >= 0)
                & (scr["Ticker"].astype(str).str.endswith(".NSE"))
                & (~scr["Ticker"].astype(str).str.startswith("IDEA."))
            ]
            .sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
            .head(max_stocks)
        )

        dynamic_list = []
        for ticker_str in passed["Ticker"].astype(str):
            if "." in ticker_str:
                sym, exch = ticker_str.split(".", 1)
                dynamic_list.append({"symbol": sym.strip(), "exchange": exch.strip(), "token": None})

        return dynamic_list, f"Legacy Screener CSV ({len(dynamic_list)} NSE)", False, ""
    except Exception as e:
        print(f"⚠️ Error loading dynamic watchlist ({e}). Using fallback watchlist.")
        return fallback, f"Fallback Default ({len(fallback)} NSE; read error)", False, ""


def init_watchlist(allow_stale: bool = False):
    global WATCHLIST, WATCHLIST_SOURCE, WATCHLIST_RANK, IS_TRVOL_MODE, SCAN_TIME_IST
    WATCHLIST, WATCHLIST_SOURCE, IS_TRVOL_MODE, SCAN_TIME_IST = load_dynamic_watchlist(
        DEFAULT_WATCHLIST, max_stocks=MAX_WATCHLIST_STOCKS, allow_stale=allow_stale
    )
    WATCHLIST_RANK = {
        f"{item['symbol']}.{item['exchange']}": idx for idx, item in enumerate(WATCHLIST)
    }


def calculate_angel_one_charges(
    entry_val: float, exit_val: float, side: str = "LONG", exchange: str = "NSE", orders: int = 2
) -> float:
    """
    Exact 2026 Angel One Equity Intraday (MIS) Charges (rounded statutory billing):
    - Brokerage: lower of ₹20 or 0.1% per executed order (min ₹5/order)
    - STT: 0.025% on sell side only, rounded to nearest rupee
    - Exchange Txn: NSE 0.00307%, BSE 0.00375% on total turnover
    - SEBI: 0.0001% (₹10/Cr) on total turnover
    - Stamp Duty: 0.003% on buy side only, rounded to nearest rupee
    - GST: 18% on (Brokerage + Exchange Txn + SEBI)
    """
    turnover = entry_val + exit_val
    if turnover <= 0:
        return 0.0

    b_entry = max(5.0, min(20.0, entry_val * 0.001))
    if orders == 3:
        b_ex1 = max(5.0, min(20.0, (exit_val * 0.35) * 0.001))
        b_ex2 = max(5.0, min(20.0, (exit_val * 0.65) * 0.001))
        brokerage = b_entry + b_ex1 + b_ex2
    else:
        b_exit = max(5.0, min(20.0, exit_val * 0.001))
        brokerage = b_entry + b_exit

    buy_val = entry_val if side == "LONG" else exit_val
    sell_val = exit_val if side == "LONG" else entry_val

    stt = float(round(sell_val * 0.00025))
    exch_rate = 0.0000307 if exchange == "NSE" else 0.0000375
    exch_txn = turnover * exch_rate
    sebi = turnover * 0.000001
    stamp = float(round(buy_val * 0.00003))
    gst = 0.18 * (brokerage + exch_txn + sebi)

    return float(brokerage + stt + exch_txn + sebi + stamp + gst)


def infer_order_count(engine: str, status: str) -> int:
    s = str(status)
    is_eng_a = "Engine A" in str(engine)
    if is_eng_a and ("TP1" in s or "Full TP2" in s):
        return 3
    return 2


def compute_real_trade_pnl(
    entry_price: float,
    per_share_gross: float,
    side: str,
    exchange: str,
    status: str,
    capital: float,
    engine: str = "Engine A (35/65)",
    orders: int | None = None,
) -> float:
    qty = int(capital // entry_price)
    if qty < 1:
        return 0.0

    entry_val = qty * entry_price
    gross_pnl = per_share_gross * qty
    exit_val = max(0.0, (entry_val + gross_pnl) if side == "LONG" else (entry_val - gross_pnl))

    n_orders = orders if orders is not None else infer_order_count(engine, status)
    charges = calculate_angel_one_charges(entry_val, exit_val, side=side, exchange=exchange, orders=n_orders)
    slippage = (entry_val + exit_val) * SLIPPAGE_PER_SIDE
    return round(gross_pnl - charges - slippage, 2)


def merge_ledger_with_paper_lock(
    new_df: pd.DataFrame,
    active_tickers: set,
    today_str: str,
    is_trvol_mode: bool = False,
) -> pd.DataFrame:
    ledger_file = get_active_ledger_file(is_trvol_mode)

    if not os.path.exists(ledger_file):
        if is_trvol_mode and not new_df.empty:
            return new_df[new_df["Date"].astype(str) == today_str].copy()
        return new_df.copy()

    old_df = pd.read_csv(ledger_file)
    if old_df.empty:
        if is_trvol_mode and not new_df.empty:
            return new_df[new_df["Date"].astype(str) == today_str].copy()
        return new_df.copy()

    for col in ("Base_1L_PnL", "Net_PnL_50k_1x", "Net_PnL_Max1_50k", "Conviction", "Orders"):
        if col not in old_df.columns:
            old_df[col] = np.nan

    old_dates = old_df["Date"].astype(str)
    old_is_open = old_df["Status"].astype(str).str.startswith("OPEN")
    open_keys = set(zip(old_dates[old_is_open], old_df.loc[old_is_open, "Ticker"].astype(str)))

    if is_trvol_mode:
        # Never backfill past dates with today's rotating T-RVOL picks, and only overwrite prior OPEN rows if replaced
        if not new_df.empty:
            new_dates = new_df["Date"].astype(str)
            new_pairs = list(zip(new_dates, new_df["Ticker"].astype(str)))
            keep_new_mask = (new_dates == today_str) | pd.Series(
                [p in open_keys for p in new_pairs], index=new_df.index
            )
            filtered_new = new_df[keep_new_mask].copy()
        else:
            filtered_new = pd.DataFrame()

        replaced_keys = (
            set(zip(filtered_new["Date"].astype(str), filtered_new["Ticker"].astype(str)))
            if not filtered_new.empty
            else set()
        )
        old_pairs = list(zip(old_dates, old_df["Ticker"].astype(str)))
        is_replaced_open = old_is_open & pd.Series([p in replaced_keys for p in old_pairs], index=old_df.index)
        kept_old = old_df[(old_dates != today_str) & (~is_replaced_open)].copy()
    else:
        open_dates = set(old_dates[old_is_open])
        is_locked_paper = (old_dates >= PAPER_TRADE_START_DATE) & (old_dates != today_str) & (~old_is_open)
        is_active_backtest = (old_dates < PAPER_TRADE_START_DATE) & (old_df["Ticker"].isin(active_tickers))
        kept_old = old_df[is_locked_paper | is_active_backtest].copy()

        has_locked_paper = (old_dates >= PAPER_TRADE_START_DATE).any()
        if has_locked_paper and not new_df.empty:
            new_dates = new_df["Date"].astype(str)
            allowed_new = (
                (new_dates < PAPER_TRADE_START_DATE)
                | (new_dates == today_str)
                | (new_dates.isin(open_dates))
            )
            filtered_new = new_df[allowed_new].copy()
        else:
            filtered_new = new_df.copy()

    if filtered_new.empty:
        combined_df = kept_old.copy()
    elif kept_old.empty:
        combined_df = filtered_new.copy()
    else:
        combined_df = pd.concat([kept_old, filtered_new], ignore_index=True)

    if not combined_df.empty:
        combined_df = combined_df.drop_duplicates(
            subset=["Date", "Ticker", "Side", "Entry_Time"], keep="last"
        ).reset_index(drop=True)
    return combined_df


def get_angel_session():
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_code = os.environ["ANGEL_CLIENT_CODE"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip().replace(" ", "")

    for attempt in range(4):
        try:
            smart_api = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            data = smart_api.generateSession(client_code, pin, totp)
            if data and data.get("status"):
                return smart_api
            print(f"Login attempt {attempt + 1} failed: {data}. Retrying in 5s...")
        except Exception as e:
            print(f"Login exception on attempt {attempt + 1}: {e}")
        time.sleep(5)
    raise RuntimeError("Angel One Login Failed after 4 attempts.")


def load_token_map() -> pd.DataFrame:
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as response:
                scrip_list = json.loads(response.read().decode())
            return pd.DataFrame(scrip_list)
        except Exception as e:
            print(f"ScripMaster download attempt {attempt + 1} failed: {e}")
            time.sleep(3)
    raise RuntimeError("Failed to download OpenAPIScripMaster.json")


def resolve_token(scrip_df: pd.DataFrame, item: dict) -> str:
    if item.get("token"):
        return str(item["token"])
    sym = item["symbol"]
    exch = item["exchange"]
    if exch == "NSE":
        sub = scrip_df[(scrip_df["exch_seg"] == "NSE") & (scrip_df["symbol"] == f"{sym}-EQ")]
    else:
        sub = scrip_df[
            (scrip_df["exch_seg"] == "BSE")
            & ((scrip_df["name"] == sym) | (scrip_df["symbol"] == sym))
        ]
    if sub.empty:
        return ""
    return str(sub.iloc[0]["token"])


def _extract_error_code(res: dict) -> str:
    if not isinstance(res, dict):
        return ""
    return str(res.get("errorcode") or res.get("errorCode") or "").upper()


def drop_unclosed_5m_bars(df: pd.DataFrame, now_ist: datetime | None = None) -> pd.DataFrame:
    """Drops any forming 5m candle whose close time (ts + 5 min) > now_ist (fixes phantom trades)."""
    if df.empty:
        return df
    ref_now = (now_ist or datetime.now(IST)).replace(tzinfo=None)
    idx = df.index
    if idx.tz is not None:
        idx = idx.tz_convert(IST).tz_localize(None)
        df = df.copy()
        df.index = idx
    return df[df.index + pd.Timedelta(minutes=5) <= ref_now]


def fetch_5m_candles(
    smart_api,
    exchange: str,
    token: str,
    days_back: int = LOOKBACK_DAYS,
    drop_unclosed: bool = True,
) -> pd.DataFrame:
    """
    SmartAPI FIVE_MINUTE fetcher: <= 100d fits inside SmartAPI's single-request cap
    with lowercase errorcode + AB1021 backoff.
    """
    now_ist = datetime.now(IST)
    frames = []
    chunks = [(days_back, 0)] if days_back <= 100 else [(days_back, 95), (95, 0)]
    base_sleep = 1.05 if days_back <= 40 else 1.35

    for start_d, end_d in chunks:
        from_dt = now_ist - timedelta(days=start_d)
        to_dt = now_ist - timedelta(days=end_d)
        params = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": "FIVE_MINUTE",
            "fromdate": from_dt.strftime("%Y-%m-%d 09:15"),
            "todate": to_dt.strftime("%Y-%m-%d 15:30"),
        }
        for attempt in range(5):
            try:
                time.sleep(base_sleep + attempt * 1.2)
                res = smart_api.getCandleData(params)
                if res and res.get("status") and res.get("data"):
                    chunk_df = pd.DataFrame(
                        res["data"], columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"]
                    )
                    frames.append(chunk_df)
                    break
                err_code = _extract_error_code(res)
                if err_code in ("AB1004", "AB1010", "AB1021", "AB2001"):
                    time.sleep(3.5 + attempt * 2.0)
                else:
                    time.sleep(1.5)
            except Exception:
                time.sleep(2.5)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(IST).dt.tz_localize(None)
    df = df.drop_duplicates(subset=["Timestamp"], keep="last").sort_values("Timestamp")
    df = df.set_index("Timestamp")

    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])]
    df = df.between_time("09:15", "15:25")

    if drop_unclosed:
        df = drop_unclosed_5m_bars(df, now_ist=now_ist)
    return df


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes ATR(14), EMA(20), VWAP, and causal Time-of-Day median volume (shift(1) per 5m slot)."""
    df = df.copy()
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # Causal TOD median volume across prior 15 sessions for the exact same 5m candle time
    hhmm = df.index.strftime("%H:%M")
    tod_vol = df.groupby(hhmm)["Volume"].transform(
        lambda s: s.shift(1).rolling(15, min_periods=5).median()
    )
    fallback_vol = df["Volume"].shift(1).rolling(20, min_periods=5).mean()
    df["AVG_VOL"] = tod_vol.fillna(fallback_vol)

    df["Date"] = df.index.date
    hlc3 = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PV"] = hlc3 * df["Volume"]
    df["Cum_PV"] = df.groupby("Date")["PV"].cumsum()
    df["Cum_Vol"] = df.groupby("Date")["Volume"].cumsum()
    df["VWAP"] = np.where(df["Cum_Vol"] > 0, df["Cum_PV"] / df["Cum_Vol"], hlc3)
    return df


def simulate_orvwb_v6(
    df: pd.DataFrame,
    symbol: str,
    exchange: str,
    today_str: str = "",
    min_entry_hhmm_today: str = "09:30",
) -> list:
    if df.empty:
        return []
    df = compute_indicators(df)
    use_eng_a = not any(psu in symbol.upper() for psu in PSU_GRINDERS)
    engine_name = "Engine A (35/65)" if use_eng_a else "Engine B (2.5R Run)"
    trades = []
    prev_day_close = None

    for trade_date, day_df in df.groupby("Date"):
        day_open = float(day_df["Open"].iloc[0])
        day_last = float(day_df["Close"].iloc[-1])

        if prev_day_close is not None and prev_day_close > 0:
            if abs(day_open / prev_day_close - 1.0) > MAX_SPLIT_GAP:
                prev_day_close = day_last
                continue
        prev_day_close = day_last

        or_bars = day_df.between_time("09:15", "09:25")
        if len(or_bars) < 3:
            continue

        or_high = float(or_bars["High"].max())
        or_low = float(or_bars["Low"].min())
        or_mid = (or_high + or_low) * 0.5
        or_width = or_high - or_low

        bar_entry_start = (
            min_entry_hhmm_today if (today_str and str(trade_date) == today_str) else "09:30"
        )
        entry_end = ENTRY_END_BAR_HHMM
        active_bars = day_df.between_time("09:30", EOD_EXIT_BAR_HHMM)
        if len(active_bars) < 1:
            continue

        pos = 0
        entry_price = active_stop = tp1_price = tp2_price = init_risk = 0.0
        tp1_hit = False
        entry_time = None
        realized_r = 0.0
        rem_weight = 1.0
        exit_reason = ""
        exit_price = 0.0
        last_close = 0.0
        orders_used = 2

        for ts, row in active_bars.iterrows():
            t_str = ts.strftime("%H:%M")
            c, h, l, o, v = (
                float(row["Close"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Open"]),
                float(row["Volume"]),
            )
            atr, vwap, ema20, avg_vol = (
                float(row["ATR"]),
                float(row["VWAP"]),
                float(row["EMA20"]),
                float(row["AVG_VOL"]),
            )
            last_close = c

            if np.isnan(atr) or np.isnan(avg_vol) or atr <= 0 or avg_vol <= 0:
                continue

            if pos != 0:
                if pos == 1:
                    if o <= active_stop or l <= active_stop:
                        fill_px = o if o <= active_stop else active_stop
                        realized_r += rem_weight * ((fill_px - entry_price) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and h >= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price + (0.15 * init_risk)
                        tp1_hit = True
                    if h >= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (+2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break
                elif pos == -1:
                    if o >= active_stop or h >= active_stop:
                        fill_px = o if o >= active_stop else active_stop
                        realized_r += rem_weight * ((entry_price - fill_px) / init_risk)
                        exit_price = fill_px
                        exit_reason = "TP1 + BE Shield" if tp1_hit else "Stop Loss"
                        orders_used = 3 if tp1_hit else 2
                        pos = 0
                        break
                    if use_eng_a and not tp1_hit and l <= tp1_price:
                        realized_r += 0.35 * 1.0
                        rem_weight = 0.65
                        active_stop = entry_price - (0.15 * init_risk)
                        tp1_hit = True
                    if l <= tp2_price:
                        realized_r += rem_weight * 2.5
                        exit_price = tp2_price
                        exit_reason = "Full TP2 (-2.5R)"
                        orders_used = 3 if (use_eng_a and tp1_hit) else 2
                        pos = 0
                        break

                if t_str >= EOD_EXIT_BAR_HHMM:
                    move = (c - entry_price) if pos == 1 else (entry_price - c)
                    realized_r += rem_weight * (move / init_risk)
                    exit_price = c
                    exit_reason = "TP1 + 15:00 EOD" if tp1_hit else "15:00 EOD Square-Off"
                    orders_used = 3 if tp1_hit else 2
                    pos = 0
                    break

            if pos == 0 and entry_time is None and (bar_entry_start <= t_str <= entry_end):
                if c < MIN_SHARE_PRICE or c > MAX_SHARE_PRICE:
                    continue

                bar_range = max(h - l, 0.05)
                body_pct = abs(c - o) / bar_range

                if use_eng_a:
                    or_valid = 0 < or_width <= (3.4 * atr)
                    has_vol = v >= (1.10 * avg_vol)
                    strong_body = body_pct >= 0.45
                    bull_top = ((h - c) / bar_range) <= 0.35
                    bear_bot = ((c - l) / bar_range) <= 0.35

                    long_sig = (
                        or_valid and has_vol and strong_body and bull_top
                        and (c > or_high) and (c > vwap) and (c > ema20)
                    )
                    short_sig = (
                        or_valid and has_vol and strong_body and bear_bot
                        and (c < or_low) and (c < vwap) and (c < ema20)
                    )
                else:
                    has_vol = v > (1.20 * avg_vol)
                    long_sig = has_vol and (c > or_high) and (c > vwap)
                    short_sig = has_vol and (c < or_low) and (c < vwap)

                if long_sig:
                    pos = 1
                    entry_time = t_str
                    entry_price = c
                    raw_sl = min(or_mid - 0.75 * atr, l - 0.30 * atr)
                    active_stop = min(raw_sl, entry_price - 0.75 * atr) if use_eng_a else (or_low - 1.0 * atr)
                    init_risk = max(entry_price - active_stop, 0.05)
                    tp1_price = entry_price + 1.0 * init_risk
                    tp2_price = entry_price + 2.5 * init_risk
                elif short_sig:
                    pos = -1
                    entry_time = t_str
                    entry_price = c
                    raw_sl = max(or_mid + 0.75 * atr, h + 0.30 * atr)
                    active_stop = max(raw_sl, entry_price + 0.75 * atr) if use_eng_a else (or_high + 1.0 * atr)
                    init_risk = max(active_stop - entry_price, 0.05)
                    tp1_price = entry_price - 1.0 * init_risk
                    tp2_price = entry_price - 2.5 * init_risk

        if entry_time is not None and pos != 0 and exit_reason == "":
            move = (last_close - entry_price) if pos == 1 else (entry_price - last_close)
            realized_r += rem_weight * (move / init_risk)
            exit_price = last_close
            exit_reason = "OPEN (TP1 Hit, Trailing)" if tp1_hit else "OPEN (Floating)"
            orders_used = 3 if tp1_hit else 2

        if entry_time is not None and exit_reason != "":
            side_str = "LONG" if (tp2_price > entry_price) else "SHORT"
            per_share_gross = realized_r * init_risk
            base_pnl = compute_real_trade_pnl(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                CAPITAL_PER_TRADE, engine=engine_name, orders=orders_used,
            )
            pnl_50k = compute_real_trade_pnl(
                entry_price, per_share_gross, side_str, exchange, exit_reason,
                LIVE_START_CAPITAL_1X, engine=engine_name, orders=orders_used,
            )
            trades.append({
                "Date": str(trade_date),
                "Ticker": f"{symbol}.{exchange}",
                "Engine": engine_name,
                "Side": side_str,
                "Entry_Time": entry_time,
                "Entry_Price": round(entry_price, 2),
                "Stop_Loss": round(active_stop, 2),
                "Target_2.5R": round(tp2_price, 2),
                "Exit_Price": round(exit_price, 2),
                "Result_R": round(realized_r, 4),
                "Orders": orders_used,
                "Base_1L_PnL": base_pnl,
                "Net_PnL_INR": base_pnl,
                "Net_PnL_50k_1x": pnl_50k,
                "Net_PnL_Max1_50k": pnl_50k,
                "Status": exit_reason,
            })
    return trades


def apply_adaptive_conviction_sizing(
    df: pd.DataFrame,
    today_str: str = "",
    is_trvol_mode: bool = False,
    watchlist_rank: dict | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df

    rank_map = watchlist_rank if watchlist_rank is not None else WATCHLIST_RANK
    df = df.copy().reset_index(drop=True)
    legacy_drop = [c for c in ("Net_PnL_20k_1x", "Net_PnL_Max2_50k") if c in df.columns]
    if legacy_drop:
        df = df.drop(columns=legacy_drop)

    if "Orders" not in df.columns:
        df["Orders"] = [infer_order_count(r["Engine"], r["Status"]) for _, r in df.iterrows()]
    else:
        df["Orders"] = df.apply(
            lambda r: int(r["Orders"]) if pd.notna(r["Orders"]) else infer_order_count(r["Engine"], r["Status"]),
            axis=1,
        )

    locked_cols = ["Conviction", "Base_1L_PnL", "Net_PnL_INR", "Net_PnL_50k_1x", "Net_PnL_Max1_50k"]
    has_all_locked_cols = all(c in df.columns for c in locked_cols)
    df["_Orig_Idx"] = np.arange(len(df))

    if has_all_locked_cols:
        dates_s = df["Date"].astype(str)
        is_open_s = df["Status"].astype(str).str.startswith("OPEN")
        has_vals = df[locked_cols].notna().all(axis=1)
        if is_trvol_mode:
            is_frozen = (dates_s != today_str) & (~is_open_s) & has_vals
        else:
            is_frozen = (dates_s >= PAPER_TRADE_START_DATE) & (dates_s != today_str) & (~is_open_s) & has_vals
    else:
        is_frozen = pd.Series(False, index=df.index)

    frozen_snapshot = {}
    if is_frozen.any():
        for _, r in df[is_frozen].iterrows():
            key = (str(r["Date"]), str(r["Ticker"]), str(r["Side"]), str(r["Entry_Time"]))
            frozen_snapshot[key] = {
                "Conviction": r["Conviction"],
                "Base_1L_PnL": float(r["Base_1L_PnL"]),
                "Net_PnL_INR": float(r["Net_PnL_INR"]),
                "Net_PnL_50k_1x": float(r["Net_PnL_50k_1x"]),
                "Net_PnL_Max1_50k": float(r["Net_PnL_Max1_50k"]),
                "_Orig_Idx": int(r["_Orig_Idx"]),
            }

    df = df.sort_values(by=["Date", "Entry_Time", "Ticker"]).reset_index(drop=True)
    init_risk = (df["Target_2.5R"] - df["Entry_Price"]).abs() / 2.5
    per_share_gross = df["Result_R"] * init_risk

    base_1l_list = []
    net_50k_list = []
    for idx, r in df.iterrows():
        exch = "BSE" if ".BSE" in str(r["Ticker"]) else "NSE"
        base_1l_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]), float(per_share_gross.loc[idx]), str(r["Side"]),
                exch, str(r["Status"]), CAPITAL_PER_TRADE,
                engine=str(r["Engine"]), orders=int(r["Orders"]),
            )
        )
        net_50k_list.append(
            compute_real_trade_pnl(
                float(r["Entry_Price"]), float(per_share_gross.loc[idx]), str(r["Side"]),
                exch, str(r["Status"]), LIVE_START_CAPITAL_1X,
                engine=str(r["Engine"]), orders=int(r["Orders"]),
            )
        )
    df["Base_1L_PnL"] = base_1l_list
    df["Net_PnL_50k_1x"] = net_50k_list

    if is_trvol_mode:
        # Flat sizing & causal T-RVOL ranking (no lagging 99d per-ticker conviction override)
        df["Conviction"] = "T-RVOL Flat (1.00x)"
        df["Net_PnL_INR"] = df["Base_1L_PnL"]
        df["_Tier_Priority"] = 1
        df["_Screener_Rank"] = df["Ticker"].map(rank_map).fillna(999)
        df = df.sort_values(
            by=["Date", "Entry_Time", "_Screener_Rank", "Ticker"]
        ).reset_index(drop=True)
    else:
        prior_3_sum = (
            df.groupby("Ticker")["Base_1L_PnL"]
            .transform(lambda x: x.shift(1).rolling(3, min_periods=1).sum())
            .fillna(0.0)
        )
        expanding_mean_r = (
            df.groupby("Ticker")["Result_R"]
            .transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
            .fillna(0.35)
        )
        is_prime_time = df["Entry_Time"] <= ENTRY_END_BAR_HHMM

        same_side_cnt, opp_side_cnt = [], []
        for idx, row in df.iterrows():
            sub = df[(df["Date"] == row["Date"]) & (df["Entry_Time"] <= row["Entry_Time"]) & (df.index != idx)]
            same_side_cnt.append(int((sub["Side"] == row["Side"]).sum()))
            opp_side_cnt.append(int((sub["Side"] != row["Side"]).sum()))

        same_s = pd.Series(same_side_cnt, index=df.index)
        opp_s = pd.Series(opp_side_cnt, index=df.index)
        breadth_adj = np.where((same_s >= 1) & (opp_s == 0), 1, np.where(opp_s >= 1, -1, 0))

        base_scores = (
            is_prime_time.astype(int)
            + (expanding_mean_r >= 0.30).astype(int)
            + (prior_3_sum <= 0.0).astype(int)
        )
        scores = (base_scores + breadth_adj).clip(0, 3)

        df["Conviction"] = scores.map(CONVICTION_LABEL_MAP)
        trade_cap = scores.map(CONVICTION_CAP_MAP)

        net_adap_list = []
        for idx, r in df.iterrows():
            exch = "BSE" if ".BSE" in str(r["Ticker"]) else "NSE"
            net_adap_list.append(
                compute_real_trade_pnl(
                    float(r["Entry_Price"]), float(per_share_gross.loc[idx]), str(r["Side"]),
                    exch, str(r["Status"]), float(trade_cap.loc[idx]),
                    engine=str(r["Engine"]), orders=int(r["Orders"]),
                )
            )
        df["Net_PnL_INR"] = net_adap_list
        df["_Tier_Priority"] = df["Conviction"].map(TIER_PRIORITY_MAP).fillna(9)
        df["_Screener_Rank"] = df["Ticker"].map(rank_map).fillna(999)
        df = df.sort_values(
            by=["Date", "Entry_Time", "_Tier_Priority", "_Screener_Rank", "Ticker"]
        ).reset_index(drop=True)

    day_seq = df.groupby("Date").cumcount() + 1
    df["Net_PnL_Max1_50k"] = np.where(day_seq <= MAX_DAILY_TRADES_CAP, df["Net_PnL_50k_1x"], 0.0).round(2)

    if frozen_snapshot:
        df["_Lock_Order"] = 10**9
        for idx, r in df.iterrows():
            key = (str(r["Date"]), str(r["Ticker"]), str(r["Side"]), str(r["Entry_Time"]))
            if key in frozen_snapshot:
                snap = frozen_snapshot[key]
                df.at[idx, "Conviction"] = snap["Conviction"]
                df.at[idx, "Base_1L_PnL"] = snap["Base_1L_PnL"]
                df.at[idx, "Net_PnL_INR"] = snap["Net_PnL_INR"]
                df.at[idx, "Net_PnL_50k_1x"] = snap["Net_PnL_50k_1x"]
                df.at[idx, "Net_PnL_Max1_50k"] = snap["Net_PnL_Max1_50k"]
                df.at[idx, "_Lock_Order"] = snap["_Orig_Idx"]

        df = df.sort_values(
            by=["Date", "_Lock_Order", "Entry_Time", "_Tier_Priority", "_Screener_Rank", "Ticker"]
        ).reset_index(drop=True)
        df = df.drop(columns=["_Lock_Order"])

    df = df.drop(columns=["_Orig_Idx", "_Tier_Priority", "_Screener_Rank"])
    return df


def _calc_window_metrics(sub_df: pd.DataFrame, pnl_col: str) -> tuple:
    if sub_df.empty:
        return 0, 0.0, 0.0, 0.0, 0.0
    n = len(sub_df)
    wr = (sub_df[pnl_col] > 0).mean() * 100
    gw = sub_df[sub_df[pnl_col] > 0][pnl_col].sum()
    gl = abs(sub_df[sub_df[pnl_col] <= 0][pnl_col].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    tot = float(sub_df[pnl_col].sum())
    daily_eq = sub_df.groupby("Date")[pnl_col].sum().cumsum()
    max_dd = float((daily_eq - daily_eq.cummax()).min())
    return n, wr, pf, tot, max_dd


def send_telegram_text(msg: str):
    """Uses HTML parse_mode and logs Telegram HTTP error descriptions clearly."""
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id:
        print("Telegram alert skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": msg, "parse_mode": "HTML"}).encode()
        urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"Telegram alert skipped: HTTP {e.code} | chat_id_is_int={chat_id.lstrip('-').isdigit()} | {body}")
    except Exception as e:
        print(f"Telegram alert skipped: {e}")


def send_telegram_summary(today_str: str, today_df: pd.DataFrame, combined_df: pd.DataFrame, missing_feeds: list):
    roster_count = len(WATCHLIST)
    paper_start = get_active_paper_start_date(IS_TRVOL_MODE)
    header_tag = "ORVWB T-RVOL" if IS_TRVOL_MODE else "ORVWB v6"
    entry_start = compute_causal_entry_start_hhmm(SCAN_TIME_IST) if IS_TRVOL_MODE else "09:30"
    entry_window_txt = "Closed (Late Scan)" if entry_start == "99:99" else f"{entry_start}–10:20 Entries"

    lines = [f"📊 <b>{header_tag} Command Report ({html.escape(today_str)})</b>"]
    lines.append(
        f"<i>({html.escape(WATCHLIST_SOURCE)} | {html.escape(entry_window_txt)} | 15:00 CAS Exit &amp; 0.10% RT Slip)</i>"
    )

    if today_df.empty:
        lines.append(f"• <b>Today's Action:</b> No setups triggered across the {roster_count}-stock NSE watchlist.")
    else:
        for slot_idx, (_, r) in enumerate(today_df.iterrows(), start=1):
            tier_str = html.escape(str(r.get("Conviction", "T-RVOL Flat (1.00x)")))
            pnl_50k_val = float(r.get("Net_PnL_50k_1x", 0.0))
            slot_tag = f"Slot #{slot_idx}/{MAX_DAILY_TRADES_CAP}" if slot_idx <= MAX_DAILY_TRADES_CAP else "Cap Skip"
            lines.append(
                f"• <code>{html.escape(str(r['Ticker']))}</code> [{tier_str} | {slot_tag}] "
                f"({r['Side']} @ {r['Entry_Time']} | Entry: ₹{r['Entry_Price']} | SL: ₹{r['Stop_Loss']}): "
                f"{r['Result_R']:+.2f}R | ₹{r['Net_PnL_INR']:+.2f} (50k: ₹{pnl_50k_val:+.2f}) [{html.escape(str(r['Status']))}]"
            )
        net_label = "₹1L Flat" if IS_TRVOL_MODE else "₹1L Adap"
        lines.append(
            f"• <b>Today's Net ({net_label}):</b> ₹{today_df['Net_PnL_INR'].sum():+,.2f}\n"
            f"• <b>Today's Net (₹50k All):</b> ₹{today_df['Net_PnL_50k_1x'].sum():+,.2f}\n"
            f"• <b>Today's Net (Max {MAX_DAILY_TRADES_CAP}/d @ ₹50k 1x):</b> ₹{today_df['Net_PnL_Max1_50k'].sum():+,.2f}"
        )

    if not combined_df.empty:
        paper_df = combined_df[combined_df["Date"].astype(str) >= paper_start]
        if not paper_df.empty:
            p_days = paper_df["Date"].nunique()
            p_n, p_wr, p_pf, p_1l, p_dd = _calc_window_metrics(paper_df, "Net_PnL_INR")
            p_50k = paper_df["Net_PnL_50k_1x"].sum()
            p_seq = paper_df.groupby("Date").cumcount() + 1
            p_cap_df = paper_df[p_seq <= MAX_DAILY_TRADES_CAP]
            pc_n, pc_wr, pc_pf, pc_tot, pc_dd = _calc_window_metrics(p_cap_df, "Net_PnL_Max1_50k")

            win_label = "T-RVOL Paper Window" if IS_TRVOL_MODE else "Live Paper Window"
            lines.append(
                f"\n🔒 <b>{win_label} (Since {paper_start} | {p_days}d):</b>\n"
                f"• <b>All Signals ({p_n}):</b> WR {p_wr:.1f}% | PF {p_pf:.2f} | ₹1L: ₹{p_1l:+,.2f} | ₹50k: ₹{p_50k:+,.2f}\n"
                f"• <b>Max {MAX_DAILY_TRADES_CAP}/d @ ₹50k 1x ({pc_n}):</b> WR {pc_wr:.1f}% | PF {pc_pf:.2f} | Net: ₹{pc_tot:+,.2f} | DD: ₹{pc_dd:,.2f}"
            )

        if not IS_TRVOL_MODE:
            _, win_rate, pf, total_pnl, max_dd = _calc_window_metrics(combined_df, "Net_PnL_INR")
            total_50k = combined_df["Net_PnL_50k_1x"].sum() if "Net_PnL_50k_1x" in combined_df.columns else 0.0
            full_seq = combined_df.groupby("Date").cumcount() + 1
            full_cap_df = combined_df[full_seq <= MAX_DAILY_TRADES_CAP]
            c_n, _, c_pf, c_tot, c_dd = _calc_window_metrics(full_cap_df, "Net_PnL_Max1_50k")
            lines.append(
                f"\n📈 <b>99d Real-World Ledger Telemetry ({roster_count} Active NSE Stocks):</b>\n"
                f"• <b>All Trades ({len(combined_df)}):</b> WR {win_rate:.1f}% | PF {pf:.2f} | ₹1L: ₹{total_pnl:,.2f} (DD: ₹{max_dd:,.2f})\n"
                f"• <b>₹50k All:</b> ₹{total_50k:,.2f} | <b>Max {MAX_DAILY_TRADES_CAP}/d @ ₹50k 1x ({c_n}):</b> ₹{c_tot:,.2f} (PF {c_pf:.2f} | DD: ₹{c_dd:,.2f})"
            )

    if missing_feeds:
        lines.append(f"⚠️ <b>API Watchdog:</b> Missing feed on {html.escape(', '.join(missing_feeds))}")

    send_telegram_text("\n".join(lines))


def run_single_pass(smart_api, scrip_df: pd.DataFrame, today_str: str) -> tuple:
    all_new_trades = []
    missing_feeds = []
    active_tickers = {f"{item['symbol']}.{item['exchange']}" for item in WATCHLIST}
    fetch_days = TRVOL_WARMUP_DAYS if IS_TRVOL_MODE else LOOKBACK_DAYS
    ledger_file = get_active_ledger_file(IS_TRVOL_MODE)
    causal_entry_start = compute_causal_entry_start_hhmm(SCAN_TIME_IST) if IS_TRVOL_MODE else "09:30"

    for item in WATCHLIST:
        sym, exch = item["symbol"], item["exchange"]
        token = resolve_token(scrip_df, item)
        if not token:
            missing_feeds.append(f"{sym}.{exch}")
            continue
        candles = fetch_5m_candles(smart_api, exch, token, days_back=fetch_days, drop_unclosed=True)
        if candles.empty:
            missing_feeds.append(f"{sym}.{exch}")
            continue
        sim_trades = simulate_orvwb_v6(
            candles, sym, exch, today_str=today_str, min_entry_hhmm_today=causal_entry_start
        )
        all_new_trades.extend(sim_trades)

    new_df = pd.DataFrame(all_new_trades)
    combined_df = merge_ledger_with_paper_lock(
        new_df, active_tickers, today_str, is_trvol_mode=IS_TRVOL_MODE
    )
    if not combined_df.empty:
        combined_df = apply_adaptive_conviction_sizing(
            combined_df,
            today_str=today_str,
            is_trvol_mode=IS_TRVOL_MODE,
            watchlist_rank=WATCHLIST_RANK,
        )
        combined_df.to_csv(ledger_file, index=False)
        today_df = combined_df[combined_df["Date"].astype(str) == today_str]
    else:
        today_df = pd.DataFrame()

    return today_df, combined_df, missing_feeds


def run_continuous_live_loop():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    ledger_file = get_active_ledger_file(IS_TRVOL_MODE)
    paper_start = get_active_paper_start_date(IS_TRVOL_MODE)
    causal_entry_start = compute_causal_entry_start_hhmm(SCAN_TIME_IST) if IS_TRVOL_MODE else "09:30"

    if not WATCHLIST:
        msg = (
            f"⏸️ <b>ORVWB Stand-Down ({today_str})</b>\n"
            f"• 0 NSE stocks active ({html.escape(WATCHLIST_SOURCE)}). No trades today."
        )
        print(msg)
        send_telegram_text(msg)
        return

    if now_ist.weekday() >= 5 or now_ist.strftime("%H:%M") >= "15:01":
        print(f"Weekend/post-close run detected ({today_str} | {WATCHLIST_SOURCE}). Running single pass...")
        smart_api = get_angel_session()
        scrip_df = load_token_map()
        today_df, combined_df, mf = run_single_pass(smart_api, scrip_df, today_str)
        send_telegram_summary(today_str, today_df, combined_df, mf)
        return

    print(f"=== Starting Continuous Shadow-Live Engine ({WATCHLIST_SOURCE}) for {today_str} ===")

    smart_api = get_angel_session()
    scrip_df = load_token_map()
    fetch_days = TRVOL_WARMUP_DAYS if IS_TRVOL_MODE else LOOKBACK_DAYS

    token_cache = {}
    historical_trades = []
    today_trade_cache = {}
    missing_feeds = []

    for item in WATCHLIST:
        sym, exch = item["symbol"], item["exchange"]
        t_key = f"{sym}.{exch}"
        token = resolve_token(scrip_df, item)
        if not token:
            missing_feeds.append(t_key)
            continue
        token_cache[t_key] = (sym, exch, token)
        candles = fetch_5m_candles(smart_api, exch, token, days_back=fetch_days, drop_unclosed=True)
        if not candles.empty:
            sim_t = simulate_orvwb_v6(
                candles, sym, exch, today_str=today_str, min_entry_hhmm_today=causal_entry_start
            )
            if not IS_TRVOL_MODE:
                historical_trades.extend([t for t in sim_t if t["Date"] != today_str])
            today_init = [t for t in sim_t if t["Date"] == today_str]
            if today_init:
                today_trade_cache[t_key] = today_init
            print(f"Pre-loaded {fetch_days}d history for {t_key}: {len(today_init)} today setups.")
        else:
            missing_feeds.append(t_key)

    tie_desc = "Entry Time → T-RVOL Rank" if IS_TRVOL_MODE else "Conviction Tier → Screener Rank"
    entry_win_desc = "Closed (Late Scan)" if causal_entry_start == "99:99" else f"{causal_entry_start}–10:20 IST"
    send_telegram_text(
        f"🟢 <b>ORVWB Shadow-Live Engine Armed ({today_str})</b>\n"
        f"• <b>Watchlist Source:</b> {html.escape(WATCHLIST_SOURCE)} (Loaded: {len(token_cache)}/{len(WATCHLIST)})\n"
        f"• <b>Ledger:</b> <code>{html.escape(ledger_file)}</code> (since <code>{paper_start}</code>)\n"
        f"• <b>Entry Window:</b> <code>{html.escape(entry_win_desc)}</code> (last 5m bar <code>{ENTRY_END_BAR_HHMM}</code>)\n"
        f"• <b>Slot #1 Tie-Breaker:</b> {tie_desc}\n"
        f"• <b>Cost Model:</b> 2026 Angel One MIS Taxes (Rounded) + 0.10% RT Slip\n"
        f"• <b>CAS-Safe EOD Cutoff:</b> <code>15:00 IST</code> (14:55 bar close)\n"
        f"• <b>Mode:</b> Closed-Bar 5m Live Polling (<code>09:35:15</code> – <code>15:00:15 IST</code>)"
    )

    alerted_states = {}
    active_tickers = {f"{item['symbol']}.{item['exchange']}" for item in WATCHLIST}
    combined_df = pd.read_csv(ledger_file) if os.path.exists(ledger_file) else pd.DataFrame()
    poll_days = TRVOL_WARMUP_DAYS if IS_TRVOL_MODE else 10

    while True:
        now_ist = datetime.now(IST)
        hm_str = now_ist.strftime("%H:%M")

        if hm_str < "09:35" or (hm_str == "09:35" and now_ist.second < POLL_DELAY_SECONDS):
            target_935 = now_ist.replace(hour=9, minute=35, second=POLL_DELAY_SECONDS, microsecond=0)
            wait_s = max((target_935 - now_ist).total_seconds(), 1.0)
            print(f"[{now_ist.strftime('%H:%M:%S')}] Waiting {wait_s:.0f}s for 09:35:{POLL_DELAY_SECONDS:02d} IST first closed bar...")
            time.sleep(min(wait_s, 30.0))
            continue

        if hm_str == "12:30" and now_ist.second < 30:
            try:
                smart_api = get_angel_session()
            except Exception as e:
                print(f"Midday session refresh warning: {e}")

        poll_start = datetime.now(IST)

        for t_key, (sym, exch, token) in token_cache.items():
            candles_recent = fetch_5m_candles(smart_api, exch, token, days_back=poll_days, drop_unclosed=True)
            if candles_recent.empty:
                continue
            sim_recent = simulate_orvwb_v6(
                candles_recent, sym, exch, today_str=today_str, min_entry_hhmm_today=causal_entry_start
            )
            today_t = [t for t in sim_recent if t["Date"] == today_str]
            if today_t:
                today_trade_cache[t_key] = today_t

        today_live_trades = []
        for cached_list in today_trade_cache.values():
            today_live_trades.extend(cached_list)

        all_trades = historical_trades + today_live_trades
        new_df = pd.DataFrame(all_trades)
        if not new_df.empty:
            combined_df = merge_ledger_with_paper_lock(
                new_df, active_tickers, today_str, is_trvol_mode=IS_TRVOL_MODE
            )
            combined_df = apply_adaptive_conviction_sizing(
                combined_df,
                today_str=today_str,
                is_trvol_mode=IS_TRVOL_MODE,
                watchlist_rank=WATCHLIST_RANK,
            )
            combined_df.to_csv(ledger_file, index=False)
            today_df = combined_df[combined_df["Date"].astype(str) == today_str]

            new_events = []
            for slot_idx, (_, r) in enumerate(today_df.iterrows(), start=1):
                t_k = f"{r['Ticker']}_{r['Entry_Time']}"
                cur_status = str(r["Status"])
                if alerted_states.get(t_k) != cur_status:
                    alerted_states[t_k] = cur_status
                    slot_tag = f"Slot #{slot_idx}/{MAX_DAILY_TRADES_CAP}" if slot_idx <= MAX_DAILY_TRADES_CAP else f"Outside {MAX_DAILY_TRADES_CAP}/Day Cap"
                    new_events.append(
                        f"⚡ <b>Live Signal Update ({hm_str} IST)</b>\n"
                        f"• <code>{html.escape(str(r['Ticker']))}</code> [{html.escape(str(r['Conviction']))} | {slot_tag}] ({r['Side']} @ {r['Entry_Time']})\n"
                        f"• <b>Entry:</b> ₹{r['Entry_Price']} | <b>SL:</b> ₹{r['Stop_Loss']} | <b>TP2:</b> ₹{r['Target_2.5R']}\n"
                        f"• <b>Status:</b> <code>{html.escape(cur_status)}</code> ({r['Result_R']:+.2f}R | ₹1L: ₹{r['Net_PnL_INR']:+.2f} | 50k: ₹{r['Net_PnL_50k_1x']:+.2f})"
                    )
            if new_events:
                send_telegram_text("\n\n".join(new_events))

        hm_start = poll_start.strftime("%H:%M")
        if hm_start >= "15:01" or (hm_start == "15:00" and poll_start.second >= POLL_DELAY_SECONDS):
            print("15:00:15+ IST CAS-Safe EOD Square-Off poll completed. Sending final Command Report...")
            today_df = (
                combined_df[combined_df["Date"].astype(str) == today_str]
                if not combined_df.empty
                else pd.DataFrame()
            )
            send_telegram_summary(today_str, today_df, combined_df, missing_feeds)
            break

        now_ist = datetime.now(IST)
        next_min = (now_ist.minute // 5 + 1) * 5
        if next_min >= 60:
            next_run = (now_ist + timedelta(hours=1)).replace(minute=0, second=POLL_DELAY_SECONDS, microsecond=0)
        else:
            next_run = now_ist.replace(minute=next_min, second=POLL_DELAY_SECONDS, microsecond=0)
        sleep_secs = max((next_run - now_ist).total_seconds(), 2.0)
        print(f"[{now_ist.strftime('%H:%M:%S')}] Scan complete. Today trades: {len(today_live_trades)}. Sleeping {sleep_secs:.1f}s until {next_run.strftime('%H:%M:%S')} IST...")
        time.sleep(sleep_secs)


if __name__ == "__main__":
    allow_stale = "--allow-stale" in sys.argv
    init_watchlist(allow_stale=allow_stale)

    if "--live-loop" in sys.argv:
        run_continuous_live_loop()
    else:
        today_str = datetime.now(IST).strftime("%Y-%m-%d")
        if not WATCHLIST:
            msg = (
                f"⏸️ <b>ORVWB Stand-Down ({today_str})</b>\n"
                f"• 0 NSE stocks active ({html.escape(WATCHLIST_SOURCE)}). No trades today."
            )
            print(msg)
            send_telegram_text(msg)
            sys.exit(0)
        print(f"=== Running ORVWB Single-Pass Bot ({WATCHLIST_SOURCE} | Ledger: {get_active_ledger_file()}) for {today_str} ===")
        smart_api = get_angel_session()
        scrip_df = load_token_map()
        today_df, combined_df, missing_feeds = run_single_pass(smart_api, scrip_df, today_str)
        send_telegram_summary(today_str, today_df, combined_df, missing_feeds)
