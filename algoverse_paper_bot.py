import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

# ==========================================================
# CONFIGURATION (EXACT ALGOVERSE BEARISH EMA RULES)
# ==========================================================
IST = timezone(timedelta(hours=5, minutes=30))
NIFTY_SPOT_TOKEN = "99926000"
SMARTAPI_ENDPOINTS = [
    "https://apiconnect-v2.angelone.in",
    "https://apiconnect.angelone.in",
]
SMARTAPI_TIMEOUT_SEC = 30
SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

TIMEFRAME_MIN = int(os.getenv("TIMEFRAME_MIN", "5"))  # 5m (or 3m) Spot EMA chart
EMA_FAST = 9
EMA_SLOW = 36
START_HM = (9, 30)
END_HM = (15, 14)
MAX_TRADES_PER_DAY = 3
SLIPPAGE_PCT = float(os.getenv("SLIPPAGE_PCT", "1.0")) / 100.0  # 1.0% per side
ARCHIVE_STRIKE_RADIUS = 5  # Saves ATM ± 5 strikes (11 strikes × CE & PE = 22 contracts)

VARIANTS = [
    {
        "name": "EXACT_5SL",
        "sl_pct": 0.05,            # Algoverse exact 5% SL
        "trail_trigger_pct": 0.10, # +10% favorable move...
        "trail_step_pct": 0.05,    # ...trails SL up by +5%
        "target_pct": 1.00,        # 100% target
    },
    {
        "name": "SHADOW_15SL",
        "sl_pct": 0.15,            # Wider 15% SL comparison
        "trail_trigger_pct": 0.10,
        "trail_step_pct": 0.05,
        "target_pct": 1.00,
    },
]

TRADES_CSV = Path("paper_trades.csv")
ARCHIVE_DIR = Path("option_archive")

TRADE_COLUMNS = [
    "date", "timeframe_m", "variant", "signal_no", "symbol", "lot_size",
    "entry_time", "exit_time", "spot_entry", "spot_exit",
    "ideal_entry", "ideal_exit", "real_entry", "real_exit",
    "exit_reason", "trail_steps", "ideal_pnl", "charges", "real_net_pnl",
]


# ==========================================================
# UTILITIES: TIME, TELEGRAM, NSE CHARGES
# ==========================================================
def now_ist() -> datetime:
    return datetime.now(IST)


def hm_between(ts: pd.Timestamp, start_hm: tuple[int, int], end_hm: tuple[int, int]) -> bool:
    hm = (ts.hour, ts.minute)
    return start_hm <= hm <= end_hm


def send_telegram(msg: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        print(f"[TG-SKIP]\n{msg}")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as exc:
        print(f"[TG-ERR] {exc}")


def calc_nse_option_charges(buy_px: float, sell_px: float, qty: int) -> float:
    """2026-2027 NSE Options round-trip charges (₹20/order broker)."""
    buy_val = buy_px * qty
    sell_val = sell_px * qty
    turnover = buy_val + sell_val

    brokerage = 40.0                 # ₹20 buy + ₹20 sell
    stt = 0.0015 * sell_val          # 0.15% on sell premium
    exch_txn = 0.0003553 * turnover  # 0.03553% NSE options txn
    sebi = 0.000001 * turnover       # ₹10/cr
    stamp = 0.00003 * buy_val        # 0.003% on buy side
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + stt + exch_txn + sebi + stamp + gst, 2)


# ==========================================================
# SMARTAPI HELPERS (V2 ENDPOINT FALLBACK + RATE THROTTLING)
# ==========================================================
def connect_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    mpin = os.environ["ANGEL_MPIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()

    custom_root = os.getenv("ANGEL_API_ROOT", "").strip()
    endpoints = [custom_root] if custom_root else SMARTAPI_ENDPOINTS

    errors = []
    for root_url in endpoints:
        try:
            print(f"Trying SmartAPI login via {root_url} (timeout={SMARTAPI_TIMEOUT_SEC}s)...")
            smart = SmartConnect(
                api_key=api_key,
                root=root_url,
                timeout=SMARTAPI_TIMEOUT_SEC,
            )
            totp = pyotp.TOTP(totp_secret).now()
            session = smart.generateSession(client_id, mpin, totp)
            if session and session.get("status"):
                print(f"Connected to SmartAPI via {root_url}")
                return smart
            err_msg = f"{root_url}: login rejected -> {session}"
            print(err_msg)
            errors.append(err_msg)
        except Exception as exc:
            err_msg = f"{root_url}: {type(exc).__name__} -> {exc}"
            print(err_msg)
            errors.append(err_msg)

    full_err = "\n".join(errors)
    send_telegram(
        f"<b>NIFTY PE Bot Login Failed</b>\n"
        f"Could not connect to Angel One SmartAPI on any endpoint:\n"
        f"<code>{full_err[:800]}</code>"
    )
    raise RuntimeError(f"SmartAPI login failed on all endpoints:\n{full_err}")


def load_nearest_nifty_chain(target_date: date) -> tuple[list[dict], date]:
    """Downloads Angel One ScripMaster and returns nearest unexpired weekly NIFTY CE+PE chain."""
    data = None
    last_err = None
    for url in SCRIP_MASTER_URLS:
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            last_err = exc
    if data is None:
        raise RuntimeError(f"Failed to download ScripMaster: {last_err}")

    contracts = []
    for item in data:
        if (
            item.get("exch_seg") == "NFO"
            and item.get("instrumenttype") == "OPTIDX"
            and item.get("name") == "NIFTY"
        ):
            sym = str(item.get("symbol", ""))
            if not (sym.endswith("PE") or sym.endswith("CE")):
                continue
            try:
                exp_date = datetime.strptime(item["expiry"], "%d%b%Y").date()
                if exp_date >= target_date:
                    contracts.append({
                        "token": str(item["token"]),
                        "symbol": sym,
                        "opt_type": sym[-2:],
                        "expiry": exp_date,
                        "strike": float(item["strike"]) / 100.0,
                        "lotsize": int(float(item["lotsize"])),
                    })
            except Exception:
                continue

    if not contracts:
        raise RuntimeError(f"No active NIFTY option contracts found for {target_date}.")

    nearest_exp = min(c["expiry"] for c in contracts)
    weekly_chain = [c for c in contracts if c["expiry"] == nearest_exp]
    print(f"Loaded {len(weekly_chain)} NIFTY CE/PE contracts for expiry {nearest_exp}.")
    return weekly_chain, nearest_exp


def fetch_candles(
    smart: SmartConnect,
    exchange: str,
    token: str,
    interval: str,
    from_str: str,
    to_str: str,
    retries: int = 3,
) -> pd.DataFrame:
    """Rate-limit-safe SmartAPI historical candle fetcher."""
    for attempt in range(1, retries + 1):
        time.sleep(0.45)  # Stays safely under 3 req/sec historical limit
        try:
            res = smart.getCandleData({
                "exchange": exchange,
                "symboltoken": token,
                "interval": interval,
                "fromdate": from_str,
                "todate": to_str,
            })
            if res and res.get("status") and res.get("data"):
                df = pd.DataFrame(
                    res["data"],
                    columns=["ts", "open", "high", "low", "close", "volume"],
                )
                df["ts"] = pd.to_datetime(df["ts"])
                if df["ts"].dt.tz is None:
                    df["ts"] = df["ts"].dt.tz_localize(IST)
                else:
                    df["ts"] = df["ts"].dt.tz_convert(IST)
                return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        except Exception as exc:
            print(f"[CANDLE-RETRY {attempt}/{retries}] {exchange}:{token} -> {exc}")
        time.sleep(1.0 * attempt)
    return pd.DataFrame()


def pick_atm_pe(spot_price: float, chain: list[dict]) -> dict:
    pe_chain = [c for c in chain if c["opt_type"] == "PE"]
    target_strike = round(spot_price / 50.0) * 50.0
    return min(pe_chain, key=lambda c: abs(c["strike"] - target_strike))


# ==========================================================
# EOD SIGNAL DETECTION & 1-MINUTE OPTION REPLAY
# ==========================================================
def extract_day_signals(spot_df: pd.DataFrame, target_date: date) -> list[dict]:
    """
    Computes 9/36 EMA on warmed-up spot bars and returns up to 3 confirmed
    bearish crossover windows for target_date, each paired with its subsequent
    EMA bullish cross-up exit timestamp (if any).
    """
    df = spot_df.copy()
    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["prev_fast"] = df["ema_fast"].shift(1)
    df["prev_slow"] = df["ema_slow"].shift(1)
    # Bar closes at ts + TIMEFRAME_MIN (causal confirmation time)
    df["close_ts"] = df["ts"] + pd.Timedelta(minutes=TIMEFRAME_MIN)

    day_df = df[df["ts"].dt.date == target_date].reset_index(drop=True)
    if day_df.empty:
        return []

    signals = []
    open_sig = None

    for _, row in day_df.iterrows():
        close_ts = row["close_ts"]
        pf, ps = row["prev_fast"], row["prev_slow"]
        ef, es = row["ema_fast"], row["ema_slow"]
        if pd.isna(pf) or pd.isna(ps):
            continue

        cross_down = (pf >= ps) and (ef < es)
        cross_up = (pf <= ps) and (ef > es)

        if open_sig is not None and cross_up:
            open_sig["ema_exit_ts"] = close_ts
            open_sig["spot_ema_exit"] = float(row["close"])
            signals.append(open_sig)
            open_sig = None

        if (
            open_sig is None
            and cross_down
            and len(signals) < MAX_TRADES_PER_DAY
            and hm_between(close_ts, START_HM, END_HM)
        ):
            open_sig = {
                "signal_no": len(signals) + 1,
                "entry_ts": close_ts,
                "spot_entry": float(row["close"]),
                "ema_exit_ts": None,
                "spot_ema_exit": None,
            }

    if open_sig is not None:
        signals.append(open_sig)

    return signals


def simulate_variant_on_1m(
    opt_1m: pd.DataFrame,
    spot_1m: pd.DataFrame,
    sig: dict,
    contract: dict,
    cfg: dict,
    target_date: date,
) -> dict | None:
    """Walks real 1-minute option OHLC bars from confirmed entry_ts to exit."""
    entry_ts = sig["entry_ts"]
    ema_exit_ts = sig["ema_exit_ts"]
    cutoff_ts = pd.Timestamp(
        year=target_date.year,
        month=target_date.month,
        day=target_date.day,
        hour=END_HM[0],
        minute=END_HM[1],
        tz=IST,
    )

    bars = opt_1m[opt_1m["ts"] >= entry_ts].reset_index(drop=True)
    if bars.empty:
        return None

    # Enter at the OPEN of the exact minute the 5m crossover confirms (zero lookahead)
    ideal_entry = float(bars.iloc[0]["open"])
    if ideal_entry <= 0:
        return None

    sl_px = round(ideal_entry * (1.0 - cfg["sl_pct"]), 2)
    tgt_px = round(ideal_entry * (1.0 + cfg["target_pct"]), 2)
    trail_steps = 0

    exit_reason = None
    ideal_exit = None
    exit_ts = None

    for i, bar in bars.iterrows():
        m_ts = bar["ts"]
        b_open = float(bar["open"])
        b_high = float(bar["high"])
        b_low = float(bar["low"])

        # 1. EMA cross-up confirmed at start of this minute
        if ema_exit_ts is not None and m_ts >= ema_exit_ts:
            exit_reason = "EMA_EXIT"
            ideal_exit = b_open
            exit_ts = m_ts
            break

        # 2. Hard 15:14 IST intraday square-off
        if m_ts >= cutoff_ts:
            exit_reason = "TIME_1514"
            ideal_exit = b_open
            exit_ts = m_ts
            break

        # 3. Conservative intrabar check: SL checked before target/trail update
        if b_low <= sl_px:
            exit_reason = "TRAIL_SL" if trail_steps > 0 else f"SL_{int(cfg['sl_pct']*100)}PCT"
            # Account for gap-through below SL on subsequent bars
            ideal_exit = min(b_open, sl_px) if i > 0 else sl_px
            exit_ts = m_ts
            break

        # 4. 100% Target check
        if b_high >= tgt_px:
            exit_reason = "TARGET_100PCT"
            ideal_exit = max(b_open, tgt_px) if i > 0 else tgt_px
            exit_ts = m_ts
            break

        # 5. Update step-trailing SL for subsequent minutes (+5% per +10% favorable move)
        fav_move = (b_high - ideal_entry) / ideal_entry
        steps = int(fav_move // cfg["trail_trigger_pct"])
        if steps > trail_steps:
            trail_steps = steps
            sl_px = round(
                ideal_entry * (1.0 - cfg["sl_pct"] + cfg["trail_step_pct"] * trail_steps),
                2,
            )

    # Fallback if 1m option data ended before 15:14
    if exit_reason is None:
        last_bar = bars.iloc[-1]
        exit_reason = "TIME_1514"
        ideal_exit = float(last_bar["close"])
        exit_ts = last_bar["ts"]

    # Match spot price at exit minute
    spot_exit = sig["spot_entry"]
    if not spot_1m.empty:
        sp = spot_1m[spot_1m["ts"] <= exit_ts]
        if not sp.empty:
            spot_exit = float(sp.iloc[-1]["close"])

    qty = contract["lotsize"]
    real_entry = round(ideal_entry * (1.0 + SLIPPAGE_PCT), 2)
    real_exit = round(max(0.05, ideal_exit * (1.0 - SLIPPAGE_PCT)), 2)

    ideal_pnl = round((ideal_exit - ideal_entry) * qty, 2)
    charges = calc_nse_option_charges(real_entry, real_exit, qty)
    real_net_pnl = round((real_exit - real_entry) * qty - charges, 2)

    return {
        "date": str(target_date),
        "timeframe_m": TIMEFRAME_MIN,
        "variant": cfg["name"],
        "signal_no": sig["signal_no"],
        "symbol": contract["symbol"],
        "lot_size": qty,
        "entry_time": entry_ts.strftime("%H:%M"),
        "exit_time": exit_ts.strftime("%H:%M"),
        "spot_entry": round(sig["spot_entry"], 2),
        "spot_exit": round(spot_exit, 2),
        "ideal_entry": round(ideal_entry, 2),
        "ideal_exit": round(ideal_exit, 2),
        "real_entry": real_entry,
        "real_exit": real_exit,
        "exit_reason": exit_reason,
        "trail_steps": trail_steps,
        "ideal_pnl": ideal_pnl,
        "charges": charges,
        "real_net_pnl": real_net_pnl,
    }


# ==========================================================
# ARCHIVER (ATM ± 5 CE & PE + NIFTY SPOT 1M)
# ==========================================================
def archive_atm_option_chain(
    smart: SmartConnect,
    chain: list[dict],
    spot_1m: pd.DataFrame,
    cached_opt_dfs: dict[str, pd.DataFrame],
    traded_symbols: set[str],
    target_date: date,
) -> int:
    """Saves today's NIFTY Spot 1m and ATM ± 5 CE/PE 1m candles to Parquet."""
    ARCHIVE_DIR.mkdir(exist_ok=True)
    if not spot_1m.empty:
        spot_file = ARCHIVE_DIR / f"nifty_spot_1m_{target_date}.parquet"
        spot_1m.to_parquet(spot_file, index=False)

    open_spot = float(spot_1m.iloc[0]["open"])
    atm_strike = round(open_spot / 50.0) * 50.0
    min_strike = atm_strike - ARCHIVE_STRIKE_RADIUS * 50.0
    max_strike = atm_strike + ARCHIVE_STRIKE_RADIUS * 50.0

    to_archive = [
        c for c in chain
        if (min_strike <= c["strike"] <= max_strike) or (c["symbol"] in traded_symbols)
    ]

    from_str = f"{target_date} 09:15"
    to_str = f"{target_date} 15:30"
    frames = []

    for c in to_archive:
        sym = c["symbol"]
        df = cached_opt_dfs.get(sym)
        if df is None:
            df = fetch_candles(smart, "NFO", c["token"], "ONE_MINUTE", from_str, to_str)
        if not df.empty:
            out = df.copy()
            out["symbol"] = sym
            out["strike"] = c["strike"]
            out["opt_type"] = c["opt_type"]
            out["expiry"] = str(c["expiry"])
            out["lot_size"] = c["lotsize"]
            frames.append(out)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        opt_file = ARCHIVE_DIR / f"nifty_opt_1m_{target_date}.parquet"
        combined.to_parquet(opt_file, index=False)
        print(f"Archived {len(frames)} contracts ({len(combined):,} rows) -> {opt_file}")
    return len(frames)


# ==========================================================
# IDEMPOTENT CSV STORAGE & CUMULATIVE SCOREBOARD
# ==========================================================
def save_trades_idempotent(target_date: date, new_rows: list[dict]) -> pd.DataFrame:
    """Replaces any prior rows for (target_date, TIMEFRAME_MIN) so manual re-runs stay clean."""
    if TRADES_CSV.exists():
        df = pd.read_csv(TRADES_CSV)
        if "timeframe_m" in df.columns:
            mask = ~((df["date"] == str(target_date)) & (df["timeframe_m"] == TIMEFRAME_MIN))
            df = df[mask].copy()
        else:
            df = df[df["date"] != str(target_date)].copy()
    else:
        df = pd.DataFrame(columns=TRADE_COLUMNS)

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)

    df = df.reindex(columns=TRADE_COLUMNS)
    df.to_csv(TRADES_CSV, index=False)
    return df


def format_cumulative_block(df: pd.DataFrame) -> str:
    sub_tf = df[df["timeframe_m"] == TIMEFRAME_MIN] if not df.empty else df
    if sub_tf.empty:
        return "No historical paper trades logged yet."

    lines = []
    for v in VARIANTS:
        vname = v["name"]
        sub = sub_tf[sub_tf["variant"] == vname]
        if sub.empty:
            lines.append(f"• <b>{vname}</b>: 0 trades")
            continue
        pnl = sub["real_net_pnl"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else float("inf")
        win_pct = (len(wins) / len(sub)) * 100.0
        pf_str = f"{pf:.2f}" if pf != float("inf") else "∞"
        lines.append(
            f"• <b>{vname}</b>: {len(sub)}T | Win {win_pct:.0f}% | "
            f"PF {pf_str} | Cum Net <b>₹{pnl.sum():+,.0f}</b>"
        )
    return "\n".join(lines)


# ==========================================================
# MAIN ENTRYPOINT
# ==========================================================
def main() -> None:
    raw_date = os.getenv("TARGET_DATE", "").strip()
    if raw_date:
        target_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
    else:
        target_date = now_ist().date()

    print(
        f"Running EOD NIFTY PE Replay for {target_date} "
        f"({TIMEFRAME_MIN}m EMA, {SLIPPAGE_PCT*100:.1f}% slip)..."
    )

    smart = connect_smartapi()

    # 1. Fetch 10 days of NIFTY Spot candles (for 9/36 EMA warmup) + target day's 1m spot candles
    tf_map = {1: "ONE_MINUTE", 3: "THREE_MINUTE", 5: "FIVE_MINUTE", 15: "FIFTEEN_MINUTE"}
    if TIMEFRAME_MIN not in tf_map:
        raise ValueError(f"Unsupported TIMEFRAME_MIN={TIMEFRAME_MIN}. Use 1, 3, 5, or 15.")

    warmup_from = (target_date - timedelta(days=10)).strftime("%Y-%m-%d 09:15")
    day_to = f"{target_date} 15:30"
    spot_tf = fetch_candles(smart, "NSE", NIFTY_SPOT_TOKEN, tf_map[TIMEFRAME_MIN], warmup_from, day_to)
    spot_1m = fetch_candles(smart, "NSE", NIFTY_SPOT_TOKEN, "ONE_MINUTE", f"{target_date} 09:15", day_to)

    if spot_1m.empty or spot_tf.empty or spot_tf[spot_tf["ts"].dt.date == target_date].empty:
        msg = (
            f"<b>NIFTY PE EOD Replay ({target_date})</b>\n"
            f"No NSE market candles found for {target_date} (weekend/holiday or market not closed yet)."
        )
        print(msg)
        send_telegram(msg)
        return

    # 2. Load nearest unexpired weekly NIFTY option chain
    weekly_chain, nearest_exp = load_nearest_nifty_chain(target_date)

    # 3. Extract confirmed 9/36 EMA bearish signals (09:30–15:14, max 3/day)
    signals = extract_day_signals(spot_tf, target_date)
    print(f"Signals found on {target_date}: {len(signals)}")

    cached_opt_dfs: dict[str, pd.DataFrame] = {}
    traded_symbols: set[str] = set()
    new_rows: list[dict] = []
    trade_details: list[str] = []

    for sig in signals:
        contract = pick_atm_pe(sig["spot_entry"], weekly_chain)
        sym = contract["symbol"]
        traded_symbols.add(sym)

        if sym not in cached_opt_dfs:
            cached_opt_dfs[sym] = fetch_candles(
                smart, "NFO", contract["token"], "ONE_MINUTE",
                f"{target_date} 09:15", day_to,
            )

        opt_1m = cached_opt_dfs[sym]
        if opt_1m.empty:
            print(f"[WARN] No 1m option data returned for {sym} on {target_date}.")
            continue

        sig_lines = [
            f"<b>#{sig['signal_no']} {sym}</b> @ {sig['entry_ts'].strftime('%H:%M')} (Spot {sig['spot_entry']:.1f})"
        ]
        for cfg in VARIANTS:
            res = simulate_variant_on_1m(opt_1m, spot_1m, sig, contract, cfg, target_date)
            if res:
                new_rows.append(res)
                sig_lines.append(
                    f"  • {cfg['name']}: {res['ideal_entry']:.1f}→{res['ideal_exit']:.1f} "
                    f"[{res['exit_reason']} @ {res['exit_time']}] | "
                    f"Ideal ₹{res['ideal_pnl']:+,.0f} | Net ₹{res['real_net_pnl']:+,.0f}"
                )
        trade_details.append("\n".join(sig_lines))

    # 4. Save paper_trades.csv (idempotent) + archive ATM ± 5 option candles
    all_trades_df = save_trades_idempotent(target_date, new_rows)
    archived_count = archive_atm_option_chain(
        smart, weekly_chain, spot_1m, cached_opt_dfs, traded_symbols, target_date
    )

    # 5. Build & send Telegram EOD report
    day_summary_lines = []
    for cfg in VARIANTS:
        vname = cfg["name"]
        vrows = [r for r in new_rows if r["variant"] == vname]
        ideal_sum = sum(r["ideal_pnl"] for r in vrows)
        real_sum = sum(r["real_net_pnl"] for r in vrows)
        day_summary_lines.append(
            f"• <b>{vname}</b> ({len(vrows)}T): Ideal <b>₹{ideal_sum:+,.0f}</b> | "
            f"Net ({SLIPPAGE_PCT*100:.1f}% slip+fees) <b>₹{real_sum:+,.0f}</b>"
        )

    cum_block = format_cumulative_block(all_trades_df)
    details_block = (
        ("\n\n" + "\n\n".join(trade_details))
        if trade_details
        else "\n<i>No 9/36 EMA cross-down signals between 09:30 and 15:14.</i>"
    )

    msg = (
        f"<b>NIFTY PE EOD Replay ({target_date})</b>\n"
        f"Expiry: {nearest_exp} | TF: {TIMEFRAME_MIN}m | Signals: {len(signals)}\n"
        f"{details_block}\n\n"
        f"<b>Today's Score:</b>\n" + "\n".join(day_summary_lines) + "\n\n"
        f"<b>Cumulative ({TIMEFRAME_MIN}m Real Net):</b>\n{cum_block}\n\n"
        f"<i>Archived {archived_count} ATM±{ARCHIVE_STRIKE_RADIUS} option contracts + Spot 1m to Parquet.</i>"
    )
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
