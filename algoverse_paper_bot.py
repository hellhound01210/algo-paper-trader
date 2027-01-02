import csv
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

# ==========================================================
# STRATEGY & SHADOW TRACKER CONFIG
# ==========================================================
IST = timezone(timedelta(hours=5, minutes=30))
NIFTY_SPOT_TOKEN = "99926000"
SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

TIMEFRAME_MIN = 5          # 5-minute NIFTY Spot candles
EMA_FAST = 9
EMA_SLOW = 36
START_HM = (9, 30)         # Entry window start (IST)
END_HM = (15, 14)          # Hard intraday square-off (IST)
EXIT_LOOP_HM = (15, 15)    # Bot shutdown (safely inside 6h GitHub Actions cap)
MAX_SIGNALS_PER_DAY = 3
POLL_SECONDS = 5           # Live option quote check interval while any trade is open

# Parallel variants tracked on every live signal (add more rows anytime)
VARIANTS = [
    {
        "name": "EXACT_5SL",
        "sl_pct": 0.05,            # Algoverse exact 5% SL
        "trail_trigger_pct": 0.10, # Every +10% favorable move...
        "trail_step_pct": 0.05,    # ...raises SL by +5%
        "target_pct": 1.00,        # 100% target on premium
    },
    {
        "name": "SHADOW_15SL",
        "sl_pct": 0.15,            # Wider 15% SL shadow test
        "trail_trigger_pct": 0.10,
        "trail_step_pct": 0.05,
        "target_pct": 1.00,
    },
]

TRADES_CSV = Path("paper_trades.csv")
TICKS_DIR = Path("option_ticks")


# ==========================================================
# UTILITIES: TIME, TELEGRAM, NSE CHARGES
# ==========================================================
def now_ist() -> datetime:
    return datetime.now(IST)


def hm_ge(dt: datetime, hm: tuple[int, int]) -> bool:
    return (dt.hour, dt.minute) >= hm


def expected_closed_bar_start(now: datetime, tf_min: int) -> datetime:
    floored_min = (now.minute // tf_min) * tf_min
    return now.replace(minute=floored_min, second=0, microsecond=0) - timedelta(minutes=tf_min)


def send_telegram(msg: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        print(f"[TG-SKIP] {msg}")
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
    """2026-2027 NSE Options round-trip charges (₹20/order flat broker)."""
    buy_val = buy_px * qty
    sell_val = sell_px * qty
    turnover = buy_val + sell_val

    brokerage = 40.0                 # ₹20 buy + ₹20 sell
    stt = 0.0015 * sell_val          # 0.15% on sell premium (eff. Apr 2026)
    exch_txn = 0.0003553 * turnover  # ₹3,552.99/cr NSE options txn charge
    sebi = 0.000001 * turnover       # ₹10/cr
    stamp = 0.00003 * buy_val        # 0.003% on buy side
    gst = 0.18 * (brokerage + exch_txn + sebi)
    return round(brokerage + stt + exch_txn + sebi + stamp + gst, 2)


# ==========================================================
# SMARTAPI HELPERS
# ==========================================================
def connect_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"]
    client_id = os.environ["ANGEL_CLIENT_ID"]
    mpin = os.environ["ANGEL_MPIN"]
    totp_secret = os.environ["ANGEL_TOTP_SECRET"]

    smart = SmartConnect(api_key=api_key)
    totp = pyotp.TOTP(totp_secret).now()
    session = smart.generateSession(client_id, mpin, totp)
    if not session or not session.get("status"):
        raise RuntimeError(f"SmartAPI login failed: {session}")
    return smart


def load_nifty_pe_contracts() -> list[dict]:
    """Downloads Angel One ScripMaster and filters nearest-expiry NIFTY PE options."""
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

    today = now_ist().date()
    contracts = []
    for item in data:
        if (
            item.get("exch_seg") == "NFO"
            and item.get("instrumenttype") == "OPTIDX"
            and item.get("name") == "NIFTY"
            and str(item.get("symbol", "")).endswith("PE")
        ):
            try:
                exp_date = datetime.strptime(item["expiry"], "%d%b%Y").date()
                if exp_date >= today:
                    contracts.append({
                        "token": str(item["token"]),
                        "symbol": item["symbol"],
                        "expiry": exp_date,
                        "strike": float(item["strike"]) / 100.0,
                        "lotsize": int(float(item["lotsize"])),
                    })
            except Exception:
                continue

    if not contracts:
        raise RuntimeError("No active NIFTY PE contracts found in ScripMaster.")

    nearest_expiry = min(c["expiry"] for c in contracts)
    weekly_chain = [c for c in contracts if c["expiry"] == nearest_expiry]
    print(f"Loaded {len(weekly_chain)} NIFTY PE strikes for nearest expiry {nearest_expiry}.")
    return weekly_chain


def pick_atm_pe(spot_price: float, chain: list[dict]) -> dict:
    target_strike = round(spot_price / 50.0) * 50.0
    return min(chain, key=lambda c: abs(c["strike"] - target_strike))


def fetch_closed_spot_candles(smart: SmartConnect) -> pd.DataFrame:
    """Fetches last 7 days of 5m NIFTY Spot candles, excluding any still-forming bar."""
    now = now_ist()
    from_dt = (now - timedelta(days=7)).strftime("%Y-%m-%d 09:15")
    to_dt = now.strftime("%Y-%m-%d %H:%M")

    try:
        res = smart.getCandleData({
            "exchange": "NSE",
            "symboltoken": NIFTY_SPOT_TOKEN,
            "interval": "FIVE_MINUTE",
            "fromdate": from_dt,
            "todate": to_dt,
        })
    except Exception as exc:
        print(f"[CANDLE-ERR] {exc}")
        return pd.DataFrame()

    if not res or not res.get("status") or not res.get("data"):
        return pd.DataFrame()

    df = pd.DataFrame(res["data"], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"])
    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize(IST)
    else:
        df["ts"] = df["ts"].dt.tz_convert(IST)

    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    # Keep only COMPLETED 5-minute candles (no repainting)
    cutoff = now - timedelta(minutes=TIMEFRAME_MIN)
    df = df[df["ts"] <= cutoff].copy()
    if len(df) < EMA_SLOW + 2:
        return pd.DataFrame()

    df["ema_fast"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    return df


def fetch_option_quote(smart: SmartConnect, contract: dict) -> dict | None:
    """Fetches live LTP plus real Best Bid and Best Ask for the ATM PE."""
    token = contract["token"]
    try:
        res = smart.getMarketData(mode="FULL", exchangeTokens={"NFO": [token]})
        fetched = (res or {}).get("data", {}).get("fetched", [])
        if fetched:
            q = fetched[0]
            ltp = float(q.get("ltp") or 0.0)
            depth = q.get("depth") or {}
            buys = depth.get("buy") or []
            sells = depth.get("sell") or []
            best_bid = float(buys[0].get("price") or 0.0) if buys and isinstance(buys[0], dict) else 0.0
            best_ask = float(sells[0].get("price") or 0.0) if sells and isinstance(sells[0], dict) else 0.0
            if ltp > 0:
                return {
                    "ltp": ltp,
                    "bid": best_bid if best_bid > 0 else ltp,
                    "ask": best_ask if best_ask > 0 else ltp,
                }
    except Exception as exc:
        print(f"[QUOTE-FULL-WARN] {exc}")

    # Fallback to basic LTP endpoint
    try:
        res = smart.ltpData("NFO", contract["symbol"], token)
        ltp = float((res or {}).get("data", {}).get("ltp") or 0.0)
        if ltp > 0:
            return {"ltp": ltp, "bid": ltp, "ask": ltp}
    except Exception as exc:
        print(f"[QUOTE-LTP-ERR] {exc}")
    return None


# ==========================================================
# CSV LOGGING & CUMULATIVE SCOREBOARD
# ==========================================================
def append_trade_log(row: dict) -> None:
    fields = [
        "date", "variant", "signal_no", "symbol", "lot_size",
        "entry_time", "exit_time", "spot_entry", "spot_exit",
        "ideal_entry", "ideal_exit", "real_entry_ask", "real_exit_bid",
        "exit_reason", "trail_steps", "ideal_pnl", "charges", "real_net_pnl",
    ]
    write_header = not TRADES_CSV.exists()
    with TRADES_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_tick_log(symbol: str, quote: dict, sl_map: dict[str, str]) -> None:
    TICKS_DIR.mkdir(exist_ok=True)
    tick_file = TICKS_DIR / f"ticks_{now_ist().strftime('%Y-%m-%d')}.csv"
    write_header = not tick_file.exists()
    variant_cols = [f"sl_{v['name']}" for v in VARIANTS]
    with tick_file.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "symbol", "ltp", "bid", "ask"] + variant_cols)
        writer.writerow([
            now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            symbol,
            quote["ltp"],
            quote["bid"],
            quote["ask"],
        ] + [sl_map.get(v["name"], "") for v in VARIANTS])


def build_cumulative_summary() -> str:
    if not TRADES_CSV.exists():
        return "No historical paper trades logged yet."
    try:
        df = pd.read_csv(TRADES_CSV)
        if df.empty or "variant" not in df.columns:
            return "No cumulative trade stats yet."
        lines = []
        for v in VARIANTS:
            vname = v["name"]
            sub = df[df["variant"] == vname]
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
    except Exception as exc:
        return f"Cumulative summary error: {exc}"


# ==========================================================
# MAIN PAPER-TRADING LOOP
# ==========================================================
def main() -> None:
    today = now_ist().date()
    print(f"Starting Algoverse NIFTY PE Paper + Shadow Bot for {today}...")

    smart = connect_smartapi()
    weekly_chain = load_nifty_pe_contracts()
    nearest_exp = weekly_chain[0]["expiry"]
    lot_size = weekly_chain[0]["lotsize"]

    # Wait until 09:25 IST so at least one completed candle exists to detect holidays
    while now_ist().hour == 9 and now_ist().minute < 25:
        time.sleep(5)

    # Holiday check: wait up to 09:32 IST for today's first closed 5m candle
    holiday_checked = False
    while not holiday_checked and not hm_ge(now_ist(), EXIT_LOOP_HM):
        df_init = fetch_closed_spot_candles(smart)
        if not df_init.empty and df_init.iloc[-1]["ts"].date() == today:
            holiday_checked = True
            break
        if hm_ge(now_ist(), (9, 32)):
            msg = f"<b>NIFTY PE Paper Bot ({today})</b>\nNo live NIFTY candles by 09:32 IST (NSE holiday). Exiting."
            print(msg)
            send_telegram(msg)
            return
        time.sleep(15)

    variant_desc = " vs ".join(f"{v['name']} ({int(v['sl_pct']*100)}% SL)" for v in VARIANTS)
    send_telegram(
        f"<b>NIFTY ATM PE Paper Bot Active</b>\n"
        f"Date: {today} | Expiry: {nearest_exp} | Lot: {lot_size}\n"
        f"Trackers: <b>{variant_desc}</b>\n"
        f"Rules: 9/36 EMA (5m) | Trail 10%→5% | Tgt 100% | Max {MAX_SIGNALS_PER_DAY}/day"
    )

    # Per-variant runtime state
    states = {
        v["name"]: {
            "cfg": v,
            "pos": None,
            "day_trades": 0,
            "day_ideal_pnl": 0.0,
            "day_real_pnl": 0.0,
        }
        for v in VARIANTS
    }

    signals_today = 0
    active_contract: dict | None = None
    last_quote: dict | None = None
    last_spot_px = 0.0
    last_bar_ts: pd.Timestamp | None = None
    last_candle_poll = 0.0

    def any_open() -> bool:
        return any(s["pos"] is not None for s in states.values())

    def close_variant(vname: str, quote: dict, spot_px: float, reason: str) -> None:
        st = states[vname]
        pos = st["pos"]
        if pos is None:
            return

        exit_ts = now_ist().strftime("%H:%M:%S")
        qty = pos["lot_size"]
        ideal_exit = quote["ltp"]
        real_exit = quote["bid"] if quote["bid"] > 0 else ideal_exit

        ideal_pnl = round((ideal_exit - pos["ideal_entry"]) * qty, 2)
        charges = calc_nse_option_charges(pos["real_entry"], real_exit, qty)
        real_net_pnl = round((real_exit - pos["real_entry"]) * qty - charges, 2)

        st["day_trades"] += 1
        st["day_ideal_pnl"] += ideal_pnl
        st["day_real_pnl"] += real_net_pnl

        append_trade_log({
            "date": str(today),
            "variant": vname,
            "signal_no": pos["signal_no"],
            "symbol": pos["symbol"],
            "lot_size": qty,
            "entry_time": pos["entry_time"],
            "exit_time": exit_ts,
            "spot_entry": round(pos["spot_entry"], 2),
            "spot_exit": round(spot_px, 2),
            "ideal_entry": pos["ideal_entry"],
            "ideal_exit": ideal_exit,
            "real_entry_ask": pos["real_entry"],
            "real_exit_bid": real_exit,
            "exit_reason": reason,
            "trail_steps": pos["trail_steps"],
            "ideal_pnl": ideal_pnl,
            "charges": charges,
            "real_net_pnl": real_net_pnl,
        })

        send_telegram(
            f"<b>EXIT [{vname}] #{pos['signal_no']} ({reason})</b>\n"
            f"{pos['symbol']} (Qty {qty})\n"
            f"Ideal: {pos['ideal_entry']:.2f} → {ideal_exit:.2f} (<b>₹{ideal_pnl:+,.0f}</b>)\n"
            f"Real Ask/Bid: {pos['real_entry']:.2f} → {real_exit:.2f} | Fees ₹{charges:.0f}\n"
            f"<b>Net Real P&L: ₹{real_net_pnl:+,.0f}</b> | Trail Steps: {pos['trail_steps']}"
        )
        st["pos"] = None

    while not hm_ge(now_ist(), EXIT_LOOP_HM):
        now = now_ist()

        # 1. Hard 15:14 IST square-off for all still-open trackers
        if any_open() and hm_ge(now, END_HM):
            q = fetch_option_quote(smart, active_contract) if active_contract else None
            q = q or last_quote
            if q:
                for vname in list(states.keys()):
                    if states[vname]["pos"] is not None:
                        close_variant(vname, q, last_spot_px, "TIME_1514")
            break

        # 2. Live option monitoring every 5s whenever ANY tracker is open
        if any_open() and active_contract is not None:
            q = fetch_option_quote(smart, active_contract)
            if q:
                last_quote = q
                ltp = q["ltp"]

                sl_map = {
                    vname: (f"{st['pos']['sl_px']:.2f}" if st["pos"] is not None else "CLOSED")
                    for vname, st in states.items()
                }
                append_tick_log(active_contract["symbol"], q, sl_map)

                for vname, st in states.items():
                    pos = st["pos"]
                    if pos is None:
                        continue
                    cfg = st["cfg"]

                    if ltp <= pos["sl_px"]:
                        reason = "TRAIL_SL" if pos["trail_steps"] > 0 else f"SL_{int(cfg['sl_pct']*100)}PCT"
                        close_variant(vname, q, last_spot_px, reason)
                    elif ltp >= pos["tgt_px"]:
                        close_variant(vname, q, last_spot_px, "TARGET_100PCT")
                    else:
                        fav_move = (ltp - pos["ideal_entry"]) / pos["ideal_entry"]
                        steps = int(fav_move // cfg["trail_trigger_pct"])
                        if steps > pos["trail_steps"]:
                            pos["trail_steps"] = steps
                            pos["sl_px"] = round(
                                pos["ideal_entry"] * (1.0 - cfg["sl_pct"] + cfg["trail_step_pct"] * steps),
                                2,
                            )
                            send_telegram(
                                f"<b>TRAIL SL UP [{vname}] #{pos['signal_no']}</b>\n"
                                f"{pos['symbol']} LTP: {ltp:.2f} (+{fav_move*100:.1f}%)\n"
                                f"New SL: {pos['sl_px']:.2f} (Step {steps})"
                            )

                if not any_open():
                    active_contract = None

        # 3. Poll closed 5m NIFTY Spot candles only when a new bar should be ready
        expected_ts = expected_closed_bar_start(now, TIMEFRAME_MIN)
        need_new_bar = (last_bar_ts is None) or (last_bar_ts < expected_ts)
        past_bar_settle = (now.minute % TIMEFRAME_MIN != 0) or (now.second >= 5)

        if (
            need_new_bar
            and past_bar_settle
            and (time.time() - last_candle_poll >= 10)
            and hm_ge(now, START_HM)
            and not hm_ge(now, END_HM)
        ):
            last_candle_poll = time.time()
            df = fetch_closed_spot_candles(smart)

            if not df.empty and len(df) >= 2:
                prev_bar = df.iloc[-2]
                curr_bar = df.iloc[-1]
                bar_ts = curr_bar["ts"]
                last_spot_px = float(curr_bar["close"])

                if bar_ts.date() == today and (last_bar_ts is None or bar_ts > last_bar_ts):
                    last_bar_ts = bar_ts
                    cross_down = (
                        prev_bar["ema_fast"] >= prev_bar["ema_slow"]
                        and curr_bar["ema_fast"] < curr_bar["ema_slow"]
                    )
                    cross_up = (
                        prev_bar["ema_fast"] <= prev_bar["ema_slow"]
                        and curr_bar["ema_fast"] > curr_bar["ema_slow"]
                    )

                    # Exit all still-open trackers on EMA cross-up
                    if cross_up and any_open() and active_contract is not None:
                        q = fetch_option_quote(smart, active_contract) or last_quote
                        if q:
                            for vname in list(states.keys()):
                                if states[vname]["pos"] is not None:
                                    close_variant(vname, q, last_spot_px, "EMA_EXIT")
                            active_contract = None

                    # Open both trackers on EMA cross-down
                    elif cross_down and (not any_open()) and (signals_today < MAX_SIGNALS_PER_DAY):
                        contract = pick_atm_pe(last_spot_px, weekly_chain)
                        q = fetch_option_quote(smart, contract)
                        if q:
                            signals_today += 1
                            active_contract = contract
                            last_quote = q
                            entry_ltp = q["ltp"]
                            entry_ask = q["ask"] if q["ask"] > 0 else entry_ltp
                            entry_ts = now_ist().strftime("%H:%M:%S")

                            sl_lines = []
                            sl_map = {}
                            for vname, st in states.items():
                                cfg = st["cfg"]
                                sl_px = round(entry_ltp * (1.0 - cfg["sl_pct"]), 2)
                                tgt_px = round(entry_ltp * (1.0 + cfg["target_pct"]), 2)
                                st["pos"] = {
                                    "signal_no": signals_today,
                                    "symbol": contract["symbol"],
                                    "lot_size": contract["lotsize"],
                                    "entry_time": entry_ts,
                                    "spot_entry": last_spot_px,
                                    "ideal_entry": entry_ltp,
                                    "real_entry": entry_ask,
                                    "sl_px": sl_px,
                                    "tgt_px": tgt_px,
                                    "trail_steps": 0,
                                }
                                sl_lines.append(
                                    f"• {vname}: SL <b>{sl_px:.2f}</b> (-{int(cfg['sl_pct']*100)}%) | Tgt {tgt_px:.2f}"
                                )
                                sl_map[vname] = f"{sl_px:.2f}"

                            append_tick_log(contract["symbol"], q, sl_map)
                            send_telegram(
                                f"<b>BUY PE SIGNAL #{signals_today}</b> (9/36 EMA Cross-Down)\n"
                                f"Spot: {last_spot_px:.2f} | Contract: <b>{contract['symbol']}</b>\n"
                                f"LTP: {entry_ltp:.2f} | Ask: {entry_ask:.2f} | Spread: {entry_ask - q['bid']:.2f}\n"
                                + "\n".join(sl_lines)
                            )

        time.sleep(POLL_SECONDS if any_open() else 10)

    # End-of-day side-by-side summary + cumulative scoreboard
    today_lines = []
    for v in VARIANTS:
        st = states[v["name"]]
        today_lines.append(
            f"• <b>{v['name']}</b> ({st['day_trades']}T): "
            f"Ideal <b>₹{st['day_ideal_pnl']:+,.0f}</b> | "
            f"Real Net <b>₹{st['day_real_pnl']:+,.0f}</b>"
        )

    cum_block = build_cumulative_summary()
    send_telegram(
        f"<b>EOD Scoreboard ({today})</b>\n"
        f"Signals Fired: {signals_today}\n\n"
        f"<b>Today:</b>\n" + "\n".join(today_lines) + "\n\n"
        f"<b>All-Time Cumulative (Real Net):</b>\n{cum_block}"
    )
    print(f"Finished {today} | Signals={signals_today}\n{cum_block}")


if __name__ == "__main__":
    main()
