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
# STRATEGY CONFIG (EXACT ALGOVERSE BEARISH EMA RULES)
# ==========================================================
IST = timezone(timedelta(hours=5, minutes=30))
NIFTY_SPOT_TOKEN = "99926000"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

TIMEFRAME_MIN = 5          # 5-minute NIFTY Spot candles
EMA_FAST = 9
EMA_SLOW = 36
START_HM = (9, 30)         # Entry window start (IST)
END_HM = (15, 14)          # Hard intraday square-off (IST)
EXIT_LOOP_HM = (15, 15)    # Stop bot loop (stays safely inside 6h GH Actions cap)
MAX_TRADES_PER_DAY = 3

SL_PCT = 0.05              # 5% initial SL on option premium
TRAIL_TRIGGER_PCT = 0.10   # Every +10% favorable move...
TRAIL_STEP_PCT = 0.05      # ...raises SL by +5%
TARGET_PCT = 1.00          # 100% target on option premium
POLL_SECONDS = 5           # Live option quote check interval while in trade

TRADES_CSV = Path("paper_trades.csv")
TICKS_DIR = Path("option_ticks")


# ==========================================================
# UTILITIES: TIME, TELEGRAM, NSE CHARGES
# ==========================================================
def now_ist() -> datetime:
    return datetime.now(IST)


def hm_ge(dt: datetime, hm: tuple[int, int]) -> bool:
    return (dt.hour, dt.minute) >= hm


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
    """2026-2027 NSE Options round-trip charges (₹20/order broker)."""
    buy_val = buy_px * qty
    sell_val = sell_px * qty
    turnover = buy_val + sell_val

    brokerage = 40.0
    stt = 0.0015 * sell_val          # 0.15% on sell premium
    exch_txn = 0.0003553 * turnover  # 0.03553% NSE options txn
    sebi = 0.000001 * turnover       # ₹10 per crore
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
    """Downloads Angel One ScripMaster and filters active NIFTY Put options."""
    resp = requests.get(SCRIP_MASTER_URL, timeout=60)
    resp.raise_for_status()
    today = now_ist().date()

    contracts = []
    for item in resp.json():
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

    res = smart.getCandleData({
        "exchange": "NSE",
        "symboltoken": NIFTY_SPOT_TOKEN,
        "interval": "FIVE_MINUTE",
        "fromdate": from_dt,
        "todate": to_dt,
    })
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
            ltp = float(q.get("ltp", 0.0))
            buys = q.get("depth", {}).get("buy", [])
            sells = q.get("depth", {}).get("sell", [])
            best_bid = float(buys[0]["price"]) if buys and buys[0].get("price") else ltp
            best_ask = float(sells[0]["price"]) if sells and sells[0].get("price") else ltp
            if ltp > 0:
                return {"ltp": ltp, "bid": best_bid, "ask": best_ask}
    except Exception as exc:
        print(f"[QUOTE-FULL-WARN] {exc}")

    # Fallback to basic LTP endpoint
    try:
        res = smart.ltpData("NFO", contract["symbol"], token)
        ltp = float((res or {}).get("data", {}).get("ltp", 0.0))
        if ltp > 0:
            return {"ltp": ltp, "bid": ltp, "ask": ltp}
    except Exception as exc:
        print(f"[QUOTE-LTP-ERR] {exc}")
    return None


# ==========================================================
# CSV LOGGING
# ==========================================================
def append_trade_log(row: dict) -> None:
    fields = [
        "date", "trade_no", "symbol", "lot_size", "entry_time", "exit_time",
        "spot_entry", "spot_exit", "ideal_entry", "ideal_exit",
        "real_entry_ask", "real_exit_bid", "exit_reason", "trail_steps",
        "ideal_pnl", "charges", "real_net_pnl",
    ]
    write_header = not TRADES_CSV.exists()
    with TRADES_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_tick_log(symbol: str, quote: dict, sl_px: float, trail_steps: int) -> None:
    TICKS_DIR.mkdir(exist_ok=True)
    tick_file = TICKS_DIR / f"ticks_{now_ist().strftime('%Y-%m-%d')}.csv"
    write_header = not tick_file.exists()
    with tick_file.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "symbol", "ltp", "bid", "ask", "sl_px", "trail_steps"])
        writer.writerow([
            now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            symbol,
            quote["ltp"],
            quote["bid"],
            quote["ask"],
            round(sl_px, 2),
            trail_steps,
        ])


# ==========================================================
# MAIN PAPER-TRADING LOOP
# ==========================================================
def main() -> None:
    today = now_ist().date()
    print(f"Starting Algoverse NIFTY PE Paper Bot for {today}...")

    smart = connect_smartapi()
    weekly_chain = load_nifty_pe_contracts()
    nearest_exp = weekly_chain[0]["expiry"]
    lot_size = weekly_chain[0]["lotsize"]

    # Wait until 09:25 IST so at least one candle exists to detect NSE holidays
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

    send_telegram(
        f"<b>NIFTY ATM PE Paper Bot Active</b>\n"
        f"Date: {today} | Expiry: {nearest_exp} | Lot: {lot_size}\n"
        f"Rules: 9/36 EMA (5m) | SL 5% | Trail 10%→5% | Tgt 100% | Max 3/day"
    )

    in_trade = False
    trades_today = 0
    day_ideal_pnl = 0.0
    day_real_pnl = 0.0
    last_bar_ts = None
    last_candle_poll = 0.0

    # Active trade state
    pos: dict = {}

    def close_position(quote: dict, spot_px: float, reason: str) -> None:
        nonlocal in_trade, day_ideal_pnl, day_real_pnl, pos
        exit_ts = now_ist().strftime("%H:%M:%S")
        qty = pos["lot_size"]
        ideal_exit = quote["ltp"]
        real_exit = quote["bid"] if quote["bid"] > 0 else ideal_exit

        ideal_pnl = round((ideal_exit - pos["ideal_entry"]) * qty, 2)
        charges = calc_nse_option_charges(pos["real_entry"], real_exit, qty)
        real_net_pnl = round((real_exit - pos["real_entry"]) * qty - charges, 2)

        day_ideal_pnl += ideal_pnl
        day_real_pnl += real_net_pnl

        append_trade_log({
            "date": str(today),
            "trade_no": pos["trade_no"],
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
            f"<b>EXIT #{pos['trade_no']} [{reason}]</b>\n"
            f"{pos['symbol']} (Qty {qty})\n"
            f"Ideal: {pos['ideal_entry']:.2f} → {ideal_exit:.2f} (<b>₹{ideal_pnl:+,.0f}</b>)\n"
            f"Real Ask/Bid: {pos['real_entry']:.2f} → {real_exit:.2f} | Fees ₹{charges:.0f}\n"
            f"<b>Net Real P&L: ₹{real_net_pnl:+,.0f}</b> | Trail Steps: {pos['trail_steps']}"
        )
        in_trade = False
        pos = {}

    last_spot_px = 0.0

    while not hm_ge(now_ist(), EXIT_LOOP_HM):
        now = now_ist()

        # 1. Hard 15:14 IST square-off
        if in_trade and hm_ge(now, END_HM):
            q = fetch_option_quote(smart, pos["contract"])
            if q:
                close_position(q, last_spot_px, "TIME_1514")
            break

        # 2. Live option monitoring every 5s when in a trade
        if in_trade:
            q = fetch_option_quote(smart, pos["contract"])
            if q:
                ltp = q["ltp"]
                append_tick_log(pos["symbol"], q, pos["sl_px"], pos["trail_steps"])

                # Check SL / Target on live LTP
                if ltp <= pos["sl_px"]:
                    reason = "TRAIL_SL" if pos["trail_steps"] > 0 else "SL_5PCT"
                    close_position(q, last_spot_px, reason)
                elif ltp >= pos["tgt_px"]:
                    close_position(q, last_spot_px, "TARGET_100PCT")
                else:
                    # Step-trailing SL: +5% for every +10% move in favor
                    fav_move = (ltp - pos["ideal_entry"]) / pos["ideal_entry"]
                    steps = int(fav_move // TRAIL_TRIGGER_PCT)
                    if steps > pos["trail_steps"]:
                        pos["trail_steps"] = steps
                        pos["sl_px"] = round(
                            pos["ideal_entry"] * (1.0 - SL_PCT + TRAIL_STEP_PCT * steps), 2
                        )
                        send_telegram(
                            f"<b>TRAIL SL UP #{pos['trade_no']}</b>\n"
                            f"{pos['symbol']} LTP: {ltp:.2f} (+{fav_move*100:.1f}%)\n"
                            f"New SL: {pos['sl_px']:.2f} (Step {steps})"
                        )

        # 3. Poll closed 5m NIFTY Spot candles right after each 5m boundary (or every 30s)
        due_for_bar = (now.minute % TIMEFRAME_MIN == 0 and now.second >= 4) or (
            time.time() - last_candle_poll >= 30
        )
        if due_for_bar and hm_ge(now, START_HM) and not hm_ge(now, END_HM):
            last_candle_poll = time.time()
            df = fetch_closed_spot_candles(smart)

            if not df.empty and len(df) >= 2:
                prev_bar = df.iloc[-2]
                curr_bar = df.iloc[-1]
                bar_ts = curr_bar["ts"]
                last_spot_px = float(curr_bar["close"])

                if bar_ts.date() == today and bar_ts != last_bar_ts:
                    last_bar_ts = bar_ts
                    cross_down = (
                        prev_bar["ema_fast"] >= prev_bar["ema_slow"]
                        and curr_bar["ema_fast"] < curr_bar["ema_slow"]
                    )
                    cross_up = (
                        prev_bar["ema_fast"] <= prev_bar["ema_slow"]
                        and curr_bar["ema_fast"] > curr_bar["ema_slow"]
                    )

                    # Exit on EMA cross-up
                    if in_trade and cross_up:
                        q = fetch_option_quote(smart, pos["contract"])
                        if q:
                            close_position(q, last_spot_px, "EMA_EXIT")

                    # Entry on EMA cross-down
                    elif (not in_trade) and cross_down and (trades_today < MAX_TRADES_PER_DAY):
                        contract = pick_atm_pe(last_spot_px, weekly_chain)
                        q = fetch_option_quote(smart, contract)
                        if q:
                            trades_today += 1
                            entry_ltp = q["ltp"]
                            entry_ask = q["ask"] if q["ask"] > 0 else entry_ltp
                            sl_px = round(entry_ltp * (1.0 - SL_PCT), 2)
                            tgt_px = round(entry_ltp * (1.0 + TARGET_PCT), 2)

                            pos = {
                                "trade_no": trades_today,
                                "contract": contract,
                                "symbol": contract["symbol"],
                                "lot_size": contract["lotsize"],
                                "entry_time": now_ist().strftime("%H:%M:%S"),
                                "spot_entry": last_spot_px,
                                "ideal_entry": entry_ltp,
                                "real_entry": entry_ask,
                                "sl_px": sl_px,
                                "tgt_px": tgt_px,
                                "trail_steps": 0,
                            }
                            in_trade = True
                            append_tick_log(pos["symbol"], q, sl_px, 0)
                            send_telegram(
                                f"<b>BUY PE #{trades_today}</b> (9/36 EMA Cross-Down)\n"
                                f"Spot: {last_spot_px:.2f} | Contract: <b>{contract['symbol']}</b>\n"
                                f"LTP: {entry_ltp:.2f} | Ask: {entry_ask:.2f} | Spread: {entry_ask - q['bid']:.2f}\n"
                                f"SL (-5%): {sl_px:.2f} | Target (+100%): {tgt_px:.2f}"
                            )

        time.sleep(POLL_SECONDS if in_trade else 10)

    # End-of-day summary
    send_telegram(
        f"<b>EOD Summary ({today})</b>\n"
        f"Trades: {trades_today}\n"
        f"Ideal P&L (0 slip/cost): <b>₹{day_ideal_pnl:+,.0f}</b>\n"
        f"Real Net P&L (Bid/Ask + Fees): <b>₹{day_real_pnl:+,.0f}</b>"
    )
    print(f"Finished {today}: trades={trades_today}, ideal={day_ideal_pnl}, real={day_real_pnl}")


if __name__ == "__main__":
    main()
