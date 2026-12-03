import html
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi.smartConnect import SmartConnect

IST = ZoneInfo("Asia/Kolkata")
BASELINE_CSV = Path("data/nifty200_baseline.csv")

# Scanner Filter Thresholds
MIN_PRICE = 150.0
MIN_ADR_PCT = 2.5
MIN_TOD_RVOL = 1.5
MIN_ABS_CHG_PCT = 1.0
MAX_ABS_CHG_PCT = 4.0
MIN_TURNOVER_INR = 50_000_000  # Rs 5 Crore minimum turnover
CIRCUIT_BUFFER_PCT = 0.5       # Exclude stocks within 0.5% of circuit limits
TOP_N = 5

BATCH_SIZE = 50
BATCH_SLEEP_SEC = 1.1


def send_telegram(text: str) -> None:
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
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


def wait_until_scan_time(skip_wait: bool) -> None:
    if skip_wait:
        print("skip_wait=True -> scanning immediately.")
        return

    now = datetime.now(IST)
    early_cutoff = now.replace(hour=8, minute=0, second=0, microsecond=0)
    wait_start = now.replace(hour=9, minute=5, second=0, microsecond=0)
    target = now.replace(hour=9, minute=30, second=8, microsecond=0)

    if early_cutoff <= now < wait_start:
        msg = (
            f"⚠️ <b>Scanner triggered too early</b> ({now.strftime('%H:%M IST')}).\n"
            "Trigger between <b>09:05 and 09:29 IST</b> (e.g., ~09:20) so runner minutes aren't wasted, "
            "or enable <code>skip_wait=true</code> for a test run."
        )
        send_telegram(msg)
        raise SystemExit(0)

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


def expected_prev_trading_day(today_date) -> datetime.date:
    # Mon -> Fri (3 days back), Sun -> Fri (2 days back), else yesterday (1 day back)
    wd = today_date.weekday()
    if wd == 0:
        return today_date - timedelta(days=3)
    if wd == 6:
        return today_date - timedelta(days=2)
    return today_date - timedelta(days=1)


def format_alert(
    scan_dt: datetime,
    passed: list[dict],
    runners_up: list[dict],
    total_fetched: int,
    unfetched_count: int,
    pdh_date_str: str,
    pdh_is_stale: bool,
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
    is_orb_window = not is_weekend and scan_dt.hour == 9 and scan_dt.minute == 30
    is_rvol_aligned = not is_weekend and scan_dt.hour == 9 and 30 <= scan_dt.minute <= 32

    range_label = "15m ORB" if is_orb_window else f"Session ({scan_dt.strftime('%H:%M')})"
    pdh_label = f"PDL/PDH ({pdh_date_str})" if pdh_is_stale else "PDL/PDH"

    warnings = []
    if not in_market_hours:
        warnings.append("Off-market run (last session quotes)")
    if not is_rvol_aligned:
        warnings.append("RVOL skewed (cumulative vol vs 09:15-09:30 median)")
    if pdh_is_stale:
        warnings.append(f"PDH/PDL from {pdh_date_str} (run Baseline workflow after 16:00 for fresh levels)")
    if unfetched_count > 0:
        warnings.append(f"{unfetched_count} symbols unfetched")

    lines = [
        f"<b>NIFTY 200 SCAN | {scan_dt.strftime('%d %b %H:%M:%S IST')}</b>",
        f"<i>Scanned {total_fetched} stocks | ADR&gt;={MIN_ADR_PCT}% | RVOL&gt;={MIN_TOD_RVOL}x | Chg {MIN_ABS_CHG_PCT}-{MAX_ABS_CHG_PCT}%</i>",
    ]
    if warnings:
        lines.append("⚠️ " + " | ".join(html.escape(w) for w in warnings))
    lines.append("")

    if passed:
        lines.append(f"<b>Top {len(passed)} In-Play Candidates:</b>")
        for idx, r in enumerate(passed, start=1):
            side = "🟢" if r["chg_pct"] > 0 else "🔴"
            atp_rel = "Above ATP" if r["ltp"] >= r["atp"] else "Below ATP"
            lines.append(
                f"{idx}. {side} <b>{html.escape(r['symbol'])}</b> | "
                f"₹{r['ltp']:,.2f} ({r['chg_pct']:+.2f}%)\n"
                f"   RVOL: <b>{r['tod_rvol']:.2f}x</b> | ADR: {r['adr_pct']:.1f}% | "
                f"TO: ₹{r['turnover_cr']:.1f}Cr\n"
                f"   {atp_rel} (₹{r['atp']:,.2f}) | {range_label}: ₹{r['low']:,.2f}–₹{r['high']:,.2f}\n"
                f"   {pdh_label}: ₹{r['pdl']:,.2f} / ₹{r['pdh']:,.2f}"
            )
    else:
        lines.append("<b>No stocks met all strict criteria.</b>")
        if runners_up:
            lines.append("\n<b>Closest Runners-Up (by TOD-RVOL):</b>")
            for idx, r in enumerate(runners_up, start=1):
                lines.append(
                    f"{idx}. <b>{html.escape(r['symbol'])}</b> | "
                    f"₹{r['ltp']:,.2f} ({r['chg_pct']:+.2f}%) | "
                    f"RVOL: {r['tod_rvol']:.2f}x | ADR: {r['adr_pct']:.1f}%"
                )

    lines.append("\n<i>Confirm VWAP (hlc3), closed 5m candle &amp; broker MIS eligibility on TradingView before entry.</i>")
    return "\n".join(lines)


def main() -> None:
    skip_wait = os.environ.get("SKIP_WAIT", "false").lower() == "true"

    if not BASELINE_CSV.exists():
        raise FileNotFoundError("data/nifty200_baseline.csv not found. Run Build Baseline workflow first.")

    df = pd.read_csv(BASELINE_CSV, dtype={"token": str})
    if df.empty:
        raise RuntimeError("data/nifty200_baseline.csv is empty.")

    now_ist = datetime.now(IST)
    latest_candle_date = pd.to_datetime(df["last_candle_date"]).max().date()
    pdh_is_stale = latest_candle_date < expected_prev_trading_day(now_ist.date())
    pdh_date_str = latest_candle_date.strftime("%d %b")

    # Fail-fast SmartAPI login at ~09:20
    smart_api = login_smartapi()
    print(f"Pre-flight OK ({len(df)} baselines loaded, SmartAPI authenticated).")

    wait_until_scan_time(skip_wait)

    scan_dt = datetime.now(IST)
    tokens = df["token"].astype(str).str.strip().tolist()
    quotes, unfetched = fetch_quotes_bulk(smart_api, tokens)

    if not quotes:
        raise RuntimeError("Zero quotes returned from SmartAPI /market/v1/quote/. Check API key / Static IP / session.")

    passed = []
    runners_up = []

    for row in df.to_dict("records"):
        tok = str(row["token"]).strip()
        q = quotes.get(tok)
        if not q:
            continue

        ltp = float(q.get("ltp") or 0)
        high = float(q.get("high") or ltp)
        low = float(q.get("low") or ltp)
        prev_close = float(q.get("close") or row["prev_close"] or 0)
        atp = float(q.get("avgPrice") or 0)
        vol = float(q.get("tradeVolume") or 0)
        uc = float(q.get("upperCircuit") or 0)
        lc = float(q.get("lowerCircuit") or 0)
        med_vol = float(row["med_15m_vol"] or 0)
        adr_pct = float(row["adr_pct"] or 0)

        if ltp < MIN_PRICE or prev_close <= 0 or med_vol <= 0 or vol <= 0:
            continue

        eff_atp = atp if atp > 0 else ltp
        chg_pct = (ltp - prev_close) / prev_close * 100.0
        tod_rvol = vol / med_vol
        turnover = eff_atp * vol

        near_uc = uc > 0 and ((uc - ltp) / uc * 100.0) <= CIRCUIT_BUFFER_PCT
        near_lc = lc > 0 and ((ltp - lc) / lc * 100.0) <= CIRCUIT_BUFFER_PCT
        if near_uc or near_lc:
            continue

        entry = {
            "symbol": row["symbol"],
            "ltp": ltp,
            "chg_pct": chg_pct,
            "tod_rvol": tod_rvol,
            "adr_pct": adr_pct,
            "turnover_cr": turnover / 1e7,
            "atp": eff_atp,
            "high": high,
            "low": low,
            "pdh": float(row["pdh"]),
            "pdl": float(row["pdl"]),
        }

        if (
            turnover >= MIN_TURNOVER_INR
            and adr_pct >= MIN_ADR_PCT
            and tod_rvol >= MIN_TOD_RVOL
            and MIN_ABS_CHG_PCT <= abs(chg_pct) <= MAX_ABS_CHG_PCT
        ):
            passed.append(entry)
        elif turnover >= MIN_TURNOVER_INR and abs(chg_pct) >= 0.75:
            runners_up.append(entry)

    passed.sort(key=lambda x: x["tod_rvol"], reverse=True)
    runners_up.sort(key=lambda x: x["tod_rvol"], reverse=True)

    msg = format_alert(
        scan_dt=scan_dt,
        passed=passed[:TOP_N],
        runners_up=runners_up[:3],
        total_fetched=len(quotes),
        unfetched_count=len(unfetched),
        pdh_date_str=pdh_date_str,
        pdh_is_stale=pdh_is_stale,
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
