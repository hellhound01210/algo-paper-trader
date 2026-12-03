import io
import json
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
DATA_DIR = Path("data")
BASELINE_CSV = DATA_DIR / "nifty200_baseline.csv"
LOCAL_CONSTITUENTS_CSV = DATA_DIR / "ind_nifty200list.csv"

NIFTY200_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]

CANDLE_PACE_SEC = 1.1  # Defensive pacing (~40-50 req/min incl. latency)
LOOKBACK_CALENDAR_DAYS = 40  # Safely under FIVE_MINUTE (100d) & ONE_DAY (2000d) caps


def extract_eq_symbols(df: pd.DataFrame) -> list[str]:
    if "Series" in df.columns:
        df = df[df["Series"].astype(str).str.strip().str.upper() == "EQ"]
    return df["Symbol"].dropna().astype(str).str.strip().drop_duplicates().tolist()


def fetch_nifty200_symbols() -> list[str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    try:
        resp = requests.get(NIFTY200_URL, headers=headers, timeout=25)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if "Symbol" in df.columns and len(df) >= 180:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(LOCAL_CONSTITUENTS_CSV, index=False)
            symbols = extract_eq_symbols(df)
            print(f"Loaded {len(symbols)} NIFTY 200 EQ symbols from niftyindices.com")
            return symbols
    except Exception as exc:
        print(f"Warning: live NIFTY 200 fetch failed ({exc}); checking local fallback...")

    if LOCAL_CONSTITUENTS_CSV.exists():
        df = pd.read_csv(LOCAL_CONSTITUENTS_CSV)
        symbols = extract_eq_symbols(df)
        print(f"Loaded {len(symbols)} NIFTY 200 EQ symbols from {LOCAL_CONSTITUENTS_CSV}")
        return symbols

    raise RuntimeError(
        "Could not fetch ind_nifty200list.csv and no local fallback found at data/ind_nifty200list.csv."
    )


def fetch_scrip_master() -> dict[str, tuple[str, str]]:
    """Returns mapping: base_symbol -> (trading_symbol, token) for NSE EQ series."""
    last_err = None
    for url in SCRIP_MASTER_URLS:
        for attempt in range(1, 4):
            try:
                print(f"Downloading scrip master from {url} (attempt {attempt})...")
                with requests.get(url, timeout=(15, 90), stream=True) as resp:
                    resp.raise_for_status()
                    raw = b"".join(
                        chunk for chunk in resp.iter_content(chunk_size=1024 * 256) if chunk
                    )
                instruments = json.loads(raw.decode("utf-8"))
                mapping: dict[str, tuple[str, str]] = {}
                for row in instruments:
                    if row.get("exch_seg") == "NSE":
                        tsym = str(row.get("symbol", "")).strip()
                        if tsym.endswith("-EQ"):
                            mapping[tsym[:-3]] = (tsym, str(row.get("token", "")).strip())
                if len(mapping) > 1000:
                    print(f"Mapped {len(mapping)} NSE -EQ tokens.")
                    return mapping
            except Exception as exc:
                last_err = exc
                print(f"Scrip master attempt failed: {exc}")
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download OpenAPIScripMaster.json: {last_err}")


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
            if res and (res.get("status") or res.get("success")):
                print("SmartAPI login successful.")
                return obj
            last_err = res
            print(f"Login attempt {attempt} failed: {res}")
        except Exception as exc:
            last_err = exc
            print(f"Login attempt {attempt} raised exception: {exc}")
        time.sleep(2 * attempt)
    raise RuntimeError(f"SmartAPI login failed after 3 attempts: {last_err}")


def get_candles_with_retry(
    smart_api: SmartConnect,
    token: str,
    interval: str,
    from_dt: str,
    to_dt: str,
) -> list:
    params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": interval,
        "fromdate": from_dt,
        "todate": to_dt,
    }
    for attempt in range(1, 5):
        time.sleep(CANDLE_PACE_SEC)
        try:
            resp = smart_api.getCandleData(params)
            if resp and (resp.get("status") or resp.get("success")) and resp.get("data"):
                return resp["data"]
            msg = str(resp)
            if any(k in msg.lower() for k in ("exceeding access rate", "ab1021", "403", "too many")):
                wait = 5 * (2 ** (attempt - 1))
                print(f"Rate-limited on token {token} ({interval}); backing off {wait}s...")
                time.sleep(wait)
                continue
            return []
        except Exception as exc:
            wait = 5 * (2 ** (attempt - 1))
            print(f"Error fetching {token} ({interval}): {exc}; retrying in {wait}s...")
            time.sleep(wait)
    return []


def compute_metrics(daily_rows: list, five_min_rows: list, exclude_today: bool, today_date) -> dict | None:
    if not daily_rows or len(daily_rows) < 5:
        return None

    ddf = pd.DataFrame(daily_rows, columns=["ts", "o", "h", "l", "c", "v"])
    ddf["ts"] = pd.to_datetime(ddf["ts"])
    ddf = ddf.sort_values("ts").reset_index(drop=True)

    if exclude_today:
        ddf = ddf[ddf["ts"].dt.date < today_date]
    if len(ddf) < 5:
        return None

    last_20 = ddf.tail(20)
    adr_pct = ((last_20["h"] - last_20["l"]) / last_20["c"] * 100.0).mean()
    latest = ddf.iloc[-1]

    med_15m_vol = 0.0
    if five_min_rows:
        fdf = pd.DataFrame(five_min_rows, columns=["ts", "o", "h", "l", "c", "v"])
        fdf["ts"] = pd.to_datetime(fdf["ts"])
        if exclude_today:
            fdf = fdf[fdf["ts"].dt.date < today_date]
        opening_bars = fdf[fdf["ts"].dt.strftime("%H:%M").isin(["09:15", "09:20", "09:25"])]
        daily_15m = opening_bars.groupby(opening_bars["ts"].dt.date)["v"].sum().tail(20)
        if len(daily_15m) >= 5:
            med_15m_vol = float(daily_15m.median())

    if med_15m_vol <= 0:
        return None

    return {
        "pdh": round(float(latest["h"]), 2),
        "pdl": round(float(latest["l"]), 2),
        "prev_close": round(float(latest["c"]), 2),
        "adr_pct": round(float(adr_pct), 2),
        "med_15m_vol": int(round(med_15m_vol)),
        "last_candle_date": str(latest["ts"].date()),
    }


def main() -> None:
    symbols = fetch_nifty200_symbols()
    token_map = fetch_scrip_master()
    smart_api = login_smartapi()

    now_ist = datetime.now(IST)
    exclude_today = 9 <= now_ist.hour < 16
    if exclude_today:
        print("Note: Running between 09:00 and 16:00 IST -> excluding today's partial/settling candle.")

    from_str = (now_ist - timedelta(days=LOOKBACK_CALENDAR_DAYS)).strftime("%Y-%m-%d 09:15")
    to_str = now_ist.strftime("%Y-%m-%d 15:30")

    records = []
    skipped = []

    for idx, sym in enumerate(symbols, start=1):
        if sym not in token_map:
            skipped.append(f"{sym} (no NSE -EQ token)")
            continue

        tsym, token = token_map[sym]
        daily = get_candles_with_retry(smart_api, token, "ONE_DAY", from_str, to_str)
        five_min = get_candles_with_retry(smart_api, token, "FIVE_MINUTE", from_str, to_str)

        metrics = compute_metrics(daily, five_min, exclude_today, now_ist.date())
        if metrics:
            records.append(
                {
                    "symbol": sym,
                    "trading_symbol": tsym,
                    "token": token,
                    **metrics,
                    "updated_at_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
                }
            )
        else:
            skipped.append(f"{sym} (insufficient candle data)")

        if idx % 25 == 0 or idx == len(symbols):
            print(f"Processed {idx}/{len(symbols)} stocks | Valid: {len(records)} | Skipped: {len(skipped)}")

    if len(records) < 150:
        raise RuntimeError(f"Too few valid NIFTY 200 baselines ({len(records)}). Aborting save.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(BASELINE_CSV, index=False)
    print(f"Saved {len(records)} baselines to {BASELINE_CSV}.")
    if skipped:
        print("Skipped sample:", skipped[:15])
    # Intentionally not calling terminateSession() to avoid logging out other scripts sharing this client ID.


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        sys.exit(1)
