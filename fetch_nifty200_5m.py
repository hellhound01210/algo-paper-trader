#!/usr/bin/env python3
"""
Resumable 5-Year 5-Minute Nifty 200 Downloader & Corporate-Action Auditor
for Angel One SmartAPI.

Outputs:
  data/nifty200_5m/<SYMBOL>.parquet       - Cleaned 09:15-15:25 IST OHLCV
  reports/download_manifest.csv           - Per-symbol coverage & bar counts
  reports/corporate_action_audit.csv      - Suspected unadjusted splits/bonuses
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

IST = ZoneInfo("Asia/Kolkata")

NIFTY200_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

CHUNK_DAYS = 90            # SmartAPI FIVE_MINUTE hard cap is 100 days/call
MAX_PER_MIN = 60           # Safe margin under SmartAPI candle-data rate limits
MIN_DELAY_SEC = 1.15       # Safe margin under SmartAPI 2 req/sec candle cap
REGULAR_DAY_MIN_BARS = 70  # Normal 09:15-15:25 5m session = 75 bars

MANIFEST_COLS = [
    "symbol",
    "token",
    "status",
    "rows",
    "start_date",
    "end_date",
    "trading_days",
    "short_sessions",
    "suspected_ca_events",
]
CA_COLS = [
    "symbol",
    "trade_date",
    "prev_close",
    "day_open",
    "overnight_gap_pct",
    "implied_split_or_bonus_factor",
]


class RateLimiter:
    """Enforces minimum spacing and a 60-second sliding-window cap."""

    def __init__(self, min_delay: float = MIN_DELAY_SEC, max_per_min: int = MAX_PER_MIN):
        self.min_delay = min_delay
        self.max_per_min = max_per_min
        self.timestamps: deque[float] = deque()
        self.last_call: float = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_call
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)

        while True:
            now = time.monotonic()
            while self.timestamps and (now - self.timestamps[0]) >= 60.0:
                self.timestamps.popleft()
            if len(self.timestamps) < self.max_per_min:
                break
            sleep_for = 60.0 - (now - self.timestamps[0]) + 0.3
            time.sleep(max(sleep_for, 0.3))

        ts = time.monotonic()
        self.timestamps.append(ts)
        self.last_call = ts


class SmartAPIClient:
    def __init__(self) -> None:
        self.api_key = os.environ.get("ANGEL_API_KEY", "").strip()
        self.client_id = (
            os.environ.get("ANGEL_CLIENT_CODE")
            or os.environ.get("ANGEL_CLIENT_ID")
            or ""
        ).strip()
        self.pin = os.environ.get("ANGEL_PIN", "").strip()
        self.totp_secret = os.environ.get("ANGEL_TOTP_SECRET", "").replace(" ", "").strip()

        missing = [
            k
            for k, v in {
                "ANGEL_API_KEY": self.api_key,
                "ANGEL_CLIENT_CODE": self.client_id,
                "ANGEL_PIN": self.pin,
                "ANGEL_TOTP_SECRET": self.totp_secret,
            }.items()
            if not v
        ]
        if missing:
            raise EnvironmentError(f"Missing required env vars: {', '.join(missing)}")

        self.smart = SmartConnect(api_key=self.api_key)
        self.limiter = RateLimiter()
        self.logged_in = False
        self.login()

    def login(self) -> None:
        totp = pyotp.TOTP(self.totp_secret).now()
        resp = self.smart.generateSession(self.client_id, self.pin, totp)
        if not isinstance(resp, dict) or not resp.get("status"):
            raise RuntimeError(f"SmartAPI login failed: {resp}")
        self.logged_in = True
        print(f"[AUTH] Logged in as {self.client_id}")

    def close(self) -> None:
        if not self.logged_in:
            return
        try:
            self.smart.terminateSession(self.client_id)
            print("[AUTH] Session terminated cleanly.")
        except Exception as exc:
            print(f"[AUTH] Session terminate warning: {exc}")
        finally:
            self.logged_in = False

    def get_candles_chunk(
        self,
        token: str,
        from_dt: datetime,
        to_dt: datetime,
        max_retries: int = 5,
    ) -> Optional[List[list]]:
        """
        Returns:
          list of rows (possibly empty if no trading data in range)
          None if retries exhausted due to persistent API/rate-limit errors
        """
        payload = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": "FIVE_MINUTE",
            "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
            "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
        }

        rate_limit_keywords = (
            "access rate",
            "ab1021",
            "too many",
            "403",
            "forbidden",
            "expecting value",
        )

        for attempt in range(1, max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.smart.getCandleData(payload)
            except Exception as exc:
                msg = str(exc).lower()
                if any(k in msg for k in rate_limit_keywords):
                    backoff = (25 * (2 ** (attempt - 1))) + random.uniform(2.0, 6.0)
                    print(
                        f"  [RATE-LIMIT] Exception ({exc}). "
                        f"Sleeping {backoff:.1f}s (try {attempt}/{max_retries})"
                    )
                    time.sleep(backoff)
                    continue
                backoff = (6 * (2 ** (attempt - 1))) + random.uniform(0.5, 2.5)
                print(
                    f"  [WARN] Request error ({exc}). "
                    f"Sleeping {backoff:.1f}s (try {attempt}/{max_retries})"
                )
                time.sleep(backoff)
                continue

            if not isinstance(resp, dict):
                resp_str = str(resp).lower()
                if any(k in resp_str for k in rate_limit_keywords):
                    backoff = (25 * (2 ** (attempt - 1))) + random.uniform(2.0, 6.0)
                    print(
                        f"  [RATE-LIMIT] Non-dict 403/block response. "
                        f"Sleeping {backoff:.1f}s (try {attempt}/{max_retries})"
                    )
                else:
                    backoff = (10 * attempt) + random.uniform(1.0, 3.0)
                    print(f"  [WARN] Non-dict response: {resp}. Sleeping {backoff:.1f}s")
                time.sleep(backoff)
                continue

            if resp.get("status") is True:
                return resp.get("data") or []

            err_code = str(resp.get("errorcode", "")).upper()
            err_msg = str(resp.get("message", "")).lower()

            if err_code in {"AG8001", "AG8002", "AG8003"}:
                print(f"  [AUTH] Session expired ({err_code}). Re-authenticating...")
                time.sleep(2.0)
                self.login()
                continue

            if err_code == "AB1021" or any(k in err_msg for k in rate_limit_keywords):
                backoff = (25 * (2 ** (attempt - 1))) + random.uniform(2.0, 6.0)
                print(
                    f"  [RATE-LIMIT] {err_code}: {resp.get('message')}. "
                    f"Sleeping {backoff:.1f}s (try {attempt}/{max_retries})"
                )
                time.sleep(backoff)
                continue

            backoff = (8 * attempt) + random.uniform(0.5, 2.5)
            print(
                f"  [WARN] API status=False ({err_code}: {resp.get('message')}). "
                f"Sleeping {backoff:.1f}s (try {attempt}/{max_retries})"
            )
            time.sleep(backoff)

        return None


def load_nifty200_symbols(symbols_csv: Optional[Path], cache_dir: Path) -> List[str]:
    if symbols_csv is not None and symbols_csv.exists():
        print(f"[UNIVERSE] Loading local CSV: {symbols_csv}")
        df = pd.read_csv(symbols_csv)
    else:
        cached = cache_dir / "ind_nifty200list.csv"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/csv,*/*",
        }
        try:
            r = requests.get(NIFTY200_CSV_URL, headers=headers, timeout=20)
            r.raise_for_status()
            cached.write_bytes(r.content)
            df = pd.read_csv(io.BytesIO(r.content))
            print(f"[UNIVERSE] Downloaded Nifty 200 list ({len(df)} rows)")
        except Exception as exc:
            if cached.exists():
                print(f"[UNIVERSE] Live fetch failed ({exc}); using cached {cached}")
                df = pd.read_csv(cached)
            else:
                raise RuntimeError(
                    f"Could not download Nifty 200 CSV ({exc}). "
                    f"Commit ind_nifty200list.csv to your repo and pass --symbols-csv ind_nifty200list.csv."
                )

    col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
    if col is None:
        raise ValueError(f"No 'Symbol' column found in universe CSV. Columns: {list(df.columns)}")
    return sorted({str(s).strip().upper() for s in df[col].dropna() if str(s).strip()})


def load_nse_eq_tokens(cache_dir: Path) -> Dict[str, str]:
    master_path = cache_dir / "OpenAPIScripMaster.json"
    refresh = True
    if master_path.exists():
        age_hours = (time.time() - master_path.stat().st_mtime) / 3600.0
        refresh = age_hours > 24.0

    if refresh:
        print("[MASTER] Downloading OpenAPIScripMaster.json...")
        r = requests.get(SCRIP_MASTER_URL, timeout=60)
        r.raise_for_status()
        master_path.write_bytes(r.content)

    with master_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    token_map: Dict[str, str] = {}
    for row in records:
        if row.get("exch_seg") != "NSE":
            continue
        sym = str(row.get("symbol", "")).strip().upper()
        if sym.endswith("-EQ"):
            token_map[sym[:-3]] = str(row["token"])
    print(f"[MASTER] Indexed {len(token_map)} NSE -EQ tokens")
    return token_map


def ensure_ist_datetime(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is None:
        return dt.dt.tz_localize(IST)
    return dt.dt.tz_convert(IST)


def rows_to_dataframe(rows: List[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    df["datetime"] = ensure_ist_datetime(df["datetime"])
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])

    # Keep regular NSE 5-minute bar start times (09:15 through 15:25 IST)
    hhmm = df["datetime"].dt.strftime("%H:%M")
    df = df[(hhmm >= "09:15") & (hhmm <= "15:25")]

    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    return df


def save_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, out_path)


def fetch_symbol_history(
    client: SmartAPIClient,
    token: str,
    target_start: datetime,
    end_dt: datetime,
    existing_df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], str]:
    collected: List[pd.DataFrame] = []
    if existing_df is not None and not existing_df.empty:
        collected.append(existing_df)

    cursor_end = end_dt
    empty_streak = 0
    chunks_fetched = 0

    while cursor_end.date() >= target_start.date():
        cursor_start = max(target_start, cursor_end - timedelta(days=CHUNK_DAYS))
        from_ts = cursor_start.replace(hour=9, minute=15, second=0, microsecond=0)
        to_ts = cursor_end.replace(hour=15, minute=30, second=0, microsecond=0)

        rows = client.get_candles_chunk(token, from_ts, to_ts)
        if rows is None:
            return None, "RATE_LIMIT_OR_API_ERROR"

        chunks_fetched += 1
        if rows:
            cleaned = rows_to_dataframe(rows)
            if not cleaned.empty:
                collected.append(cleaned)
                empty_streak = 0
            else:
                empty_streak += 1
        else:
            empty_streak += 1

        if empty_streak >= 2:
            # 180+ consecutive calendar days with no data -> pre-listing cutoff
            break

        cursor_end = cursor_start - timedelta(days=1)

    if not collected:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"]), "EMPTY"

    merged = (
        pd.concat(collected, ignore_index=True)
        .drop_duplicates(subset=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return merged, f"OK ({chunks_fetched} chunks)"


def run_audit(
    data_dir: Path,
    reports_dir: Path,
    symbols: List[str],
    token_map: Dict[str, str],
    drop_thresh_pct: float = -18.0,
    jump_thresh_pct: float = 40.0,
    summary_md: Optional[Path] = None,
) -> None:
    manifest_rows = []
    ca_rows = []

    for sym in symbols:
        pq = data_dir / f"{sym}.parquet"
        token = token_map.get(sym, "")
        if not pq.exists():
            manifest_rows.append(
                {
                    "symbol": sym,
                    "token": token,
                    "status": "MISSING_TOKEN" if not token else "NOT_DOWNLOADED",
                    "rows": 0,
                    "start_date": "",
                    "end_date": "",
                    "trading_days": 0,
                    "short_sessions": 0,
                    "suspected_ca_events": 0,
                }
            )
            continue

        df = pd.read_parquet(pq)
        if df.empty:
            manifest_rows.append(
                {
                    "symbol": sym,
                    "token": token,
                    "status": "EMPTY_FILE",
                    "rows": 0,
                    "start_date": "",
                    "end_date": "",
                    "trading_days": 0,
                    "short_sessions": 0,
                    "suspected_ca_events": 0,
                }
            )
            continue

        df["datetime"] = ensure_ist_datetime(df["datetime"])
        df = df.sort_values("datetime")
        df["trade_date"] = df["datetime"].dt.date

        daily = (
            df.groupby("trade_date", sort=True)
            .agg(
                day_open=("open", "first"),
                day_close=("close", "last"),
                bars=("close", "size"),
            )
            .reset_index()
        )
        daily["prev_close"] = daily["day_close"].shift(1)
        daily["overnight_gap_pct"] = (
            (daily["day_open"] - daily["prev_close"]) / daily["prev_close"] * 100.0
        )
        daily["price_ratio"] = daily["day_open"] / daily["prev_close"]

        flagged = daily[
            (daily["overnight_gap_pct"] <= drop_thresh_pct)
            | (daily["overnight_gap_pct"] >= jump_thresh_pct)
        ]

        for _, row in flagged.iterrows():
            ratio = float(row["price_ratio"])
            implied_factor = round(1.0 / ratio, 2) if ratio > 0 else None
            ca_rows.append(
                {
                    "symbol": sym,
                    "trade_date": str(row["trade_date"]),
                    "prev_close": round(float(row["prev_close"]), 2),
                    "day_open": round(float(row["day_open"]), 2),
                    "overnight_gap_pct": round(float(row["overnight_gap_pct"]), 2),
                    "implied_split_or_bonus_factor": implied_factor,
                }
            )

        short_sessions = int((daily["bars"] < REGULAR_DAY_MIN_BARS).sum())
        manifest_rows.append(
            {
                "symbol": sym,
                "token": token,
                "status": "OK",
                "rows": len(df),
                "start_date": str(daily["trade_date"].iloc[0]),
                "end_date": str(daily["trade_date"].iloc[-1]),
                "trading_days": len(daily),
                "short_sessions": short_sessions,
                "suspected_ca_events": len(flagged),
            }
        )

    manifest_df = pd.DataFrame(manifest_rows, columns=MANIFEST_COLS)
    ca_df = pd.DataFrame(ca_rows, columns=CA_COLS)

    manifest_path = reports_dir / "download_manifest.csv"
    ca_path = reports_dir / "corporate_action_audit.csv"
    manifest_df.to_csv(manifest_path, index=False)
    ca_df.to_csv(ca_path, index=False)

    ok_count = int((manifest_df["status"] == "OK").sum())
    missing_tok = int((manifest_df["status"] == "MISSING_TOKEN").sum())
    remaining = int((manifest_df["status"] == "NOT_DOWNLOADED").sum())
    total_rows = int(manifest_df["rows"].sum())

    print("\n=== AUDIT SUMMARY ===")
    print(f"Symbols cached (OK):          {ok_count}/{len(symbols)}")
    print(f"Remaining not downloaded:     {remaining}")
    print(f"Missing tokens:               {missing_tok}")
    print(f"Total 5m bars cached:         {total_rows:,}")
    print(f"Suspected split/bonus events: {len(ca_df)}")
    print(f"Manifest saved to:            {manifest_path}")
    print(f"Corporate-action audit:       {ca_path}")

    if summary_md is not None:
        lines = [
            "## Nifty 200 5-Minute Backfill Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Symbols Cached (OK) | **{ok_count} / {len(symbols)}** |",
            f"| Remaining | {remaining} |",
            f"| Missing Tokens | {missing_tok} |",
            f"| Total 5m Candles | {total_rows:,} |",
            f"| Suspected Split/Bonus Events | {len(ca_df)} |",
            "",
        ]
        if not ca_df.empty:
            lines.append("### Top Flagged Corporate-Action Events (first 15)")
            lines.append("")
            lines.append("| Symbol | Date | Prev Close | Day Open | Gap % | Implied Factor |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for _, r in ca_df.head(15).iterrows():
                lines.append(
                    f"| {r['symbol']} | {r['trade_date']} | {r['prev_close']} | "
                    f"{r['day_open']} | {r['overnight_gap_pct']}% | {r['implied_split_or_bonus_factor']} |"
                )
            lines.append("")
        summary_md.write_text("\n".join(lines), encoding="utf-8")


def resolve_completed_end_dt(now_ist: datetime) -> datetime:
    """Clamps end_dt to the latest completed weekday session."""
    dt = now_ist
    if dt.weekday() == 5:        # Saturday -> Friday
        dt -= timedelta(days=1)
    elif dt.weekday() == 6:      # Sunday -> Friday
        dt -= timedelta(days=2)
    elif dt.hour < 15 or (dt.hour == 15 and dt.minute < 35):
        dt -= timedelta(days=1)
        if dt.weekday() == 6:    # Monday before close -> Friday
            dt -= timedelta(days=2)
    return dt.replace(hour=15, minute=30, second=0, microsecond=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 5y 5m Nifty 200 data from SmartAPI.")
    parser.add_argument("--years", type=int, default=5, help="Lookback years (default: 5)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/nifty200_5m"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--symbols-csv", type=Path, default=None, help="Optional local Nifty 200 CSV")
    parser.add_argument("--refresh", action="store_true", help="Top up existing symbols to latest day")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Graceful stop timer (0 = unlimited)")
    parser.add_argument("--limit", type=int, default=0, help="Test on first N symbols only (0 = all)")
    parser.add_argument("--audit-only", action="store_true", help="Skip API calls; run audit only")
    parser.add_argument("--summary-md", type=Path, default=None, help="Optional Markdown summary output path")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    symbols = load_nifty200_symbols(args.symbols_csv, args.cache_dir)
    if args.limit > 0:
        symbols = symbols[: args.limit]
    token_map = load_nse_eq_tokens(args.cache_dir)

    if args.audit_only:
        run_audit(
            args.out_dir,
            args.reports_dir,
            symbols,
            token_map,
            summary_md=args.summary_md,
        )
        return

    progress_path = args.cache_dir / "progress_nifty200_5m.json"
    progress: Dict[str, dict] = {}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))

    end_dt = resolve_completed_end_dt(datetime.now(IST))
    full_target_start = end_dt - timedelta(days=365 * args.years + 2)

    client = SmartAPIClient()
    run_start_mono = time.monotonic()

    try:
        for idx, sym in enumerate(symbols, start=1):
            if args.max_minutes > 0:
                elapsed_min = (time.monotonic() - run_start_mono) / 60.0
                if elapsed_min >= args.max_minutes:
                    print(
                        f"[TIMER] Reached --max-minutes={args.max_minutes:.1f}. "
                        "Exiting cleanly to save progress and resume next run."
                    )
                    break

            token = token_map.get(sym)
            if not token:
                print(f"[{idx}/{len(symbols)}] {sym}: SKIP (no NSE -EQ token in scrip master)")
                continue

            pq_path = args.out_dir / f"{sym}.parquet"
            done_meta = progress.get(sym)

            existing_df: Optional[pd.DataFrame] = None
            target_start = full_target_start

            if pq_path.exists() and done_meta and done_meta.get("years", 0) >= args.years:
                if not args.refresh:
                    print(f"[{idx}/{len(symbols)}] {sym}: CACHED (skip)")
                    continue
                existing_df = pd.read_parquet(pq_path)
                if not existing_df.empty:
                    last_ts = ensure_ist_datetime(existing_df["datetime"]).max()
                    if last_ts.date() >= end_dt.date():
                        print(f"[{idx}/{len(symbols)}] {sym}: UP-TO-DATE (skip)")
                        continue
                    target_start = last_ts.to_pydatetime() - timedelta(days=1)

            print(
                f"[{idx}/{len(symbols)}] {sym} (token {token}): "
                f"fetching {target_start.date()} -> {end_dt.date()}..."
            )
            df, note = fetch_symbol_history(
                client=client,
                token=token,
                target_start=target_start,
                end_dt=end_dt,
                existing_df=existing_df,
            )

            if df is None:
                print(f"  [FAIL] {sym}: {note} (will retry on next run)")
                continue

            if df.empty:
                print(f"  [WARN] {sym}: returned 0 rows (not caching; will retry next run)")
                continue

            save_parquet_atomic(df, pq_path)
            progress[sym] = {
                "years": args.years,
                "rows": len(df),
                "updated_at": datetime.now(IST).isoformat(),
            }
            progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print(f"  [SAVED] {sym}: {len(df):,} rows ({note})")
    finally:
        client.close()

    run_audit(
        args.out_dir,
        args.reports_dir,
        symbols,
        token_map,
        summary_md=args.summary_md,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Progress up to the last completed symbol is saved.")
        sys.exit(130)
