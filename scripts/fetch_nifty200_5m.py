import argparse
import html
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
NIFTY200_CSV_CANDIDATES = [
    Path("data/ind_nifty200list.csv"),
    Path("ind_nifty200list.csv"),
]
SCRIP_MASTER_URLS = [
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json",
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json",
]
BENCHMARK_SYMBOL = "NIFTYBEES"
UPLOAD_MARKER_NAME = ".upload_ready"

CHUNK_DAYS = 90               # Safely under SmartAPI's 100-day FIVE_MINUTE ceiling
REQUEST_SLEEP_SEC = 0.58      # ~103 req/min (under 3 req/s & 120 req/min caps)
MAX_RETRIES_PER_CHUNK = 4
CONSECUTIVE_EMPTY_STOP = 2    # Stop walking backward after 180 calendar days of valid empty chunks (pre-IPO)
CA_JUMP_THRESHOLD_PCT = 25.0  # Flag potential unadjusted split/bonus/demerger overnight jumps
INTERIOR_GAP_DAYS = 15        # Calendar-day threshold for flagging interior data holes
MANIFEST_FLUSH_EVERY = 10     # Incremental manifest checkpoint frequency
MIN_BASELINE_EQUITIES = 195   # Authoritative baseline threshold to skip ~40 MB scrip-master download


def response_ok(resp: dict | None) -> bool:
    return bool(resp and (resp.get("status") or resp.get("success")))


def is_valid_ticker(sym: str) -> bool:
    if not sym or sym == "NAN":
        return False
    if sym.startswith("DUMMY") or " " in sym:
        return False
    return True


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


def default_end_date(now_ist: datetime) -> date:
    """Use today if post-market on a weekday; otherwise the latest completed weekday."""
    d = now_ist.date()
    if d.weekday() < 5 and (now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 35)):
        return d
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def fetch_scrip_master_tokens() -> dict[str, str]:
    """Fallback token lookup with dual-domain retry against mid-stream truncation."""
    last_err = None
    for url in SCRIP_MASTER_URLS:
        for attempt in range(1, 4):
            try:
                print(f"Downloading scrip master ({url}, attempt {attempt})...")
                resp = requests.get(url, timeout=(15, 90))
                resp.raise_for_status()
                items = resp.json()
                mapping: dict[str, str] = {}
                for item in items:
                    if item.get("exch_seg") != "NSE":
                        continue
                    tsym = str(item.get("symbol", "")).strip().upper()
                    tok = str(item.get("token", "")).strip()
                    if not tok:
                        continue
                    if tsym.endswith("-EQ"):
                        mapping[tsym[:-3]] = tok
                    elif tsym == BENCHMARK_SYMBOL:
                        mapping[BENCHMARK_SYMBOL] = tok
                if len(mapping) > 1000:
                    print(f"Resolved {len(mapping)} NSE equity/ETF tokens from scrip master.")
                    return mapping
            except Exception as exc:
                last_err = exc
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download OpenAPIScripMaster.json: {last_err}")


def load_universe() -> list[dict]:
    """
    Build symbol list (NIFTY 200 + NIFTYBEES) with tokens and industries.
    Uses data/nifty200_baseline.csv as authoritative when it already provides >=195 tokenized
    equities + NIFTYBEES (enriching missing industries from ind_nifty200list.csv without
    pulling the ~40 MB scrip master for dummy/stale symbols).
    """
    records: dict[str, dict] = {}

    if BASELINE_CSV.exists():
        bdf = pd.read_csv(BASELINE_CSV, dtype={"token": str})
        for _, row in bdf.iterrows():
            sym = str(row.get("symbol", "")).strip().upper()
            if not is_valid_ticker(sym):
                continue
            tok = str(row.get("token", "")).strip()
            tok = "" if tok.lower() == "nan" else tok
            ind = str(row.get("industry", "Unknown")).strip()
            if not ind or ind.lower() == "nan":
                ind = "Unknown"
            is_bench = (
                str(row.get("is_benchmark", "")).strip().lower() == "true"
                or sym == BENCHMARK_SYMBOL
            )
            records[sym] = {
                "symbol": sym,
                "token": tok,
                "industry": "Benchmark" if is_bench else ind,
                "is_benchmark": is_bench,
            }

    tokenized_equities = sum(1 for r in records.values() if r["token"] and not r["is_benchmark"])
    has_bench_token = bool(records.get(BENCHMARK_SYMBOL, {}).get("token"))
    baseline_complete = tokenized_equities >= MIN_BASELINE_EQUITIES and has_bench_token

    for csv_path in NIFTY200_CSV_CANDIDATES:
        if csv_path.exists():
            ndf = pd.read_csv(csv_path)
            sym_col = next((c for c in ndf.columns if c.strip().lower() == "symbol"), None)
            ind_col = next((c for c in ndf.columns if c.strip().lower() == "industry"), None)
            if sym_col:
                for _, row in ndf.iterrows():
                    sym = str(row.get(sym_col, "")).strip().upper()
                    if not is_valid_ticker(sym):
                        continue
                    ind = str(row.get(ind_col, "Unknown")).strip() if ind_col else "Unknown"
                    if not ind or ind.lower() == "nan":
                        ind = "Unknown"
                    if sym in records:
                        if records[sym]["industry"] == "Unknown" and ind != "Unknown":
                            records[sym]["industry"] = ind
                    elif not baseline_complete:
                        records[sym] = {
                            "symbol": sym,
                            "token": "",
                            "industry": ind,
                            "is_benchmark": False,
                        }
            break

    if BENCHMARK_SYMBOL not in records:
        records[BENCHMARK_SYMBOL] = {
            "symbol": BENCHMARK_SYMBOL,
            "token": "",
            "industry": "Benchmark",
            "is_benchmark": True,
        }

    if not records:
        raise FileNotFoundError(
            "Neither data/nifty200_baseline.csv nor ind_nifty200list.csv was found."
        )

    missing_tokens = [s for s, r in records.items() if not r["token"]]
    if missing_tokens:
        token_map = fetch_scrip_master_tokens()
        for sym in missing_tokens:
            if sym in token_map:
                records[sym]["token"] = token_map[sym]

    # Put NIFTYBEES first so the benchmark anchors NSE holiday dates early
    ordered = sorted(
        records.values(),
        key=lambda r: (0 if r["is_benchmark"] else 1, r["symbol"]),
    )
    valid = [r for r in ordered if r["token"]]
    unresolved = [r["symbol"] for r in ordered if not r["token"]]
    if unresolved:
        print(f"WARNING: Skipping {len(unresolved)} unresolved symbols: {', '.join(unresolved[:15])}")
    print(
        f"Universe ready: {len(valid)} symbols "
        f"(benchmark={any(r['is_benchmark'] for r in valid)}, baseline_complete={baseline_complete})."
    )
    return valid


def clean_5m_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    out = df.copy()
    dt = pd.to_datetime(out["datetime"], errors="coerce")
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(IST)
    else:
        dt = dt.dt.tz_convert(IST)
    out["datetime"] = dt
    out = out.dropna(subset=["datetime"])

    # Keep regular NSE 5m market candles (09:15 to 15:25 IST)
    mins = out["datetime"].dt.hour * 60 + out["datetime"].dt.minute
    out = out[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 25)]

    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0).astype("int64")

    out = out.dropna(subset=["open", "high", "low", "close"])

    # Enforce strict positive prices, non-negative volume, and OHLC consistency
    oc_max = out[["open", "close"]].max(axis=1)
    oc_min = out[["open", "close"]].min(axis=1)
    valid_ohlc = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["volume"] >= 0)
        & (out["high"] + 1e-9 >= out["low"])
        & (out["high"] + 1e-9 >= oc_max)
        & (out["low"] - 1e-9 <= oc_min)
    )
    out = out[valid_ohlc]
    out = out.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
    return out[cols]


def compute_max_gap_days(df: pd.DataFrame) -> int:
    """Return the largest calendar-day gap between consecutive trading sessions in df."""
    if df.empty:
        return 0
    unique_dates = pd.Series(df["datetime"].dt.date.unique()).sort_values()
    if len(unique_dates) < 2:
        return 0
    diffs = unique_dates.diff().dropna().apply(lambda d: d.days)
    return int(diffs.max()) if not diffs.empty else 0


def audit_corporate_actions(df: pd.DataFrame) -> str:
    """Detect >=25% overnight close-to-open jumps as potential unadjusted split/bonus/demerger flags."""
    if df.empty:
        return ""
    daily = (
        df.assign(d=df["datetime"].dt.date)
        .groupby("d", sort=True)
        .agg(first_open=("open", "first"), last_close=("close", "last"))
    )
    if len(daily) < 2:
        return ""
    prev_close = daily["last_close"].shift(1)
    gap_pct = ((daily["first_open"] - prev_close) / prev_close * 100.0).abs()
    flagged = daily.index[gap_pct >= CA_JUMP_THRESHOLD_PCT].tolist()
    return ";".join(d.isoformat() for d in flagged)


def build_chunks_desc(start_d: date, end_d: date) -> list[tuple[date, date]]:
    """Generate <=90-day chunks walking backward from end_d to start_d."""
    chunks: list[tuple[date, date]] = []
    cur_end = end_d
    while cur_end >= start_d:
        cur_start = max(start_d, cur_end - timedelta(days=CHUNK_DAYS - 1))
        chunks.append((cur_start, cur_end))
        cur_end = cur_start - timedelta(days=1)
    return chunks


class SmartAPICandleFetcher:
    def __init__(self, max_requests: int):
        self.client = login_smartapi()
        self.requests_used = 0
        self.max_requests = max_requests
        self._last_req_ts = 0.0

    def budget_remaining(self) -> int:
        return max(0, self.max_requests - self.requests_used)

    def _safe_relogin(self, attempt: int) -> None:
        try:
            self.client = login_smartapi()
        except Exception as auth_exc:
            print(f"    Re-login failed on attempt {attempt}: {str(auth_exc)[:120]}")
            time.sleep(min(20.0, 4.0 * attempt))

    def fetch_chunk(self, token: str, c_start: date, c_end: date) -> tuple[bool, list]:
        payload = {
            "exchange": "NSE",
            "symboltoken": str(token),
            "interval": "FIVE_MINUTE",
            "fromdate": f"{c_start.strftime('%Y-%m-%d')} 09:15",
            "todate": f"{c_end.strftime('%Y-%m-%d')} 15:30",
        }
        for attempt in range(1, MAX_RETRIES_PER_CHUNK + 1):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < REQUEST_SLEEP_SEC:
                time.sleep(REQUEST_SLEEP_SEC - elapsed)

            self._last_req_ts = time.monotonic()
            self.requests_used += 1
            try:
                resp = self.client.getCandleData(payload)
            except Exception as exc:
                print(f"    Chunk {c_start}..{c_end} exception (attempt {attempt}): {str(exc)[:120]}")
                time.sleep(min(20.0, 2.5 * attempt))
                if attempt >= 2:
                    self._safe_relogin(attempt)
                continue

            if response_ok(resp):
                return True, (resp.get("data") or [])

            err_code = str((resp or {}).get("errorcode", ""))
            err_msg = str((resp or {}).get("message", ""))
            print(f"    Chunk {c_start}..{c_end} error [{err_code}] {err_msg} (attempt {attempt})")

            if err_code in {"AG8001", "AG8002", "AG8003"} or "invalid token" in err_msg.lower():
                self._safe_relogin(attempt)
                time.sleep(2.0)
            elif "rate" in err_msg.lower() or "access denied" in err_msg.lower() or err_code == "AB1004":
                time.sleep(min(45.0, 6.0 * (2 ** (attempt - 1))))
            else:
                time.sleep(min(20.0, 3.0 * attempt))

        return False, []


def fetch_symbol_ranges(
    fetcher: SmartAPICandleFetcher,
    token: str,
    ranges: list[tuple[date, date]],
    allow_ipo_cutoff: bool,
) -> tuple[pd.DataFrame, bool]:
    frames: list[pd.DataFrame] = []
    had_chunk_failure = False

    for r_start, r_end in ranges:
        empty_streak = 0
        for c_start, c_end in build_chunks_desc(r_start, r_end):
            if fetcher.budget_remaining() <= 0:
                return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), False

            ok, rows = fetcher.fetch_chunk(token, c_start, c_end)
            if not ok:
                had_chunk_failure = True
                empty_streak = 0
                continue

            if rows:
                empty_streak = 0
                frames.append(
                    pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
                )
            else:
                empty_streak += 1
                if allow_ipo_cutoff and empty_streak >= CONSECUTIVE_EMPTY_STOP:
                    break

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, (not had_chunk_failure)


def flush_manifest(manifest_map: dict[str, dict], universe: list[dict], manifest_path: Path) -> pd.DataFrame:
    ordered_rows = [manifest_map[m["symbol"]] for m in universe if m["symbol"] in manifest_map]
    mdf = pd.DataFrame(ordered_rows)
    if not mdf.empty:
        tmp_path = manifest_path.with_suffix(".csv.tmp")
        mdf.to_csv(tmp_path, index=False)
        tmp_path.replace(manifest_path)
    return mdf


def make_manifest_row(
    meta: dict,
    df: pd.DataFrame,
    status: str,
    ca_flags: str = "",
    max_gap_days: int | None = None,
) -> dict:
    if df.empty:
        return {
            "symbol": meta["symbol"],
            "token": meta["token"],
            "industry": meta["industry"],
            "is_benchmark": meta["is_benchmark"],
            "rows": 0,
            "first_date": "",
            "last_date": "",
            "max_gap_days": 0,
            "status": status,
            "ca_flags": "",
        }
    return {
        "symbol": meta["symbol"],
        "token": meta["token"],
        "industry": meta["industry"],
        "is_benchmark": meta["is_benchmark"],
        "rows": len(df),
        "first_date": df["datetime"].iloc[0].date().isoformat(),
        "last_date": df["datetime"].iloc[-1].date().isoformat(),
        "max_gap_days": compute_max_gap_days(df) if max_gap_days is None else int(max_gap_days),
        "status": status,
        "ca_flags": ca_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable 5-year 5m NIFTY 200 SmartAPI backfill.")
    parser.add_argument("--years", type=int, default=5, help="Lookback years (default: 5)")
    parser.add_argument("--out-dir", type=str, default="data/nifty200_5m", help="Output directory")
    parser.add_argument("--max-requests", type=int, default=4400, help="Hard SmartAPI request budget per run")
    parser.add_argument("--max-minutes", type=int, default=52, help="Graceful runtime budget in minutes")
    parser.add_argument("--force-full", action="store_true", help="Ignore existing Parquets and re-fetch all")
    args = parser.parse_args()

    run_start_ts = time.monotonic()
    now_ist = datetime.now(IST)
    target_end_d = default_end_date(now_ist)
    effective_end_d = target_end_d
    start_d = target_end_d - timedelta(days=args.years * 365 + 5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    audit_path = out_dir / "audit_summary.txt"
    upload_marker = out_dir / UPLOAD_MARKER_NAME

    # Always clear any leftover upload marker before starting
    if upload_marker.exists():
        upload_marker.unlink()

    # Clean stale artifacts when doing a full rebuild
    if args.force_full:
        for old_pq in out_dir.glob("*.parquet"):
            old_pq.unlink()
        for old_meta in (manifest_path, audit_path):
            if old_meta.exists():
                old_meta.unlink()

    universe = load_universe()

    prev_manifest: dict[str, dict] = {}
    if manifest_path.exists() and not args.force_full:
        try:
            mdf = pd.read_csv(manifest_path)
            for _, row in mdf.iterrows():
                prev_manifest[str(row["symbol"]).strip().upper()] = row.to_dict()
        except Exception as exc:
            print(f"Could not read existing manifest.csv ({exc}); rebuilding manifest.")

    # Pre-seed manifest map so incremental flushes always preserve untouched symbols' real statuses
    manifest_map: dict[str, dict] = {}
    for meta in universe:
        sym = meta["symbol"]
        prev_entry = prev_manifest.get(sym)
        if prev_entry and not args.force_full:
            raw_ca = str(prev_entry.get("ca_flags", ""))
            raw_first = str(prev_entry.get("first_date", ""))
            raw_last = str(prev_entry.get("last_date", ""))
            raw_status = str(prev_entry.get("status", "PENDING"))
            manifest_map[sym] = {
                "symbol": sym,
                "token": meta["token"],
                "industry": meta["industry"],
                "is_benchmark": meta["is_benchmark"],
                "rows": int(pd.to_numeric(prev_entry.get("rows"), errors="coerce") or 0),
                "first_date": "" if raw_first.lower() == "nan" else raw_first,
                "last_date": "" if raw_last.lower() == "nan" else raw_last,
                "max_gap_days": int(pd.to_numeric(prev_entry.get("max_gap_days"), errors="coerce") or 0),
                "status": "PENDING" if raw_status.lower() == "nan" else raw_status,
                "ca_flags": "" if raw_ca.lower() == "nan" else raw_ca,
            }
        else:
            manifest_map[sym] = make_manifest_row(meta, pd.DataFrame(), status="PENDING")

    fetcher = SmartAPICandleFetcher(max_requests=args.max_requests)

    stopped_early = False
    stop_reason = ""
    saved_this_run = 0
    ok_this_run = 0
    skipped_count = 0
    failed_count = 0
    fatal_error = False

    print(
        f"Backfill target: {start_d.isoformat()} -> {target_end_d.isoformat()} "
        f"| budget={args.max_requests} reqs / {args.max_minutes} min | force_full={args.force_full}"
    )

    try:
        for idx, meta in enumerate(universe, start=1):
            sym = meta["symbol"]
            tok = meta["token"]
            is_bench = meta["is_benchmark"]
            pq_path = out_dir / f"{sym}.parquet"

            existing_df = pd.DataFrame()
            if pq_path.exists() and not args.force_full:
                try:
                    existing_df = clean_5m_dataframe(pd.read_parquet(pq_path))
                except Exception as exc:
                    print(f"[{idx}/{len(universe)}] {sym}: corrupt parquet ({exc}), re-fetching.")
                    existing_df = pd.DataFrame()

            prev_entry = prev_manifest.get(sym, {})
            prev_status = str(prev_entry.get("status", "")).strip()
            if prev_status.lower() == "nan":
                prev_status = ""

            ranges_to_fetch: list[tuple[date, date]] = []
            allow_ipo_cutoff = False
            sym_end_d = target_end_d if is_bench else effective_end_d

            if existing_df.empty:
                ranges_to_fetch = [(start_d, sym_end_d)]
                allow_ipo_cutoff = True
            else:
                ex_first = existing_df["datetime"].iloc[0].date()
                ex_last = existing_df["datetime"].iloc[-1].date()
                ex_gap = compute_max_gap_days(existing_df)

                # Never silently promote a previously failed/incomplete symbol or unverified interior hole
                needs_full_repair = (
                    prev_status not in {"OK", "PENDING_TOPUP"}
                    or (prev_status == "PENDING_TOPUP" and ex_gap > INTERIOR_GAP_DAYS)
                )

                if needs_full_repair:
                    ranges_to_fetch = [(start_d, sym_end_d)]
                    allow_ipo_cutoff = True
                else:
                    if ex_last < sym_end_d:
                        ranges_to_fetch.append((ex_last, sym_end_d))
                    if ex_first > (start_d + timedelta(days=10)) and prev_status != "OK":
                        ranges_to_fetch.append((start_d, ex_first))
                        allow_ipo_cutoff = True

            if not ranges_to_fetch:
                skipped_count += 1
                raw_ca = str(prev_entry.get("ca_flags", ""))
                ca_flags = "" if raw_ca.lower() == "nan" else raw_ca
                if not ca_flags and "ca_flags" not in prev_entry:
                    ca_flags = audit_corporate_actions(existing_df)
                manifest_map[sym] = make_manifest_row(
                    meta,
                    existing_df,
                    status="OK",
                    ca_flags=ca_flags,
                )
                if is_bench and not existing_df.empty:
                    effective_end_d = min(target_end_d, existing_df["datetime"].iloc[-1].date())
                continue

            elapsed_min = (time.monotonic() - run_start_ts) / 60.0
            est_needed = sum(((r_e - r_s).days // CHUNK_DAYS) + 1 for r_s, r_e in ranges_to_fetch)
            min_budget_guard = min(est_needed, max(1, args.max_requests))

            if elapsed_min >= args.max_minutes or fetcher.budget_remaining() < min_budget_guard:
                stopped_early = True
                stop_reason = (
                    f"Reached time budget ({elapsed_min:.1f}m >= {args.max_minutes}m)"
                    if elapsed_min >= args.max_minutes
                    else f"Reached request budget ({fetcher.requests_used}/{args.max_requests})"
                )
                print(f"Stopping cleanly before {sym}: {stop_reason}")
                # Mark remaining symbols accurately without downgrading PARTIAL_RETRY to PENDING_TOPUP
                for rem in universe[idx - 1 :]:
                    r_sym = rem["symbol"]
                    r_prev = prev_manifest.get(r_sym, {})
                    r_prev_status = str(r_prev.get("status", "")).strip()
                    r_pq = out_dir / f"{r_sym}.parquet"
                    if r_pq.exists() and not args.force_full:
                        try:
                            rdf = clean_5m_dataframe(pd.read_parquet(r_pq))
                        except Exception:
                            rdf = pd.DataFrame()
                        if not rdf.empty:
                            r_last = rdf["datetime"].iloc[-1].date()
                            if r_prev_status == "PARTIAL_RETRY":
                                next_status = "PARTIAL_RETRY"
                            elif r_prev_status == "OK" and r_last >= effective_end_d:
                                next_status = "OK"
                            elif r_prev_status == "OK":
                                next_status = "PENDING_TOPUP"
                            else:
                                next_status = "PARTIAL_RETRY"
                            raw_ca = str(r_prev.get("ca_flags", ""))
                            manifest_map[r_sym] = make_manifest_row(
                                rem,
                                rdf,
                                status=next_status,
                                ca_flags="" if raw_ca.lower() == "nan" else raw_ca,
                            )
                            continue
                    manifest_map[r_sym] = make_manifest_row(rem, pd.DataFrame(), status="PENDING")
                break

            print(
                f"[{idx}/{len(universe)}] Fetching {sym} (tok={tok}) "
                f"ranges={[(a.isoformat(), b.isoformat()) for a, b in ranges_to_fetch]} "
                f"| reqs={fetcher.requests_used}"
            )
            fetched_df, all_ok = fetch_symbol_ranges(fetcher, tok, ranges_to_fetch, allow_ipo_cutoff)

            merged = (
                pd.concat([existing_df, fetched_df], ignore_index=True)
                if not existing_df.empty and not fetched_df.empty
                else (fetched_df if not fetched_df.empty else existing_df)
            )
            merged = clean_5m_dataframe(merged)

            if not merged.empty:
                merged.to_parquet(pq_path, index=False, compression="snappy")
                ca_flags = audit_corporate_actions(merged)
                gap_days = compute_max_gap_days(merged)
                status = "OK" if all_ok else "PARTIAL_RETRY"
                saved_this_run += 1
                if status == "OK":
                    ok_this_run += 1
                else:
                    failed_count += 1
                manifest_map[sym] = make_manifest_row(
                    meta,
                    merged,
                    status=status,
                    ca_flags=ca_flags,
                    max_gap_days=gap_days,
                )
                print(
                    f"    Saved {sym}: {len(merged):,} bars "
                    f"({merged['datetime'].iloc[0].date()} -> {merged['datetime'].iloc[-1].date()}) "
                    f"max_gap={gap_days}d [{status}]"
                )

                # Anchor effective_end_d to the benchmark's latest actual NSE session (skips weekday holidays)
                if is_bench and all_ok:
                    bench_last = merged["datetime"].iloc[-1].date()
                    if bench_last < target_end_d:
                        effective_end_d = bench_last
                        print(
                            f"    NSE holiday detected via {BENCHMARK_SYMBOL}: "
                            f"clamping equity end date to {effective_end_d.isoformat()}."
                        )
            else:
                failed_count += 1
                manifest_map[sym] = make_manifest_row(meta, pd.DataFrame(), status="EMPTY_FAIL")
                print(f"    WARNING: No candles saved for {sym}.")

            if saved_this_run > 0 and saved_this_run % MANIFEST_FLUSH_EVERY == 0:
                flush_manifest(manifest_map, universe, manifest_path)

    except Exception:
        fatal_error = True
        raise
    finally:
        manifest_df = flush_manifest(manifest_map, universe, manifest_path) if manifest_map else pd.DataFrame()

        # Gate Release upload so crashed force_full runs or zero-change runs never clobber a good bundle
        min_force_symbols = min(20, len(universe))
        safe_to_upload = (
            saved_this_run > 0
            and (
                (not args.force_full)
                or (not fatal_error and saved_this_run >= min_force_symbols)
            )
        )
        if safe_to_upload:
            upload_marker.write_text(
                f"saved_this_run={saved_this_run}\nok_this_run={ok_this_run}\n",
                encoding="utf-8",
            )

    ok_syms = int((manifest_df["status"] == "OK").sum()) if not manifest_df.empty else 0
    pending_syms = (
        int(manifest_df["status"].isin(["PENDING", "PENDING_TOPUP", "PARTIAL_RETRY"]).sum())
        if not manifest_df.empty
        else 0
    )
    empty_syms = int((manifest_df["status"] == "EMPTY_FAIL").sum()) if not manifest_df.empty else 0
    ca_flagged = (
        manifest_df[manifest_df["ca_flags"].astype(str).str.len() > 0]
        if not manifest_df.empty
        else pd.DataFrame()
    )
    gap_flagged = (
        manifest_df[manifest_df["max_gap_days"] > INTERIOR_GAP_DAYS]
        if not manifest_df.empty and "max_gap_days" in manifest_df.columns
        else pd.DataFrame()
    )
    total_bars = int(manifest_df["rows"].sum()) if not manifest_df.empty else 0
    elapsed_min = (time.monotonic() - run_start_ts) / 60.0

    summary_lines = [
        f"NIFTY 200 5m Backfill Summary ({datetime.now(IST).strftime('%d %b %Y %H:%M IST')})",
        f"Target Window: {start_d.isoformat()} -> {effective_end_d.isoformat()} ({args.years}y)",
        f"Symbols OK: {ok_syms}/{len(universe)} | Pending/Retry: {pending_syms} | Failed/Empty: {empty_syms}",
        f"Run Stats: saved={saved_this_run} (ok={ok_this_run}), skipped_cached={skipped_count}, failed={failed_count}",
        f"Total 5m Bars: {total_bars:,} | SmartAPI Requests Used: {fetcher.requests_used} | Runtime: {elapsed_min:.1f} min",
        f"CA Jump Flags (>={CA_JUMP_THRESHOLD_PCT:.0f}% overnight gap): {len(ca_flagged)} symbols",
        f"Interior Gaps (>{INTERIOR_GAP_DAYS} calendar days): {len(gap_flagged)} symbols",
        f"Release Upload Armed: {'YES' if upload_marker.exists() else 'NO (no new parquets or safety guard)'}",
    ]
    if stopped_early:
        summary_lines.append(
            f"NOTE: Stopped cleanly early ({stop_reason}). Re-run workflow once to finish remaining symbols."
        )
    if not ca_flagged.empty:
        sample = [f"{r['symbol']}({r['ca_flags']})" for _, r in ca_flagged.head(15).iterrows()]
        summary_lines.append("CA Flagged Sample: " + ", ".join(sample))
    if not gap_flagged.empty:
        g_sample = [f"{r['symbol']}({r['max_gap_days']}d)" for _, r in gap_flagged.head(15).iterrows()]
        summary_lines.append("Interior Gap Sample: " + ", ".join(g_sample))

    summary_text = "\n".join(summary_lines)
    audit_path.write_text(summary_text + "\n", encoding="utf-8")
    print("\n" + summary_text)

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write("## NIFTY 200 5m Backfill Audit\n\n```text\n" + summary_text + "\n```\n")

    state_icon = "⏳" if pending_syms > 0 else "✅"
    tg_msg = (
        f"{state_icon} <b>NIFTY 200 5m Release Backfill</b>\n"
        f"OK: <b>{ok_syms}/{len(universe)}</b> | Pending: {pending_syms} | Failed: {empty_syms}\n"
        f"Bars: {total_bars:,} | Reqs: {fetcher.requests_used} | Time: {elapsed_min:.1f}m\n"
        f"Window: {start_d.isoformat()} → {effective_end_d.isoformat()}"
    )
    if pending_syms > 0:
        tg_msg += "\n<i>Re-run Backfill NIFTY 200 5m workflow once to finish remaining symbols.</i>"
    send_telegram_optional(tg_msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"FATAL: {err}", file=sys.stderr)
        send_telegram_optional(
            f"❌ <b>NIFTY 200 5m Backfill Failed</b>:\n<code>{html.escape(str(err)[:500])}</code>"
        )
        sys.exit(1)
