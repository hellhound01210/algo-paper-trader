import csv
import json
import os
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

CSV_PATH = "ind_nifty500list.csv"
STATE_PATH = "paper_v1a_state.json"
EQUITY_CSV = "paper_v1a_equity.csv"
TRADES_CSV = "paper_v1a_trades.csv"

INITIAL_CAPITAL = 500_000.0
LIQ_ANNUAL = 0.065
LIQ_DAILY = (1.0 + LIQ_ANNUAL) ** (1.0 / 252.0) - 1.0
FEE_RATE = 0.0020  # 20 bps one-way CNC friction
TOP_N = 10
HOLD_N = 20
TARGET_VOL = 0.18
MIN_EXP = 0.25
MAX_EXP = 1.00
VOL_FLOOR = 0.10
CONFIRM_DAYS = 3


def load_nifty500_symbols(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path)
    sym_col = next(c for c in df.columns if c.strip().lower() == "symbol")
    syms = (
        df[sym_col]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .unique()
        .tolist()
    )
    return [f"{s}.NS" if not s.endswith(".NS") else s for s in syms]


def download_recent_prices(symbols: list[str], lookback_days: int = 430) -> tuple[pd.DataFrame, pd.Series]:
    start = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    all_syms = sorted(set(symbols + ["NIFTYBEES.NS"]))
    chunks = []
    chunk_size = 100
    for i in range(0, len(all_syms), chunk_size):
        batch = all_syms[i : i + chunk_size]
        raw = yf.download(
            batch,
            start=start,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1)
        else:
            close = raw[["Close"]].rename(columns={"Close": batch[0]}) if "Close" in raw.columns else raw
        chunks.append(close)

    prices = pd.concat(chunks, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index().ffill(limit=5)
    if "NIFTYBEES.NS" not in prices.columns:
        raise RuntimeError("NIFTYBEES.NS failed to download.")

    nifty = prices["NIFTYBEES.NS"].dropna()
    eq = prices.drop(columns=["NIFTYBEES.NS"]).reindex(nifty.index)
    valid_cols = eq.columns[eq.notna().sum() >= 255]
    return eq[valid_cols], nifty


def load_state() -> dict:
    if not os.path.exists(STATE_PATH):
        return {
            "initial_capital": INITIAL_CAPITAL,
            "liquidbees": INITIAL_CAPITAL,
            "positions": {},
            "peak_nav": INITIAL_CAPITAL,
            "last_date": None,
            "last_rebalance_month": None,
            "regime_risk_on": None,
        }

    with open(STATE_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Normalize keys cleanly if migrating from earlier state schema
    positions = raw.get("positions", raw.get("holdings", {}))
    norm_pos = {}
    for sym, info in positions.items():
        clean_sym = sym if sym.endswith(".NS") else f"{sym}.NS"
        qty = int(info.get("qty", info.get("shares", 0)))
        avg_p = float(info.get("avg_price", info.get("entry_price", 0.0)))
        if qty > 0:
            norm_pos[clean_sym] = {"qty": qty, "avg_price": avg_p}

    return {
        "initial_capital": float(raw.get("initial_capital", INITIAL_CAPITAL)),
        "liquidbees": float(raw.get("liquidbees", raw.get("cash", raw.get("liquid_cash", INITIAL_CAPITAL)))),
        "positions": norm_pos,
        "peak_nav": float(raw.get("peak_nav", INITIAL_CAPITAL)),
        "last_date": raw.get("last_date"),
        "last_rebalance_month": raw.get("last_rebalance_month"),
        "regime_risk_on": raw.get("regime_risk_on"),
    }


def save_state(state: dict) -> None:
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def append_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_ID", "").strip()
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    max_len = 3800
    parts = [text[i : i + max_len] for i in range(0, len(text), max_len)]
    for part in parts:
        payload = urllib.parse.urlencode(
            {"chat_id": chat_id, "text": f"<pre>{part}</pre>", "parse_mode": "HTML"}
        ).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, method="POST")
            with urllib.request.urlopen(req, timeout=15):
                pass
        except Exception as exc:
            print(f"Telegram alert skipped/failed: {exc}")


def compute_target_basket(eq: pd.DataFrame, cur_positions: dict) -> tuple[dict[str, float], float, float]:
    daily_ret = eq.pct_change()
    vol6 = daily_ret.rolling(126, min_periods=90).std().iloc[-1] * np.sqrt(252.0)
    ret6 = eq.iloc[-6] / eq.iloc[-127] - 1.0
    ret12 = eq.iloc[-6] / eq.iloc[-253] - 1.0
    score = (0.5 * ret6 + 0.5 * ret12) / vol6.clip(lower=VOL_FLOOR)
    latest_p = eq.iloc[-1]

    valid = score.notna() & (score > 0) & vol6.notna() & latest_p.notna()
    ranked = score[valid].sort_values(ascending=False)

    top20 = set(ranked.index[:HOLD_N])
    selected = [s for s in cur_positions.keys() if s in top20]
    for s in ranked.index:
        if len(selected) >= TOP_N:
            break
        if s not in selected:
            selected.append(s)

    if not selected:
        return {}, 0.0, 0.0

    inv_v = np.array([1.0 / max(float(vol6[s]), VOL_FLOOR) for s in selected])
    raw_w = inv_v / inv_v.sum()

    win = daily_ret[selected].iloc[-63:].fillna(0.0).to_numpy()
    b_ret = win @ raw_w
    b_vol = float(np.std(b_ret, ddof=1) * np.sqrt(252.0)) if len(b_ret) > 10 else TARGET_VOL
    exposure = float(np.clip(TARGET_VOL / max(b_vol, 0.05), MIN_EXP, MAX_EXP))
    target_weights = {s: float(w * exposure) for s, w in zip(selected, raw_w)}
    return target_weights, b_vol, exposure


def main():
    symbols = load_nifty500_symbols(CSV_PATH)
    eq, nifty = download_recent_prices(symbols)
    asof_ts = nifty.index[-1]
    asof_date = asof_ts.strftime("%Y-%m-%d")
    cur_month = asof_ts.strftime("%Y-%m")

    sma200 = nifty.rolling(200, min_periods=200).mean()
    latest_nifty = float(nifty.iloc[-1])
    latest_sma = float(sma200.iloc[-1])

    tail_above = (nifty.iloc[-CONFIRM_DAYS:] > sma200.iloc[-CONFIRM_DAYS:]).tolist()
    all_above_3d = len(tail_above) == CONFIRM_DAYS and all(tail_above)
    all_below_3d = len(tail_above) == CONFIRM_DAYS and not any(tail_above)
    above_count = sum(tail_above)
    below_count = CONFIRM_DAYS - above_count

    state = load_state()
    already_processed_today = state["last_date"] == asof_date

    # Accrue LIQUIDBEES daily return if advancing to a new market day
    if state["last_date"] and not already_processed_today:
        prev_ts = pd.Timestamp(state["last_date"])
        new_days = int((nifty.index > prev_ts).sum())
        if new_days > 0:
            state["liquidbees"] *= (1.0 + LIQ_DAILY) ** new_days

    # Initialize regime state on first run (or migration)
    if state["regime_risk_on"] is None:
        state["regime_risk_on"] = latest_nifty > latest_sma

    trigger_reason = None
    if not already_processed_today:
        if state["regime_risk_on"] and all_below_3d:
            state["regime_risk_on"] = False
            trigger_reason = "DAILY_3D_CRASH_EXIT"
        elif (not state["regime_risk_on"]) and all_above_3d:
            state["regime_risk_on"] = True
            trigger_reason = "DAILY_3D_REENTRY"
        elif state["regime_risk_on"] and state["last_rebalance_month"] != cur_month:
            trigger_reason = "MONTHLY_REBALANCE"

    latest_prices = eq.iloc[-1]
    trades_executed = []
    friction_paid = 0.0
    basket_vol = 0.0
    target_exp = 0.0

    def mark_nav() -> tuple[float, float]:
        eq_val = 0.0
        for sym, pos in state["positions"].items():
            px = float(latest_prices.get(sym, pos["avg_price"]))
            if not np.isfinite(px):
                px = pos["avg_price"]
            eq_val += pos["qty"] * px
        return eq_val, eq_val + state["liquidbees"]

    if trigger_reason is not None:
        _, pre_nav = mark_nav()
        if not state["regime_risk_on"]:
            target_weights = {}
        else:
            target_weights, basket_vol, target_exp = compute_target_basket(eq, state["positions"])

        # Desired integer share counts
        target_qty = {}
        for sym, w in target_weights.items():
            px = float(latest_prices[sym])
            if np.isfinite(px) and px > 0:
                q = int((pre_nav * w) // px)
                if q > 0:
                    target_qty[sym] = q

        # Execute SELLs first to free LIQUIDBEES cash
        for sym in sorted(set(state["positions"].keys())):
            cur_q = state["positions"][sym]["qty"]
            des_q = target_qty.get(sym, 0)
            if cur_q > des_q:
                sell_q = cur_q - des_q
                px = float(latest_prices.get(sym, state["positions"][sym]["avg_price"]))
                gross = sell_q * px
                fee = gross * FEE_RATE
                friction_paid += fee
                state["liquidbees"] += gross - fee
                if des_q == 0:
                    del state["positions"][sym]
                else:
                    state["positions"][sym]["qty"] = des_q
                trades_executed.append(
                    {
                        "date": asof_date,
                        "reason": trigger_reason,
                        "action": "SELL",
                        "symbol": sym.replace(".NS", ""),
                        "qty": sell_q,
                        "price": round(px, 2),
                        "fee": round(fee, 2),
                    }
                )

        # Execute BUYs next
        for sym in sorted(target_qty.keys()):
            cur_q = state["positions"].get(sym, {}).get("qty", 0)
            des_q = target_qty[sym]
            if des_q > cur_q:
                buy_q = des_q - cur_q
                px = float(latest_prices[sym])
                max_affordable = int(state["liquidbees"] // (px * (1.0 + FEE_RATE)))
                buy_q = min(buy_q, max_affordable)
                if buy_q <= 0:
                    continue
                gross = buy_q * px
                fee = gross * FEE_RATE
                friction_paid += fee
                state["liquidbees"] -= gross + fee
                if cur_q > 0:
                    old_avg = state["positions"][sym]["avg_price"]
                    new_avg = ((cur_q * old_avg) + gross) / (cur_q + buy_q)
                    state["positions"][sym] = {"qty": cur_q + buy_q, "avg_price": round(new_avg, 2)}
                else:
                    state["positions"][sym] = {"qty": buy_q, "avg_price": round(px, 2)}
                trades_executed.append(
                    {
                        "date": asof_date,
                        "reason": trigger_reason,
                        "action": "BUY",
                        "symbol": sym.replace(".NS", ""),
                        "qty": buy_q,
                        "price": round(px, 2),
                        "fee": round(fee, 2),
                    }
                )

        if trigger_reason in ("MONTHLY_REBALANCE", "DAILY_3D_REENTRY"):
            state["last_rebalance_month"] = cur_month

    eq_val, nav = mark_nav()
    state["peak_nav"] = max(state["peak_nav"], nav)
    dd_pct = (nav / state["peak_nav"] - 1.0) * 100.0
    ret_pct = (nav / state["initial_capital"] - 1.0) * 100.0
    eq_pct = (eq_val / nav) * 100.0 if nav > 0 else 0.0
    liq_pct = 100.0 - eq_pct

    if not already_processed_today:
        state["last_date"] = asof_date
        save_state(state)
        append_csv(
            EQUITY_CSV,
            ["date", "nav", "ret_pct", "dd_pct", "equity_val", "liquidbees", "regime", "trigger"],
            [
                {
                    "date": asof_date,
                    "nav": round(nav, 2),
                    "ret_pct": round(ret_pct, 2),
                    "dd_pct": round(dd_pct, 2),
                    "equity_val": round(eq_val, 2),
                    "liquidbees": round(state["liquidbees"], 2),
                    "regime": "RISK-ON" if state["regime_risk_on"] else "RISK-OFF",
                    "trigger": trigger_reason or "HOLD",
                }
            ],
        )
        append_csv(
            TRADES_CSV,
            ["date", "reason", "action", "symbol", "qty", "price", "fee"],
            trades_executed,
        )

    regime_str = "RISK-ON" if state["regime_risk_on"] else "RISK-OFF"
    streak_str = f"{above_count}/{CONFIRM_DAYS} above" if latest_nifty > latest_sma else f"{below_count}/{CONFIRM_DAYS} below"

    lines = [
        f"V1A_VOL_TARGET + DAILY 3D GATE ({asof_date})",
        f"NAV: Rs {nav:,.0f} ({ret_pct:+.2f}%) | DD: {dd_pct:.2f}%",
        f"Regime: {regime_str} (NIFTYBEES {latest_nifty:.2f} vs SMA200 {latest_sma:.2f} | {streak_str})",
        f"Allocation: Equities Rs {eq_val:,.0f} ({eq_pct:.1f}%) | LIQUIDBEES Rs {state['liquidbees']:,.0f} ({liq_pct:.1f}%)",
    ]
    if trigger_reason:
        lines.append(
            f"Action: {trigger_reason} | Basket Vol: {basket_vol*100:.2f}% -> Target Exp: {target_exp*100:.1f}% | Friction: Rs {friction_paid:,.0f}"
        )
    else:
        lines.append("Action: HOLD (no rebalance or 3D regime flip)")

    if trades_executed:
        lines.append("")
        lines.append("TRADES EXECUTED:")
        for tr in trades_executed:
            lines.append(f"- {tr['action']} {tr['symbol']}: {tr['qty']} @ Rs {tr['price']:.2f}")

    lines.append("")
    lines.append("CURRENT PAPER HOLDINGS:")
    if not state["positions"]:
        lines.append("- 100% LIQUIDBEES (Cash Defense)")
    else:
        for sym in sorted(state["positions"].keys()):
            pos = state["positions"][sym]
            px = float(latest_prices.get(sym, pos["avg_price"]))
            pnl = (px / pos["avg_price"] - 1.0) * 100.0 if pos["avg_price"] > 0 else 0.0
            wt = (pos["qty"] * px / nav) * 100.0 if nav > 0 else 0.0
            lines.append(f"- {sym.replace('.NS', '')}: {pos['qty']} qty @ Rs {px:.2f} ({pnl:+.1f}% | {wt:.1f}%)")

    msg = "\n".join(lines)
    print(msg)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("```text\n" + msg + "\n```\n")

    send_telegram(msg)


if __name__ == "__main__":
    main()
