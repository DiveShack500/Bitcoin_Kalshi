#!/usr/bin/env python3
"""
BTC 15-Minute Kalshi Market Predictor
Run once, enter the live BTC price, get above/below probabilities.
Uses realized volatility from the last 60 minutes of Kraken OHLC data.
"""

import sys
import math
import datetime
import requests
import numpy as np
from colorama import Fore, Style, init
from brti import calculate_brti_fast

init(autoreset=True)

# ── Constants ─────────────────────────────────────────────────────────────────

N_SIMS           = 1_000_000
STEPS_PER_MIN    = 6
MINUTES_PER_YEAR = 525_600
BASE_URL         = "https://api.elections.kalshi.com/trade-api/v2"
VOL_SHORT_MINS   = 60        # short-term vol window (minutes)
VOL_LONG_MINS    = 1440      # long-term vol window (24 hours)
VOL_FLOOR        = 0.30      # minimum annualized vol — prevents quiet period artifacts
FALLBACK_VOL     = 0.80      # fallback if Kraken fetch fails entirely


# ── Realized volatility from Kraken ──────────────────────────────────────────

def compute_vol_from_candles(candles: list, label: str) -> float:
    closes   = [float(c[4]) for c in candles]
    log_rets = [math.log(closes[i] / closes[i-1]) for i in range(1, len(closes))]
    if len(log_rets) < 5:
        raise ValueError(f"Too few data points for {label} vol")
    return float(np.std(log_rets, ddof=1)) * math.sqrt(MINUTES_PER_YEAR)


def fetch_realized_vol() -> tuple[float, str]:
    # Short-term: 1-min candles, last 60 minutes
    resp = requests.get("https://api.kraken.com/0/public/OHLC",
                        params={"pair": "XBTUSD", "interval": 1}, timeout=8)
    resp.raise_for_status()
    ohlc_1m   = next((v for k, v in resp.json().get("result", {}).items() if k != "last"), None)
    short_vol = compute_vol_from_candles(ohlc_1m[-VOL_SHORT_MINS:], "short") if ohlc_1m else FALLBACK_VOL

    # Long-term: 60-min candles, last 24 hours
    resp2 = requests.get("https://api.kraken.com/0/public/OHLC",
                         params={"pair": "XBTUSD", "interval": 60}, timeout=8)
    resp2.raise_for_status()
    ohlc_60m = next((v for k, v in resp2.json().get("result", {}).items() if k != "last"), None)
    long_vol  = compute_vol_from_candles(ohlc_60m[-(VOL_LONG_MINS//60):], "long") if ohlc_60m else short_vol

    # Final vol = max of short, long, and floor
    annual_vol = max(short_vol, long_vol, VOL_FLOOR)
    desc = (f"{annual_vol*100:.1f}%  "
            f"(60m: {short_vol*100:.1f}%  24h: {long_vol*100:.1f}%  "
            f"floor: {VOL_FLOOR*100:.0f}%)")
    return annual_vol, desc


# ── Kalshi API ────────────────────────────────────────────────────────────────

def find_btc_series_ticker() -> str:
    resp = requests.get(
        f"{BASE_URL}/series/",
        params={"limit": 200},
        headers={"accept": "application/json"},
        timeout=8,
    )
    resp.raise_for_status()
    all_series = resp.json().get("series") or []
    for s in all_series:
        ticker = (s.get("ticker") or "").lower()
        if "btc15m" in ticker:
            return s["ticker"]
    raise ValueError(
        "Could not find a series with 'btc15m' in the ticker. "
        "The market may be temporarily unavailable."
    )


def get_active_market():
    series_ticker = find_btc_series_ticker()
    print(f"(series: {series_ticker})", end=" ", flush=True)

    resp = requests.get(
        f"{BASE_URL}/markets/",
        params={"series_ticker": series_ticker, "status": "open", "limit": 100},
        headers={"accept": "application/json"},
        timeout=8,
    )
    resp.raise_for_status()
    markets = resp.json().get("markets", [])
    if not markets:
        raise ValueError(f"No open markets found for {series_ticker}")

    now    = datetime.datetime.utcnow().replace(tzinfo=datetime.timezone.utc)
    future = [m for m in markets if m.get("close_time") and
              datetime.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) > now]
    if not future:
        raise ValueError("No open markets found")

    soonest        = min(future, key=lambda m: m["close_time"])
    close_time     = datetime.datetime.fromisoformat(soonest["close_time"].replace("Z", "+00:00"))
    mins_remaining = (close_time - now).total_seconds() / 60
    strike         = soonest.get("floor_strike")
    if strike is None:
        raise ValueError("floor_strike missing")

    return float(strike), close_time, mins_remaining


# ── Simulation ────────────────────────────────────────────────────────────────

def run_simulation(spot: float, horizon_mins: float, annual_vol: float) -> np.ndarray:
    total_steps = max(1, round(horizon_mins * STEPS_PER_MIN))
    dt          = 1.0 / (MINUTES_PER_YEAR * STEPS_PER_MIN)
    vol_step    = annual_vol * math.sqrt(dt)
    drift_step  = -0.5 * annual_vol ** 2 * dt

    half = N_SIMS // 2
    z    = np.random.standard_normal((half, total_steps))
    z    = np.concatenate([z, -z], axis=0)

    log_price = np.log(spot) + (drift_step + vol_step * z).sum(axis=1)
    return np.exp(log_price)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # 1. Fetch Kalshi market
    print("\n  Fetching market from Kalshi...", end=" ", flush=True)
    try:
        strike, close_time, mins_remaining = get_active_market()
        print(f"Strike: ${strike:,.2f} | {mins_remaining:.1f} min remaining")
    except Exception as e:
        print(f"\n{Fore.RED}Error: {e}{Style.RESET_ALL}")
        sys.exit(1)

    # 2. Fetch realized volatility from Kraken
    print("  Fetching realized vol from Kraken...", end=" ", flush=True)
    try:
        annual_vol, vol_desc = fetch_realized_vol()
        print(vol_desc)
    except Exception as e:
        annual_vol = FALLBACK_VOL
        vol_desc   = f"{FALLBACK_VOL*100:.0f}% (fallback — Kraken error: {e})"
        print(f"{Fore.YELLOW}{vol_desc}{Style.RESET_ALL}")

    # 3. Get spot price
    if len(sys.argv) > 1:
        try:
            spot = float(sys.argv[1].replace(",", ""))
            print(f"  Using manual spot: ${spot:,.2f}")
        except ValueError:
            print("  Usage: python btc_kalshi_manual.py [spot_price]")
            sys.exit(1)
    else:
        print("  Calculating BRTI from constituent exchange order books...")
        spot = calculate_brti_fast(verbose=True)
        if spot is None:
            print(f"{Fore.RED}BRTI calculation failed. Pass price manually: python btc_kalshi_manual.py 73000{Style.RESET_ALL}")
            sys.exit(1)

    # 4. Run simulation
    finals  = run_simulation(spot, mins_remaining, annual_vol)
    p_above = float((finals > strike).mean())
    p_below = 1.0 - p_above

    # 5. Output
    print()
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print(Fore.CYAN  + Style.BRIGHT + "  ₿  BTC 15-Min Kalshi Predictor")
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print(f"  Live spot : {Fore.YELLOW}{Style.BRIGHT}${spot:,.2f}{Style.RESET_ALL}")
    print(f"  Strike    : {Fore.CYAN}${strike:,.2f}{Style.RESET_ALL}")
    print(f"  Time left : {mins_remaining:.1f} min")
    print(f"  Vol (ann) : {Fore.WHITE}{annual_vol*100:.1f}%{Style.RESET_ALL}")
    print(Fore.WHITE + Style.BRIGHT + "─" * 42)
    print(f"  {Fore.GREEN}ABOVE  {p_above*100:5.1f}%{Style.RESET_ALL}")
    print(f"  {Fore.RED}BELOW  {p_below*100:5.1f}%{Style.RESET_ALL}")
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print()


if __name__ == "__main__":
    main()
