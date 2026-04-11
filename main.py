#!/usr/bin/env python3
"""
BTC 15-Minute Kalshi Market Predictor
Run once, enter the live BTC price, get above/below probabilities.
"""

import sys
import math
import time
import datetime
import requests
import numpy as np
from colorama import Fore, Style, init

init(autoreset=True)

# ── Constants ─────────────────────────────────────────────────────────────────

N_SIMS           = 50_000
STEPS_PER_MIN    = 6
ANNUAL_VOL       = 0.80
MINUTES_PER_YEAR = 525_600
BASE_URL         = "https://api.elections.kalshi.com/trade-api/v2"


# ── Kalshi API ────────────────────────────────────────────────────────────────

def get_active_market():
    resp = requests.get(
        f"{BASE_URL}/markets/",
        params={"series_ticker": "KXBTC15M", "status": "open", "limit": 100},
        headers={"accept": "application/json"},
        timeout=8,
    )
    resp.raise_for_status()
    markets = resp.json().get("markets", [])
    if not markets:
        raise ValueError("No open KXBTC15M markets found")

    now = datetime.datetime.utcnow().replace(tzinfo=datetime.timezone.utc)
    future = [m for m in markets if m.get("close_time") and
              datetime.datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")) > now]

    if not future:
        raise ValueError("No open markets found")

    soonest    = min(future, key=lambda m: m["close_time"])
    close_time = datetime.datetime.fromisoformat(soonest["close_time"].replace("Z", "+00:00"))
    mins_remaining = (close_time - now).total_seconds() / 60
    strike = soonest.get("floor_strike")
    if strike is None:
        raise ValueError("floor_strike missing")

    return float(strike), close_time, mins_remaining


# ── Simulation ────────────────────────────────────────────────────────────────

def run_simulation(spot: float, horizon_mins: float) -> np.ndarray:
    total_steps = max(1, round(horizon_mins * STEPS_PER_MIN))
    dt          = 1.0 / (MINUTES_PER_YEAR * STEPS_PER_MIN)
    vol_step    = ANNUAL_VOL * math.sqrt(dt)
    drift_step  = -0.5 * ANNUAL_VOL ** 2 * dt

    half = N_SIMS // 2
    z    = np.random.standard_normal((half, total_steps))
    z    = np.concatenate([z, -z], axis=0)

    log_price = np.log(spot) + (drift_step + vol_step * z).sum(axis=1)
    return np.exp(log_price)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Fetch strike from Kalshi
    print("\n  Fetching market from Kalshi...", end=" ", flush=True)
    try:
        strike, close_time, mins_remaining = get_active_market()
        print(f"Strike: ${strike:,.2f} | {mins_remaining:.1f} min remaining")
    except Exception as e:
        print(f"\n{Fore.RED}Error: {e}{Style.RESET_ALL}")
        sys.exit(1)

    # Get spot price
    if len(sys.argv) > 1:
        try:
            spot = float(sys.argv[1].replace(",", ""))
        except ValueError:
            print("  Usage: python btc_kalshi_manual.py [spot_price]")
            sys.exit(1)
    else:
        try:
            raw  = input("  Enter live BTC price (shown in red on Kalshi): $").strip().replace(",", "")
            spot = float(raw)
        except (ValueError, EOFError):
            print(f"{Fore.RED}Invalid price.{Style.RESET_ALL}")
            sys.exit(1)

    # Run simulation
    finals  = run_simulation(spot, mins_remaining)
    p_above = float((finals > strike).mean())
    p_below = 1.0 - p_above

    # Output
    print()
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print(Fore.CYAN  + Style.BRIGHT + "  ₿  BTC 15-Min Kalshi Predictor")
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print(f"  Live spot : {Fore.YELLOW}{Style.BRIGHT}${spot:,.2f}{Style.RESET_ALL}")
    print(f"  Strike    : {Fore.CYAN}${strike:,.2f}{Style.RESET_ALL}")
    print(f"  Time left : {mins_remaining:.1f} min")
    print(Fore.WHITE + Style.BRIGHT + "─" * 42)
    print(f"  {Fore.GREEN}ABOVE  {p_above*100:5.1f}%{Style.RESET_ALL}")
    print(f"  {Fore.RED}BELOW  {p_below*100:5.1f}%{Style.RESET_ALL}")
    print(Fore.WHITE + Style.BRIGHT + "═" * 42)
    print()


if __name__ == "__main__":
    main()
