"""
Generate a simulated (dummy) ticket-booking dataset for the US market.

The real company data could not be shared, so this script creates realistic
fake data with the same columns used during the internship. It also injects
the kinds of "data breaks" real systems suffer from (bot bookings, duplicate
transactions, failed payments with missing values) so the cleaning step has
something real to fix.

Usage:
    python src/generate_data.py --rows 20000 --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = {
    # city: relative demand weight
    "New York": 0.30,
    "Los Angeles": 0.24,
    "Chicago": 0.18,
    "Houston": 0.14,
    "San Francisco": 0.14,
}

EVENTS = {
    # event type: (mean ticket price USD, price std, demand weight)
    "Concert": (95, 30, 0.35),
    "Sports": (120, 40, 0.30),
    "Theatre": (75, 20, 0.15),
    "Festival": (60, 15, 0.20),
}

PLATFORMS = {"Mobile App": 0.62, "Web": 0.38}
PAYMENT_MODES = {"Card": 0.55, "Wallet": 0.25, "PayPal": 0.12, "Bank Transfer": 0.08}

# Seasonality: summer festivals/concerts and December holidays sell more
MONTH_FACTOR = {1: 0.75, 2: 0.80, 3: 0.90, 4: 0.95, 5: 1.05, 6: 1.25,
                7: 1.35, 8: 1.25, 9: 1.00, 10: 0.95, 11: 1.00, 12: 1.20}


def _choice(rng, options: dict, n: int):
    keys = list(options)
    probs = np.array(list(options.values()), dtype=float)
    return rng.choice(keys, size=n, p=probs / probs.sum())


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Booking dates over two years, weighted by month seasonality
    all_days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    # 2025 is ~12% busier than 2024 (market growth)
    day_weights = np.array([MONTH_FACTOR[d.month] * (1.12 if d.year == 2025 else 1.0)
                            for d in all_days])
    dates = rng.choice(all_days, size=rows, p=day_weights / day_weights.sum())

    event_types = _choice(rng, {k: v[2] for k, v in EVENTS.items()}, rows)
    cities = _choice(rng, CITIES, rows)

    means = np.array([EVENTS[e][0] for e in event_types])
    stds = np.array([EVENTS[e][1] for e in event_types])
    prices = np.clip(rng.normal(means, stds), 15, 450).round(2)

    # Higher prices -> slightly fewer tickets per booking (simple demand curve)
    base_qty = rng.poisson(lam=np.clip(4.2 - prices / 80, 1.0, None))
    tickets = np.clip(base_qty, 1, 10)

    df = pd.DataFrame({
        "Booking_Date": pd.to_datetime(dates),
        "Event_Type": event_types,
        "City": cities,
        "Ticket_Price_USD": prices,
        "Tickets_Sold": tickets,
        "Platform": _choice(rng, PLATFORMS, rows),
        "Payment_Mode": _choice(rng, PAYMENT_MODES, rows),
    })
    df["Total_Revenue"] = (df["Ticket_Price_USD"] * df["Tickets_Sold"]).round(2)
    df["Is_Injected_Issue"] = "none"  # ground-truth label, used only for evaluation

    # Booking IDs are issued in time order; a retried (duplicate) transaction
    # gets the very next ID after the original, like a real system would.
    df = df.sort_values("Booking_Date", kind="stable").reset_index(drop=True)
    df["_seq"] = np.arange(len(df), dtype=float)
    df = _inject_data_breaks(df, rng)
    df = df.sort_values("_seq", kind="stable").drop(columns="_seq").reset_index(drop=True)
    df.insert(0, "Booking_ID", [f"BK{100000 + i}" for i in range(len(df))])
    return df


def _inject_data_breaks(df: pd.DataFrame, rng) -> pd.DataFrame:
    n = len(df)

    # 1) Bot bookings: abnormally large quantities, bursts on the same day
    bots = df.sample(n=int(n * 0.015), random_state=1).copy()
    bots["Tickets_Sold"] = rng.integers(25, 80, size=len(bots))
    bots["Total_Revenue"] = (bots["Ticket_Price_USD"] * bots["Tickets_Sold"]).round(2)
    bots["Is_Injected_Issue"] = "bot_booking"

    # 2) Payment gateway failures: missing payment mode / revenue
    fails = df.sample(n=int(n * 0.01), random_state=3).copy()
    fails["Payment_Mode"] = np.nan
    fails["Total_Revenue"] = np.nan
    fails["Is_Injected_Issue"] = "payment_failure"

    # 3) Corrupted records: negative prices from bad writes
    bad = df.drop(index=fails.index).sample(n=int(n * 0.005), random_state=4).copy()
    bad["Ticket_Price_USD"] = -bad["Ticket_Price_USD"]
    bad["Is_Injected_Issue"] = "corrupted_price"

    clean_part = df.drop(index=fails.index.union(bad.index))

    # 4) Duplicate transactions caused by network retries (copies of good rows)
    dups = clean_part.sample(n=int(n * 0.02), random_state=2).copy()
    dups["_seq"] += 0.5  # the retry is logged right after the original
    dups["Is_Injected_Issue"] = "duplicate"

    # Bot rows get their own slot in the timeline (not adjacent to a copy)
    bots["_seq"] += 0.25
    return pd.concat([clean_part, bots, dups, fails, bad], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw_ticket_sales.csv"))
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df["Is_Injected_Issue"].value_counts().to_string())


if __name__ == "__main__":
    main()
