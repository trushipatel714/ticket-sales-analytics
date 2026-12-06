"""
Clean the raw ticket dataset and flag suspicious bookings.

Steps
1. Validation rules: drop rows with missing payment/revenue or invalid prices.
2. Duplicate removal: identical transactions (same everything except ID).
3. Anomaly detection: flag bot-like bookings using the IQR rule on
   Tickets_Sold, computed per event type.

The generator labels every injected problem, so we can measure how many
issues the cleaning step actually caught.

Usage:
    python src/clean_data.py
"""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw_ticket_sales.csv")
CLEAN = Path("data/clean_ticket_sales.csv")
REPORT = Path("results/cleaning_report.txt")


def clean(df: pd.DataFrame):
    log = {}
    df = df.copy()
    df["Booking_Date"] = pd.to_datetime(df["Booking_Date"])
    df = df.sort_values("Booking_ID").reset_index(drop=True)  # oldest record first

    # 1) Validation rules
    invalid = (
        df["Payment_Mode"].isna()
        | df["Total_Revenue"].isna()
        | (df["Ticket_Price_USD"] <= 0)
        | (df["Tickets_Sold"] <= 0)
    )
    log["invalid_rows_removed"] = int(invalid.sum())
    removed_invalid = df[invalid]
    df = df[~invalid]

    # 2) Duplicate transactions (ignore the ID and our evaluation label)
    key_cols = [c for c in df.columns if c not in ("Booking_ID", "Is_Injected_Issue")]
    dup_mask = df.duplicated(subset=key_cols, keep="first")
    log["duplicates_removed"] = int(dup_mask.sum())
    removed_dups = df[dup_mask]
    df = df[~dup_mask]

    # 3) Anomaly detection: IQR upper fence on tickets per booking, per event type
    def upper_fence(s):
        q1, q3 = s.quantile([0.25, 0.75])
        return q3 + 3 * (q3 - q1)

    fences = df.groupby("Event_Type")["Tickets_Sold"].transform(upper_fence)
    anomaly = df["Tickets_Sold"] > fences
    log["suspected_bot_bookings_removed"] = int(anomaly.sum())
    removed_bots = df[anomaly]
    df = df[~anomaly]

    removed = pd.concat([removed_invalid, removed_dups, removed_bots])
    return df.reset_index(drop=True), removed, log


def evaluate(raw: pd.DataFrame, removed: pd.DataFrame, cleaned: pd.DataFrame) -> str:
    total_issues = (raw["Is_Injected_Issue"] != "none").sum()
    caught = (removed["Is_Injected_Issue"] != "none").sum()
    false_removals = (removed["Is_Injected_Issue"] == "none").sum()
    missed = (cleaned["Is_Injected_Issue"] != "none").sum()

    lines = [
        f"Injected problem rows : {total_issues}",
        f"Caught by cleaning    : {caught} ({caught / total_issues:.1%})",
        f"Missed                : {missed}",
        f"Good rows removed     : {false_removals} (false positives)",
        "",
        "Per issue type (caught / injected):",
    ]
    for issue in ["bot_booking", "duplicate", "payment_failure", "corrupted_price"]:
        inj = (raw["Is_Injected_Issue"] == issue).sum()
        got = (removed["Is_Injected_Issue"] == issue).sum()
        lines.append(f"  {issue:<16} {got:>5} / {inj:<5}")
    return "\n".join(lines)


def main():
    raw = pd.read_csv(RAW)
    cleaned, removed, log = clean(raw)

    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    cleaned.drop(columns="Is_Injected_Issue").to_csv(CLEAN, index=False)

    report = [f"Raw rows   : {len(raw):,}", f"Clean rows : {len(cleaned):,}", ""]
    report += [f"{k}: {v}" for k, v in log.items()]
    report += ["", evaluate(raw, removed, cleaned)]
    text = "\n".join(report)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
