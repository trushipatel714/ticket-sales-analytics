"""
Exploratory Data Analysis on the cleaned ticket dataset.

Produces charts in results/ and prints the key numbers:
- City-wise revenue and demand
- Event-wise ticket sales
- Revenue share by event type
- Monthly booking trend (seasonality)
- Mobile App vs Web usage

Usage:
    python src/eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("data/clean_ticket_sales.csv")
OUT = Path("results")

BLUE = "#2a6f97"
PALETTE = ["#2a6f97", "#61a5c2", "#e9a03b", "#c8553d", "#6a994e"]


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=13, weight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def city_revenue(df):
    s = df.groupby("City")["Total_Revenue"].sum().sort_values(ascending=False) / 1e6
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(s.index, s.values, color=BLUE)
    _style(ax, "Total revenue by city", ylabel="Revenue (USD millions)")
    fig.tight_layout()
    fig.savefig(OUT / "city_revenue.png", dpi=150)
    plt.close(fig)
    return s


def event_tickets(df):
    s = df.groupby("Event_Type")["Tickets_Sold"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(s.index, s.values, color=PALETTE[: len(s)])
    _style(ax, "Tickets sold by event type", ylabel="Tickets")
    fig.tight_layout()
    fig.savefig(OUT / "event_tickets.png", dpi=150)
    plt.close(fig)
    return s


def revenue_share(df):
    s = df.groupby("Event_Type")["Total_Revenue"].sum().sort_values(ascending=False)
    share = s / s.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(share.index[::-1], share.values[::-1], color=BLUE)
    for i, v in enumerate(share.values[::-1]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
    _style(ax, "Share of total revenue by event type", xlabel="% of revenue")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "revenue_share.png", dpi=150)
    plt.close(fig)
    return share


def monthly_trend(df):
    m = df.set_index("Booking_Date").resample("MS")["Tickets_Sold"].sum()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(m.index, m.values, color=BLUE, marker="o", linewidth=2)
    _style(ax, "Monthly tickets sold (2024–2025)", ylabel="Tickets")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "monthly_trend.png", dpi=150)
    plt.close(fig)
    return m


def platform_split(df):
    return df["Platform"].value_counts(normalize=True) * 100


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["Booking_Date"])

    city = city_revenue(df)
    events = event_tickets(df)
    share = revenue_share(df)
    monthly = monthly_trend(df)
    platform = platform_split(df)

    by_month = df.groupby(df["Booking_Date"].dt.month)["Tickets_Sold"].sum()

    lines = [
        f"Bookings analysed: {len(df):,}",
        f"Total revenue: ${df['Total_Revenue'].sum():,.0f}",
        "",
        "Revenue by city (USD millions):",
        city.round(2).to_string(),
        "",
        "Tickets by event type:",
        events.to_string(),
        "",
        "Revenue share by event type (%):",
        share.round(1).to_string(),
        "",
        f"Busiest month (both years combined): {by_month.idxmax()}  |  quietest: {by_month.idxmin()}",
        "",
        "Platform split (%):",
        platform.round(1).to_string(),
    ]
    text = "\n".join(lines)
    (OUT / "eda_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
