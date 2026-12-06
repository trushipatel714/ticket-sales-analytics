"""
Demand prediction for the US ticket market.

Three techniques from the internship:
1. Moving average   - smooths month-to-month noise to show the trend.
2. Linear regression (price vs demand) - how ticket quantity per booking
   changes as price goes up.
3. Trend forecasting - linear trend + monthly seasonality fitted on 2024
   and the first half of 2025, then tested on the held-out last 6 months.

Usage:
    python src/predict.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, r2_score

DATA = Path("data/clean_ticket_sales.csv")
OUT = Path("results")
BLUE, ORANGE, GREY = "#2a6f97", "#e9a03b", "#8d99ae"


def moving_average(monthly: pd.Series, window: int = 3) -> pd.Series:
    return monthly.rolling(window).mean()


def price_vs_demand(df: pd.DataFrame):
    X = df[["Ticket_Price_USD"]].values
    y = df["Tickets_Sold"].values
    model = LinearRegression().fit(X, y)
    r2 = r2_score(y, model.predict(X))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sample = df.sample(min(3000, len(df)), random_state=0)
    ax.scatter(sample["Ticket_Price_USD"], sample["Tickets_Sold"], s=6, alpha=0.25, color=GREY)
    xs = np.linspace(df["Ticket_Price_USD"].min(), df["Ticket_Price_USD"].max(), 100)
    ax.plot(xs, model.predict(xs.reshape(-1, 1)), color=ORANGE, linewidth=2.5, label="Linear fit")
    ax.set_title("Ticket price vs tickets per booking", fontsize=13, weight="bold", loc="left")
    ax.set_xlabel("Ticket price (USD)")
    ax.set_ylabel("Tickets per booking")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "price_vs_demand.png", dpi=150)
    plt.close(fig)
    return model.coef_[0], model.intercept_, r2


def forecast(monthly: pd.Series, test_months: int = 6):
    data = monthly.to_frame("tickets")
    data["t"] = np.arange(len(data))
    month_dummies = pd.get_dummies(data.index.month, prefix="m", drop_first=True).astype(int)
    month_dummies.index = data.index
    X = pd.concat([data[["t"]], month_dummies], axis=1)
    y = data["tickets"]

    X_train, X_test = X.iloc[:-test_months], X.iloc[-test_months:]
    y_train, y_test = y.iloc[:-test_months], y.iloc[-test_months:]

    model = LinearRegression().fit(X_train, y_train)
    pred = pd.Series(model.predict(X_test), index=y_test.index)
    mape = mean_absolute_percentage_error(y_test, pred)

    # Naive baseline: predict the same month's value from the year before
    naive = y.shift(12).iloc[-test_months:]
    naive_mape = mean_absolute_percentage_error(y_test, naive)
    return pred, mape, naive_mape


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["Booking_Date"])
    monthly = df.set_index("Booking_Date").resample("MS")["Tickets_Sold"].sum()

    ma = moving_average(monthly)
    slope, intercept, r2 = price_vs_demand(df)
    pred, mape, naive_mape = forecast(monthly)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(monthly.index, monthly.values, color=GREY, marker="o", label="Actual")
    ax.plot(ma.index, ma.values, color=BLUE, linewidth=2.5, label="3-month moving average")
    ax.plot(pred.index, pred.values, color=ORANGE, linewidth=2.5, linestyle="--",
            marker="s", label="Forecast (held-out months)")
    ax.axvspan(pred.index[0], pred.index[-1], color=ORANGE, alpha=0.08)
    ax.set_title("Monthly ticket demand: trend and forecast", fontsize=13, weight="bold", loc="left")
    ax.set_ylabel("Tickets")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "demand_forecast.png", dpi=150)
    plt.close(fig)

    lines = [
        "Price vs demand (linear regression):",
        f"  tickets_per_booking = {intercept:.3f} + ({slope:.4f} x price)",
        f"  -> every +$10 in price changes tickets per booking by {slope * 10:+.3f}",
        f"  R^2 = {r2:.3f}",
        "",
        "Monthly demand forecast (trend + seasonality, last 6 months held out):",
        f"  Model MAPE          : {mape:.1%}",
        f"  Same-month-last-year: {naive_mape:.1%}  (baseline)",
    ]
    text = "\n".join(lines)
    (OUT / "prediction_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
