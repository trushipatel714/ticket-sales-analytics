# Ticket Sales Analytics: US Market

Data cleaning, exploratory analysis and demand forecasting for a simulated
US event-ticketing platform. Built from the work I did during my **Data
Analytics internship at Rlogical Techsoft Pvt. Ltd.** (December 2025).

![Monthly demand forecast](results/demand_forecast.png)

> **About the data:** Company data couldn't be shared for privacy reasons, so
> during the internship we worked with **simulated** data. This repo builds
> that dataset from scratch (`src/generate_data.py`). No real customer or
> company data is included.

## The business questions

1. Which cities and event types bring in the most revenue?
2. How does demand change through the year?
3. Does a higher ticket price reduce how many tickets people buy?
4. Can we forecast next season's demand?
5. Real booking systems have **bot bookings, duplicate transactions and
   failed payments**. Can we catch them before they distort the reports?

## Pipeline

```
generate_data.py  →  clean_data.py  →  eda.py  →  predict.py
 (20,700 rows,        (validation,      (charts,     (moving average,
  with injected        duplicates,       summary)     regression,
  data problems)       anomaly flags)                 forecast)
```

| Column | Description |
|---|---|
| Booking_ID | Unique booking ID, issued in time order |
| Booking_Date | Date of booking (2024–2025) |
| Event_Type | Concert, Sports, Theatre, Festival |
| City | New York, Los Angeles, Chicago, Houston, San Francisco |
| Ticket_Price_USD | Price per ticket |
| Tickets_Sold | Tickets in that booking |
| Platform | Mobile App / Web |
| Payment_Mode | Card, Wallet, PayPal, Bank Transfer |
| Total_Revenue | Price × Tickets |

## Results

### 1. Cleaning the data
The generator plants 1,000 problem rows (about 5% of the data) and labels them, so the
cleaning step can be scored:

| Problem | How it's detected | Caught |
|---|---|---|
| Bot bookings (25–80 tickets at once) | IQR outlier rule per event type | 300 / 300 |
| Duplicate transactions (network retries) | Identical record logged twice | 400 / 400 |
| Payment gateway failures | Missing payment mode / revenue | 200 / 200 |
| Corrupted prices | Price ≤ 0 validation rule | 100 / 100 |

It catches every planted problem with zero good rows removed. That's
partly because the planted problems are clear-cut: real-world bots and duplicates are
messier (slightly different timestamps, smaller bot orders), so this is a
best-case check of the rules, not a claim about production accuracy.

### 2. Exploratory analysis

| | |
|---|---|
| ![](results/city_revenue.png) | ![](results/event_tickets.png) |
| ![](results/revenue_share.png) | ![](results/monthly_trend.png) |

- **New York** brings in the most revenue (~$1.58M of $5.3M), followed by Los Angeles.
- **Concerts and sports** together make up about **71% of revenue**.
- Demand peaks in **July** and is lowest in **January**, which follows the summer
  concert and festival season.
- **62%** of bookings come through the **mobile app**.

### 3. Prediction

![](results/price_vs_demand.png)

- **Price vs demand:** every +$10 in ticket price means about **0.12 fewer
  tickets per booking**. R² is only 0.07, so price alone explains little of
  the variation in an individual booking. The overall trend is clear, but
  individual purchases vary a lot.
- **Monthly forecast:** a linear trend + monthly seasonality model, trained on
  Jan 2024–Jun 2025 and tested on the 6 held-out months:

| Method | Error (MAPE) |
|---|---|
| Trend + seasonality model | **2.9%** |
| Baseline: same month last year | 11.3% |

The baseline misses because demand grew year over year. The model picks
up that growth.

## Run it yourself

```bash
git clone https://github.com/trushipatel714/ticket-sales-analytics.git
cd ticket-sales-analytics
pip install -r requirements.txt
python run_all.py
```

All charts and summaries are written to `results/`. Change `--rows` or
`--seed` in `generate_data.py` to create a different dataset.

## Project structure

```
├── src/
│   ├── generate_data.py   # simulated dataset + injected data problems
│   ├── clean_data.py      # validation, de-duplication, anomaly detection
│   ├── eda.py             # charts and summary stats
│   └── predict.py         # moving average, regression, forecast
├── results/               # charts + text summaries
├── data/                  # generated CSVs (not committed, see .gitignore)
├── run_all.py
└── requirements.txt
```

## What I learned
- The full analytics lifecycle: collect, clean, explore, model, communicate
- Why data quality matters: a few hundred bot bookings would inflate
  "tickets sold" and distort demand forecasts
- Always comparing a model against a simple baseline before trusting it

## Tools
Python · pandas · NumPy · scikit-learn · Matplotlib

---
**Author:** Trushi Patel · CS @ Penn State Harrisburg
