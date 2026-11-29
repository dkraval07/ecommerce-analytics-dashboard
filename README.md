# 📊 E-commerce Analytics Dashboard

An end-to-end analytics project that turns a messy raw orders export into a cleaned dataset, a business-metrics layer, a backtested revenue forecast and an interactive dashboard.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15-4B8BBE)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)

<!-- After deploying, replace the URL below with your Streamlit Cloud app link. -->
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecomm-analytics-dashboard.streamlit.app/)

---

## Overview

The dataset is a raw e-commerce order log (**15,075 rows, 12 columns, Jan 2024 – Oct 2026**) covering 11 products in 4 categories, 5 acquisition channels, 5 regions and 4 payment methods. It has the problems real exports have: duplicate orders, blank customer IDs, returns stored as negative quantities, and two different date formats in one column.

The project answers four business questions:

1. **How is revenue trending**, and what is driving it?
2. **Which products and segments have return problems?**
3. **Who are the valuable customers**, and who is slipping away? (RFM segmentation)
4. **What can we expect over the next 3 months**, and how much should we trust that number?

### Features

- **Reproducible cleaning pipeline**: dedupes on `order_id`, parses mixed date formats safely, keeps blank-customer revenue as `Guest`, and separates returns from sales.
- **Analytics layer**: KPIs, monthly trends with MoM/YoY growth, new vs returning customers, category/product return rates, channel / region / payment breakdowns, and RFM segmentation (Guest excluded).
- **Honest forecasting**: five candidate models compared with a rolling-origin backtest. A naive "no change" benchmark is always included, so a complex model is only used if it truly beats it. Prediction intervals come from the model's own backtest errors.
- **Interactive dashboard**: sidebar filters (date range, region, category, channel), KPI cards with period-over-period deltas, and four analysis tabs.
- **Optional channel ROI**: the data has no marketing spend, so the app lets you enter spend per channel to compute ROAS, ROI and CAC.

---

## Architecture

```mermaid
flowchart LR
    RAW[("data/raw/<br/>raw_ecommerce_orders.csv")] --> DC

    subgraph PKG["src/ package"]
        CFG["config.py<br/>paths, columns, settings, logging"]
        DC["data_cleaning.py<br/>dedupe, mixed dates,<br/>Guest IDs, split returns"]
        AN["analysis.py<br/>KPIs, trends, returns,<br/>channels, RFM"]
        FC["forecasting.py<br/>backtested models,<br/>prediction intervals"]
    end

    DC -->|sales_df and returns_df| AN
    DC -->|sales_df| FC
    AN --> APP
    FC --> APP
    APP["app.py<br/>Streamlit + Plotly dashboard"] --> USER(["Browser / Streamlit Cloud"])

    CFG -.-> DC
    CFG -.-> AN
    CFG -.-> FC
    TESTS["tests/test_cleaning.py<br/>pytest"] -.-> DC
```

### Project structure

```text
.
├── app.py                      # Streamlit + Plotly dashboard
├── src/
│   ├── config.py               # Paths, column names, settings, logging
│   ├── data_cleaning.py        # Cleaning pipeline -> sales_df / returns_df
│   ├── analysis.py             # KPIs, trends, returns, channels, RFM
│   └── forecasting.py          # Model selection, backtest, forecast
├── tests/
│   └── test_cleaning.py        # pytest suite for the cleaning rules
├── data/
│   ├── raw/                    # raw_ecommerce_orders.csv (tracked)
│   └── processed/              # generated outputs (git-ignored)
├── docs/screenshots/           # images used in this README
├── requirements.txt            # runtime dependencies (used by Streamlit Cloud)
├── requirements-dev.txt        # runtime + pytest
└── README.md
```

### Data-cleaning rules

| Rule | Why it matters |
|---|---|
| Parse ISO `YYYY-MM-DD` strictly first, then apply `format='mixed', dayfirst=True` to the rest | Applying `dayfirst=True` to the whole column silently swaps day and month on ISO dates (see insight 7) |
| Deduplicate on `order_id` (keep first) | 75 duplicate order rows removed; they would otherwise double-count revenue |
| Blank `customer_id` → `'Guest'` | Revenue is preserved; Guest is excluded from every customer-level metric and from RFM |
| `quantity < 0` → `returns_df`, `quantity > 0` → `sales_df` | Net revenue comes from sales only; return rates come from returns |
| `net_revenue = quantity × unit_price × (1 − discount_pct)` | Negative for returns, so refunds are reported separately as positive values |

---

## Getting started

**Requirements:** Python 3.12 (3.11+ should work; the pinned versions were tested on 3.12).

```bash
# 1. Clone
git clone https://github.com/<your-username>/ecommerce-analytics-dashboard.git
cd ecommerce-analytics-dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies (runtime + pytest)
pip install -r requirements-dev.txt

# 4. (Optional) run each stage from the command line
python -m src.data_cleaning        # -> data/processed/sales_clean.csv, returns_clean.csv
python -m src.analysis             # -> data/processed/analysis/*.csv|json
python -m src.forecasting          # -> data/processed/forecast_*.csv

# 5. Launch the dashboard
streamlit run app.py
```

The dashboard builds everything from `data/raw/raw_ecommerce_orders.csv` on startup, so step 4 is optional.

### Run the tests

```bash
pytest -q
```

The suite covers the cleaning rules: mixed date formats (including the ISO day/month-swap regression), duplicate removal, Guest IDs, returns separation, revenue calculation, schema validation and file output.

---

## Key business insights

All figures come from this dataset (currency is not specified in the source data, so values are shown as plain numbers).

### 1. Revenue is falling because fewer customers are ordering, not because orders got smaller

- Net revenue grew **71%** from 2024 (352.9k) to 2025 (603.7k), peaked at **66.3k in Dec 2025**, then dropped to **8.2k in Oct 2026**, which is **84% below June 2026** (51.7k).
- Average order value stayed in a stable 82–98 band over the last eight months. The decline is volume: **active customers fell 83%**, from 458 in May 2026 to 80 in Oct 2026.
- Acquisition has stalled: **1,723** customers placed their first order in 2024, **442** in 2025 and **110** in 2026 so far (about 11 a month vs about 37 a month in 2025). The 2024 figure includes customers who existed before the data begins.
- The decline hits every channel, category and region at the same time, which points to a business-wide driver (acquisition stall or a data-extraction gap) rather than a problem in one segment. **First step: confirm the latest months of the extract are complete.**

### 2. A core of repeat buyers carries the business

- **Champions are 29% of identified customers but 60% of revenue**; the top 20% of customers generate 51% of revenue. Customers average 6.2 orders each.
- Only **20%** of identified customers (454 of 2,275) ordered in the last 90 days.
- **595 customers (26%)** sit in *Need Attention*, *At Risk* or *Can't Lose Them*, holding 17% of revenue. These are the most winnable segments for a win-back campaign.
- RFM scores are relative (quintiles). Champions' average recency is about 90 days, so "best" here does not mean "recently active".

### 3. Returns are low and mostly uniform

- **3.1%** of sold order lines are returned (3.2% by units, 3.1% by value); refunds total 42.1k.
- Chi-square tests find **no statistically significant difference** in return rate by region (p = 0.24), category (p = 0.47), acquisition channel (p = 0.35) or payment method (p = 0.58). The West region's higher rate (3.6% vs 3.0% elsewhere) is within normal variation (p = 0.13).
- One product is worth watching: **Running Sneakers returns at 4.4% vs 3.0% for all other products** (p = 0.009). That gap does not survive a correction for testing 11 products, so treat it as a lead to investigate (sizing, quality, product page) rather than a proven problem.

### 4. Discounts cost 107.5k with no visible lift in basket size

- Discounts are **7.3% of gross revenue**. About half of order lines carry no discount; the rest use 10%, 15% or 25% tiers.
- Units per order line are essentially identical across tiers (1.62–1.63). Whether discounts bring *more orders* cannot be tested without a holdout, so an A/B test on discount depth is the natural next step.

### 5. Organic Search is the largest channel; customer value is similar across channels

- Revenue share: Organic Search 37%, Paid Social 24%, Email 15%, Referral 14%, Direct 10%.
- Revenue per identified customer is close across channels (Direct 611, Organic 612, Email 587, Paid Social 568, Referral 543). Paid Social has the highest return rate (3.6%), but the difference is not significant.
- **True channel ROI cannot be computed without spend data.** The dashboard has an input panel for spend per channel that calculates ROAS, ROI and CAC.

### 6. The 3-month forecast is a run-rate, and the models disagree widely

- Five models were backtested over 8 rolling origins. The flat run-rate benchmark had the lowest error (MAE 13.4k per month); trend and seasonal models did worse out of sample.
- **Forecast for Nov 2026 – Jan 2027: 8.2k per month** (80% interval roughly 3.3k–20.3k). In backtests this model over-forecast on average, so downside risk is larger than upside.
- Candidate models' 3-month totals range from **9.7k to 176.9k**. The high end assumes a holiday rebound: November and December beat October in both prior years (+70% / +63% in 2024, +10% / +17% in 2025). Whether that rebound happens depends on whether the recent decline is real.

### 7. Data-quality finding: a "standard" date rule corrupts the data

Parsing the date column with `pd.to_datetime(format='mixed', dayfirst=True)` also flips day and month on ISO dates (`2025-03-07` becomes 7 March → `2025-07-03`). On this file that would silently corrupt **5,194 of 14,324 ISO rows** and produce dates after the dataset ends. The pipeline parses ISO dates strictly first and applies the day-first rule only to the `DD/MM/YYYY` remainder; a regression test locks this in.

### Suggested actions

1. Verify the Jul–Oct 2026 data is complete; if the drop is real, diagnose acquisition first.
2. Launch a win-back campaign for At Risk / Need Attention / Can't Lose Them customers.
3. Record marketing spend by channel so ROI can be measured.
4. A/B test discount depth instead of applying blanket discounts.
5. Review Running Sneakers returns (fit, sizing, quality).

---

## Screenshots

<!-- Capture these from the running app and save them in docs/screenshots/ using the filenames below. -->

| Overview & KPIs | Revenue & Trends |
|---|---|
| ![Overview and KPI cards](docs/screenshots/01-overview-kpis.PNG) | ![Revenue and trends tab](docs/screenshots/02-revenue-trends.png) |

| Product & Return Analysis | Customer RFM Segments |
|---|---|
| ![Product and return analysis tab](docs/screenshots/03-returns.png) | ![RFM segments tab](docs/screenshots/04-rfm-segments.png) |

| Revenue Forecast |
|---|
| ![Revenue forecast tab](docs/screenshots/05-forecast.png) |

---

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`data/raw/raw_ecommerce_orders.csv` is tracked; `data/processed/` is git-ignored and regenerated).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** and select the repository, the `main` branch and `app.py` as the main file.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically; `requirements-dev.txt` is only for local development and testing.

---

## Tech stack

| Area | Tools |
|---|---|
| Data processing | pandas, NumPy |
| Forecasting | statsmodels (Holt-Winters / exponential smoothing family) |
| Visualisation & app | Plotly, Streamlit |
| Quality | pytest, type hints, docstrings, `logging` |

## Limitations & roadmap

- No marketing spend or cost-of-goods data, so channel ROI is revenue-based and requires manual spend input.
- Only 34 months of history and a structural break in the most recent months, so the forecast is low-confidence by nature.
- RFM scores are relative to the selected population.
- **Roadmap:** unit tests for `analysis.py` and `forecasting.py`, a GitHub Actions CI workflow, and cohort-retention analysis.

## Author

Built by Dhruvin Raval.
