# E-Commerce Customer Analytics — Data Warehouse Project

This repo covers **my individual contribution** to a larger team project: an E-Commerce Intelligence Platform built on the [Olist Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), developed for the "Nhà kho dữ liệu và tích hợp" (Data Warehouse & Integration) course at UEL.

The full team project also includes ETL pipelines (Bronze/Silver/Gold Medallion architecture, dbt, MotherDuck), Star Schema data modeling, Power BI/Streamlit dashboards, and a GenAI natural-language query assistant — those parts were built by other team members and are **not included here**.

## My contribution

- **Customer Behavior EDA** — analyzed purchasing patterns across 96K+ customers using data from the Gold layer of the warehouse; identified a critical retention gap (97% one-time buyers, 0.48% month-1 repeat rate).
- **RFM Customer Segmentation** — engineered Recency/Frequency/Monetary features and applied K-Means clustering to segment repeat customers into Champions/Loyal/At-Risk tiers, and one-time customers by recency and spend.
- **Revenue Forecasting** — built a Prophet-based monthly revenue forecasting model, resolving data leakage (from using future order counts) and unstable yearly-seasonality effects (caused by a short 18-month history) to reach MAPE = 8.22%, beating the naive baseline (9.6%).

## Structure

```
├── customer_eda.ipynb          # Customer behavior & retention analysis
├── rfm_segmentation.ipynb      # RFM feature engineering + K-Means segmentation
├── revenue_forecasting.ipynb   # Prophet forecasting model + evaluation
└── README.md
```

## Tech stack

Python · pandas · scikit-learn · Prophet · matplotlib/seaborn · SQL (querying the Gold layer)

## Data source

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (2016–2018), accessed via the team's Data Warehouse (Gold layer tables: `fact_orders`, `fact_payments`, `dim_customer`).
