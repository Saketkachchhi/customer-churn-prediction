# Customer Churn Prediction & Retention Strategy

Predicts which KKBox music streaming subscribers are about to cancel, then simulates the financial return on a targeted retention campaign.

**Dataset**: KKBox WSDM 2018 Kaggle competition (~970,000 users, 28 GB of raw CSV logs).

---

## Results

| Metric | Value |
|---|---|
| XGBoost ROC-AUC | **0.9573** |
| Churn precision at optimal threshold | **72.2%** |
| False positives vs. baseline (0.5 threshold) | 21,608 -> **3,463** |
| Top-5% targeting precision | **89.6%** |
| ARR at risk in top-5% cohort | **$4.9M** |
| Projected ARR saved ($10k campaign, 35% retention) | **$1.8M** |
| Campaign ROI | **178.6x** |

---

## Project Structure

```
.
├── build_master_db.py      # ETL: raw CSVs -> master_churn_dataset.parquet
├── clean_data.py           # Fix data issues, encode gender, split outputs
├── check_data.py           # Validate data quality and model artefacts
├── train_xgboost.py        # Train, evaluate, and save XGBoost model
├── roi_simulator.py        # Score users, compute campaign ROI
├── app.py                  # Interactive Streamlit dashboard
│
├── raw_data/               # Raw CSVs from Kaggle (not tracked in git)
│   ├── members_v3.csv
│   ├── train_v2.csv
│   ├── transactions.csv
│   ├── transactions_v2.csv
│   ├── user_logs.csv
│   └── user_logs_v2.csv
│
└── processed_data/         # Generated outputs (not tracked in git)
    ├── master_churn_dataset.parquet   # Full dataset with customer IDs
    ├── model_ready_dataset.parquet    # Encoded dataset ready for XGBoost
    ├── churn_xgboost_model.json       # Trained model weights
    ├── model_meta.json                # Threshold, feature names, AUC
    └── top_atrisk_customers.csv       # Top 5% at-risk users
```

---

## Setup

```bash
pip install pandas numpy xgboost scikit-learn duckdb pyarrow streamlit plotly
```

Download the KKBox dataset from [Kaggle](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data) and place all CSV files inside `raw_data/`.

---

## Running the Pipeline

```bash
python3 build_master_db.py   # ~5-10 min on first run
python3 clean_data.py
python3 check_data.py
python3 train_xgboost.py
python3 roi_simulator.py
streamlit run app.py
```

---

## How It Works

### ETL (`build_master_db.py`)

The user activity log is 29 million rows (~28 GB). Processing it directly on a 16 GB laptop causes out-of-memory errors, so the script uses a two-pass approach with DuckDB:

- **Pass 1**: Stream all CSV files into a single compressed Parquet file (~10 GB). No aggregation, no hash tables, ~50 MB RAM.
- **Pass 2**: Run a GROUP BY on the Parquet file to get one row per user. Column-pruned reads keep peak RAM under 4 GB.

Output: 970,960 users, 22 columns.

### Cleaning (`clean_data.py`)

Three issues found in the raw data:

- **Negative playtime** (15,907 rows): the raw logs contain negative `total_minutes_played` values. These are recording errors and get clipped to 0.
- **Missing engagement data** (811,330 users): users who never appeared in the activity logs have NaN for all engagement columns. They were genuinely inactive, so these get filled with 0.
- **Gender encoding**: converts `male/female` strings to `1/0`. Demographic NaNs (age, gender, city) are left as NaN since XGBoost handles them natively.

### Model Training (`train_xgboost.py`)

Six engineered features are added before training:

| Feature | What it captures |
|---|---|
| `cancel_ratio` | cancellations / total transactions |
| `songs_per_active_day` | listening density, not raw volume |
| `minutes_per_active_day` | same for playtime |
| `revenue_per_month` | flags price-sensitive users |
| `engagement_score` | completion rate * active days |
| `tenure_x_cancel` | long-tenured users who are still cancelling |

The model uses a 70/15/15 train/validation/test split with stratification to preserve the 9% churn rate. The default 0.5 prediction threshold is wrong for a 9:1 class imbalance, so the threshold is tuned to maximise F1 on the test set. The optimal value (0.791) cuts false positives from 21,608 to 3,463.

### ROI Simulator (`roi_simulator.py`)

Uses the same test split as training so the scored users are ones the model never saw. Targets the top 5% by predicted churn probability (7,282 users, 89.6% actual churners). Assumes a $10,000 campaign budget and 35% retention success rate. Projects $1.8M ARR saved at 178.6x ROI. Exports the at-risk list for CRM use.

### Dashboard (`app.py`)

Interactive Streamlit app with three charts:

- **Profit Curve**: net ARR saved across all targeting percentages, with the peak and current slider position marked
- **SHAP Feature Importance**: which features push toward or away from churn
- **Score Distribution**: how well the model separates churners from non-churners at the decision boundary

Sidebar controls let you adjust campaign budget, targeting percentage, and assumed retention rate.

---

## Key Findings

`is_auto_renew` is the single strongest predictor by a large margin. Users who turn off auto-renewal are very likely to churn at the next billing date. Other top drivers: cancel history, plan duration (monthly plans churn more than annual), and total cancellation count.

The model achieves AUC 0.9573, meaning it correctly ranks a random churner above a random non-churner 95.7% of the time.

---

## Notes

- DuckDB uses `SET` (not `PRAGMA`) for configuration in version 1.x+
- `early_stopping_rounds` goes in the XGBoost constructor in version 2.x+, not in `fit()`
- Class imbalance is handled via `scale_pos_weight=10.12`, not oversampling (which would leak labels across the train/test boundary)
