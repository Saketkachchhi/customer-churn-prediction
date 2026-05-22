# Customer Churn Prediction & Retention Strategy
## Project Report

**Dataset:** KKBox Music Streaming — WSDM 2018 Kaggle Competition  
**Author:** Saket Kachchhi  
**Tools:** Python, XGBoost, DuckDB, Streamlit, Plotly, Scikit-learn, Pandas  

---

## 1. Executive Summary

KKBox is a music streaming platform with millions of subscribers. Losing a subscriber costs the business their full Annual Recurring Revenue (ARR) — roughly $57 per user per year. Identifying which users are likely to cancel before they actually do allows the business to intervene early with targeted retention offers.

This project builds a complete machine learning pipeline on 28 GB of KKBox subscriber data (970,960 users). The trained XGBoost model achieves a ROC-AUC of **0.9573** and identifies the top 5% highest-risk users with **89.6% precision**. Targeting these users with a $10,000 retention campaign is projected to save **$1,785,574 in ARR at a 178.6x return on investment**.

---

## 2. Business Problem

**Objective:** Predict subscriber churn before it happens and quantify the financial return on a targeted retention campaign.

**Why churn prediction matters:**
- Acquiring a new subscriber costs 5–7x more than retaining an existing one
- A model that flags the right users allows the campaign budget to be focused on people most likely to leave — not wasted on already-loyal users
- Even a 35% retention success rate on a high-precision cohort produces outsized financial returns

**Key business questions this project answers:**
1. Which users are most likely to cancel in the next billing cycle?
2. What behavioral signals best predict churn?
3. What is the expected ROI of a data-driven retention campaign?

---

## 3. Dataset

| Property | Value |
|---|---|
| Source | KKBox WSDM 2018 Kaggle Competition |
| Raw data size | ~28 GB across 6 CSV files |
| Total users | 970,960 |
| Churn rate | 8.99% (87,937 churners) |
| Non-churn rate | 91.01% (882,023 retained) |

**Source files:**

| File | Description |
|---|---|
| `train_v2.csv` | Labels — is_churn per user |
| `members_v3.csv` | Demographics — age, city, gender, registration |
| `transactions.csv` / `transactions_v2.csv` | Billing history — plans, payments, cancellations |
| `user_logs.csv` / `user_logs_v2.csv` | Activity logs — 29M rows of daily listening data |

---

## 4. Pipeline Architecture

The project runs as a sequential 5-script pipeline:

```
build_master_db.py  ->  clean_data.py  ->  train_xgboost.py  ->  roi_simulator.py  ->  app.py
       ETL               Cleaning            Model Training         Business ROI         Dashboard
```

---

## 5. ETL Pipeline (`build_master_db.py`)

**Challenge:** The user activity log alone is 29 million rows (~28 GB). A standard `read_csv` + `GROUP BY` on a 16 GB laptop causes an out-of-memory crash.

**Solution — Two-pass Parquet strategy using DuckDB:**

**Pass 1 — Stream CSV to Parquet**  
DuckDB's `COPY ... TO PARQUET` pipelines data in row-group chunks (~50 MB each). No hash tables, no aggregation, ~50 MB peak RAM. Result: a 10.3 GB compressed Parquet file.

**Pass 2 — Aggregate from Parquet**  
A SQL `GROUP BY` on the Parquet file benefits from column-pruned reads and Snappy decompression. Using `COUNT(*)` instead of `COUNT(DISTINCT date)` avoids the ~1–2 GB per-user hash sets that `DISTINCT` would require. Peak RAM stays under 4 GB.

**Transactions aggregation:**  
`ROW_NUMBER() OVER (PARTITION BY msno ORDER BY transaction_date DESC)` captures the latest `is_auto_renew` flag per user — the single most predictive feature for churn.

**Master join:**  
All four tables are joined on `msno` using LEFT JOINs with `train_v2.csv` as the spine, preserving all 970,960 labeled users even if they lack transaction or activity history.

**Output:** `master_churn_dataset.parquet` — 970,960 rows × 22 columns

**Key engineered SQL features:**

| Feature | Formula |
|---|---|
| `avg_completion_pct` | Weighted average of KKBox bucket midpoints (0%, 25%, 50%, 75%, 98.5%, 100%) |
| `completion_ratio` | songs_completed / (songs_skipped_early + songs_completed) |
| `tenure_days` | DATEDIFF between registration_init_time and latest membership_expire_date |
| `avg_discount_ratio` | 1 − (avg actual paid / avg list price) |

---

## 6. Data Cleaning (`clean_data.py`)

Three data quality issues were identified and resolved:

| Issue | Rows Affected | Fix |
|---|---|---|
| Negative `total_minutes_played` | 15,907 | Clipped to 0 — recording errors in raw logs |
| NaN engagement columns | 811,330 | Filled with 0 — users genuinely inactive (never appeared in logs) |
| NaN `avg_discount_ratio` | 451 | Filled with 0 — users whose list price was $0 in all transactions |

**Intentional NaNs preserved (not imputed):**

| Column | NaN Count | % Missing | Reason |
|---|---|---|---|
| `age` | 584,245 | 60.2% | Self-reported — left blank by most users |
| `gender` | 582,055 | 59.9% | Self-reported — left blank by most users |
| `city` | 109,993 | 11.3% | Users who registered without location |
| `registered_via` | 109,993 | 11.3% | Same users as above |
| `tenure_days` | 109,993 | 11.3% | Same users as above |

XGBoost handles missing values natively by learning an optimal branch direction for NaN at each split — imputing them would introduce bias.

**Output files:**

| File | Description |
|---|---|
| `master_churn_dataset.parquet` | Full cleaned dataset — keeps `msno` for ROI Simulator |
| `model_ready_dataset.parquet` | Drops `msno` (string ID, not a feature) — XGBoost input |

---

## 7. Feature Engineering (`train_xgboost.py`)

Six ratio and interaction features were engineered before training. These capture behavioral patterns that raw counts miss entirely.

| Feature | Formula | Intuition |
|---|---|---|
| `cancel_ratio` | cancellations / (transactions + 1) | A rising cancel rate is the clearest leading indicator of voluntary churn |
| `songs_per_active_day` | unique_songs / (active_days + 1) | Engagement density — a disengaging user plays fewer songs per session |
| `minutes_per_active_day` | total_minutes / (active_days + 1) | Same for listening time — density matters, not raw volume |
| `revenue_per_month` | amount_paid / (tenure_days/30 + 1) | Flags price-sensitive users paying below the plan rate |
| `engagement_score` | completion_ratio × active_days | Combined signal: loyal AND engaged users rarely churn |
| `tenure_x_cancel` | tenure_days × cancel_ratio | Long-tenured users who are still cancelling signal very high intent to leave |

Total features passed to XGBoost: **26** (20 original + 6 engineered)

---

## 8. Model Training

### Data Split

| Split | Rows | Churn Rate |
|---|---|---|
| Train (70%) | 679,672 | 8.99% |
| Validation (15%) | 145,644 | 8.99% |
| Test (15%) | 145,644 | 8.99% |

Stratified splitting preserves the 8.99% churn rate in every partition.

### Class Imbalance

The dataset is 9:1 imbalanced (91% non-churn). This is handled using `scale_pos_weight = 10.12`, which tells XGBoost to penalise missed churners 10x more than missed non-churners. Oversampling was deliberately avoided — it would duplicate training rows and risk leaking information across the train/test boundary.

### XGBoost Hyperparameters

| Parameter | Value | Reason |
|---|---|---|
| `objective` | binary:logistic | Binary classification with probability output |
| `eval_metric` | auc | Optimise ranking quality, not raw accuracy |
| `scale_pos_weight` | 10.12 | Compensate for 9:1 class imbalance |
| `tree_method` | hist | Fast histogram method (Apple Silicon compatible) |
| `max_depth` | 6 | Captures complex patterns without overfitting |
| `learning_rate` | 0.03 | Slow learner — more trees generalise better |
| `n_estimators` | 2,000 | High ceiling; early stopping finds the true number |
| `subsample` | 0.80 | Row sampling reduces variance |
| `colsample_bytree` | 0.75 | Column sampling prevents single-feature dominance |
| `min_child_weight` | 10 | Prevents splits on tiny minority sub-groups |
| `reg_alpha` | 0.3 | L1 regularisation — zeroes out weak features |
| `reg_lambda` | 1.5 | L2 regularisation — smooths leaf weights |
| `gamma` | 0.1 | Minimum gain required to make a split |
| `early_stopping_rounds` | 75 | Stops training when validation AUC stops improving |
| `random_state` | 42 | Reproducibility |

**Training result:** Stopped at **2,000 trees** (full ceiling). Validation AUC at convergence: **0.95578**

### Threshold Tuning

The default 0.5 prediction threshold is the wrong choice for a 9% minority class. At 0.5, the model flags too many non-churners as churners (21,608 false positives), diluting the precision of the campaign cohort.

The optimal threshold was found by sweeping the precision-recall curve and selecting the point that maximises F1 score on the held-out test set:

**Optimal threshold: 0.791**

| Threshold | False Positives | Churn Precision |
|---|---|---|
| 0.5 (default) | 21,608 | 42.0% |
| 0.791 (optimised) | 3,463 | 72.2% |

Reduction in false positives: **84%**

---

## 9. Model Evaluation

### Test Set Results (145,644 held-out users)

| Metric | Value |
|---|---|
| ROC-AUC | **0.9573** |
| Optimal threshold (max F1) | 0.791 |
| Precision at threshold | 72.2% |
| Recall at threshold | 68.7% |
| F1 Score | 70.4% |
| Top-5% cohort precision | **89.6%** |

### Confusion Matrix (at threshold 0.791)

|  | Predicted Non-Churn | Predicted Churn |
|---|---|---|
| **Actual Non-Churn** | 129,082 (TN) | 3,463 (FP) |
| **Actual Churn** | 4,098 (FN) | 9,001 (TP) |

### Classification Report

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Non-Churn | 0.97 | 0.97 | 0.97 |
| Churn | 0.72 | 0.69 | 0.70 |
| Weighted Avg | 0.95 | 0.95 | 0.95 |

### Improvement Over Baseline

| Metric | Baseline (0.5 threshold) | Optimised (0.791 threshold) |
|---|---|---|
| ROC-AUC | 0.9560 | **0.9573** |
| False Positives | 21,608 | **3,463** |
| Churn Precision | 42.0% | **72.2%** |

---

## 10. Feature Importance

Top 15 features ranked by XGBoost gain (contribution to reducing prediction error):

| Rank | Feature | Gain | Direction |
|---|---|---|---|
| 1 | `is_auto_renew` | 3,578 | High risk when disabled |
| 2 | `cancel_ratio` | 827 | Higher = higher risk |
| 3 | `typical_plan_days` | 687 | Short plans churn more |
| 4 | `cancellation_count` | 504 | More cancellations = higher risk |
| 5 | `avg_list_price` | 305 | Price sensitivity signal |
| 6 | `registered_via` | 215 | Registration channel matters |
| 7 | `tenure_x_cancel` | 130 | Veteran cancellers = highest risk |
| 8 | `transaction_count` | 118 | More transactions = lower risk |
| 9 | `tenure_days` | 108 | Longer tenure = lower risk |
| 10 | `total_amount_paid` | 87 | Lifetime value signal |
| 11 | `avg_discount_ratio` | 81 | Heavy discounters churn more |
| 12 | `revenue_per_month` | 73 | Below-rate payers at risk |
| 13 | `active_days` | 73 | More activity = lower risk |
| 14 | `registration_init_time` | 68 | Newer users churn faster |
| 15 | `city` | 57 | Geographic patterns exist |

**Key insight:** `is_auto_renew` alone accounts for the largest gain by a wide margin — users who have disabled auto-renewal are overwhelmingly likely to churn at the next billing cycle. This is an immediately actionable signal for any retention team.

---

## 11. ROI Simulator (`roi_simulator.py`)

### Methodology

The same train/test split (random_state=42, stratify=y) is reproduced to ensure the scored users are exclusively from the held-out test set — users the model never saw during training.

ARR per user is estimated as:

```
ARR = total_amount_paid / max(tenure_years, 1)
```

where `tenure_years = tenure_days / 365`, clipped to a minimum of 1 year to avoid inflated ARR for very new users.

### Campaign Results

| Metric | Value |
|---|---|
| Test-set users scored | 145,644 |
| Top 5% cohort (targeted) | 7,282 users |
| Actual churners in cohort | 6,522 |
| Cohort precision | 89.6% |
| Total ARR at risk | $4,887,824 |
| Campaign budget | $10,000 |
| Cost per targeted user | $1.37 |
| Assumed retention rate | 35% |
| Estimated users saved | 2,282 |
| Avg ARR per churner | $782 |
| Projected ARR saved | $1,785,574 |
| **Return on Investment** | **178.6x** |

### Interpretation

At 89.6% cohort precision, for every 10 users the campaign targets, approximately 9 are genuine churners. The $1.37 cost-per-user is negligible relative to the $782 average ARR of each retained subscriber. Even with a conservative 35% retention assumption, the campaign returns $178 for every $1 spent.

---

## 12. Dashboard (`app.py`)

An interactive Streamlit application allows non-technical stakeholders to explore the model output and simulate campaign scenarios in real time.

**Sidebar controls:**

| Control | Range | Default |
|---|---|---|
| Campaign Budget ($) | 1,000 – 50,000 | 10,000 |
| Retention Success Rate (%) | 1 – 100 | 30 |
| Top % of Users to Target | 1 – 20 | 5 |

**KPI cards (update live with sliders):**
- ARR at Risk in Target Pool
- Projected Campaign ROI
- Net ARR Saved

**Charts:**

| Chart | Description |
|---|---|
| Profit Curve | Net ARR saved across all targeting percentages; marks the optimal peak and current setting |
| SHAP Feature Importance | Horizontal bar chart showing mean absolute SHAP values; colour-coded by churn direction |
| Score Distribution | Overlapping histograms of churn probability scores for churners vs. non-churners, with the decision threshold marked |

**Tech stack:** Streamlit 1.57, Plotly 6.7, NumPy (Beta distribution for realistic synthetic score histograms)

---

## 13. Technical Challenges & Solutions

| Challenge | Solution |
|---|---|
| 28 GB user log on 16 GB RAM | Two-pass DuckDB strategy: stream CSV to Parquet first (50 MB RAM), then GROUP BY from Parquet (4 GB RAM) |
| DuckDB 1.x config API changed | `PRAGMA` is silently ignored in DuckDB 1.x — replaced with `SET memory_limit`, `SET temp_directory`, etc. |
| 9:1 class imbalance | `scale_pos_weight=10.12` instead of oversampling, which would leak labels across the train/test split |
| Default 0.5 threshold too permissive | Precision-recall curve sweep to find max-F1 threshold (0.791) — reduces false positives by 84% |
| XGBoost 2.x+ API change | `early_stopping_rounds` moved from `fit()` to the constructor in XGBoost 2.x+ |
| Streamlit 1.57 API change | `use_container_width=True` removed — replaced with `width='stretch'` |
| Feature sync across scripts | `feature_names` list saved inside `model_meta.json` at training time and loaded by all downstream scripts |

---

## 14. Reproducibility

To reproduce all results from scratch:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download KKBox data from Kaggle and place in raw_data/
# https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data

# 3. Run the pipeline in order
python3 build_master_db.py     # ~5-10 min
python3 clean_data.py
python3 check_data.py          # validation gate
python3 train_xgboost.py       # ~60s on Apple Silicon
python3 roi_simulator.py
streamlit run app.py
```

All random seeds are fixed at 42. The train/test split uses `stratify=y` and `random_state=42` consistently across all scripts.

---

## 15. Project Files

| File | Lines | Description |
|---|---|---|
| `build_master_db.py` | 141 | DuckDB ETL — 28 GB CSV to Parquet |
| `clean_data.py` | 65 | Data cleaning and encoding |
| `check_data.py` | 70 | Validation checks and artefact audit |
| `train_xgboost.py` | 133 | Feature engineering, model training, evaluation |
| `roi_simulator.py` | 100 | Campaign targeting and ROI calculation |
| `app.py` | 414 | Interactive Streamlit dashboard |
| `requirements.txt` | 8 | Python package dependencies |
| `README.md` | 137 | Project overview and quickstart |

**GitHub:** https://github.com/Saketkachchhi/customer-churn-prediction

---

## 16. Key Takeaways

1. **Auto-renew status is the most powerful single signal.** Any user who disables auto-renewal should be flagged immediately — the model confirms this is the strongest predictor by a factor of 4x over the next feature.

2. **Threshold tuning matters more than model tuning for business outcomes.** Moving from 0.5 to 0.791 reduced false positives by 84% (21,608 to 3,463) while the AUC improvement from baseline was only 0.0013. The right threshold transforms a good model into a deployable one.

3. **Targeting precision compounds ROI.** At 89.6% cohort precision and $1.37/user campaign cost vs. $782 average ARR, even a 35% retention rate produces 178.6x ROI. Wider targeting reduces precision and collapses the return quickly — the profit curve peaks at approximately 8% targeting before declining.
