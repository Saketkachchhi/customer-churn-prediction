"""
Data Quality Check
Run after build_master_db.py and clean_data.py to verify the dataset before training.
"""
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

print("Loading master_churn_dataset.parquet ...")
df = pd.read_parquet("processed_data/master_churn_dataset.parquet")

print("\n--- 1. BASIC SHAPE & TYPES ---")
print(f"Total Rows    : {df.shape[0]:,}")
print(f"Total Columns : {df.shape[1]}")
print("\nData Types:")
print(df.dtypes.to_string())

print("\n--- 2. MISSING DATA CHECK ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({"Missing Values": missing, "Percentage (%)": missing_pct})
missing_df = missing_df[missing_df["Missing Values"] > 0].sort_values("Percentage (%)", ascending=False)
if missing_df.empty:
    print("No missing values - dataset is complete.")
else:
    print(missing_df.to_string())
    print("\nNote: Demographic NaNs (age, gender, city) are intentional.")
    print("      XGBoost handles them natively - no imputation needed.")

print("\n--- 3. IRREGULAR DATA CHECK ---")
print(f"Negative age values        : {(df['age'] < 0).sum():,}  (should be 0)")
print(f"Age > 100                  : {(df['age'] > 100).sum():,}  (should be 0)")
print(f"Negative minutes played    : {(df['total_minutes_played'] < 0).sum():,}  (should be 0)")
print(f"Negative amount paid       : {(df['total_amount_paid'] < 0).sum():,}  (should be 0)")

print("\n--- 4. XGBOOST READINESS (model_ready_dataset.parquet) ---")
mdf = pd.read_parquet("processed_data/model_ready_dataset.parquet")
str_cols = mdf.select_dtypes(include=["object", "str"]).columns.tolist()
if str_cols:
    print(f"WARNING - string columns still present: {str_cols}")
else:
    print("SUCCESS - no string columns. model_ready_dataset.parquet is XGBoost-ready.")
print(f"Shape: {mdf.shape[0]:,} rows × {mdf.shape[1]} features")

print("\n--- 5. TARGET DISTRIBUTION ---")
dist = df["is_churn"].value_counts(normalize=True) * 100
print(f"Non-churn (0) : {dist[0]:.2f}%")
print(f"Churn     (1) : {dist[1]:.2f}%")
print(f"scale_pos_weight for XGBoost : {dist[0]/dist[1]:.2f}")

print("\n--- 6. MODEL ARTEFACTS ---")
import os, json
artefacts = {
    "master_churn_dataset.parquet" : "Full dataset (with msno - for ROI Simulator)",
    "model_ready_dataset.parquet"  : "XGBoost training file (no msno, gender encoded)",
    "churn_xgboost_model.json"     : "Trained XGBoost model",
    "model_meta.json"              : "Optimal threshold, feature names, AUC",
    "top_atrisk_customers.csv"     : "Top 5% at-risk users with churn probability",
}
for fname, desc in artefacts.items():
    path   = f"processed_data/{fname}"
    exists = "✓" if os.path.exists(path) else "✗ MISSING"
    size   = f"{os.path.getsize(path)/1e6:.1f} MB" if os.path.exists(path) else ""
    print(f"  {exists}  {fname:<40} {size:<10}  {desc}")

meta = json.load(open("processed_data/model_meta.json"))
print(f"\nModel AUC (test)          : {meta['test_auc']:.4f}")
print(f"Optimal decision threshold: {meta['optimal_threshold']:.3f}")
print(f"Top-5% precision          : {meta['top5pct_precision']*100:.1f}%")
print(f"Number of features        : {len(meta['feature_names'])}")
