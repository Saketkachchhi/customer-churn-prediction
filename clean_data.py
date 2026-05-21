"""
Data Cleaning
Fixes data quality issues and writes two output files:
  master_churn_dataset.parquet  - full dataset with msno (for ROI Simulator)
  model_ready_dataset.parquet   - XGBoost-ready (no msno, gender encoded)
"""

import pandas as pd
import numpy as np

print("Loading master_churn_dataset.parquet ...", flush=True)
df = pd.read_parquet("processed_data/master_churn_dataset.parquet")
print(f"  Shape: {df.shape}", flush=True)

# Clip negative playtime - these are recording errors in the raw logs
neg_mask = df["total_minutes_played"] < 0
print(f"\nFix 1 - Clipping {neg_mask.sum():,} negative total_minutes_played to 0", flush=True)
df["total_minutes_played"] = df["total_minutes_played"].clip(lower=0)

# Users absent from user_logs were genuinely inactive, not unknown
# Leaving them as NaN would be semantically wrong
engagement_cols = [
    "songs_skipped_early", "songs_completed", "unique_songs_played",
    "total_minutes_played", "active_days", "avg_completion_pct",
    "completion_ratio",
]
before = df[engagement_cols].isnull().sum().sum()
df[engagement_cols] = df[engagement_cols].fillna(0)
after  = df[engagement_cols].isnull().sum().sum()
print(f"Fix 2 - Filled {before - after:,} engagement NaNs with 0", flush=True)

# 451 rows where list_price was 0 in all transactions (ratio is undefined)
before = df["avg_discount_ratio"].isnull().sum()
df["avg_discount_ratio"] = df["avg_discount_ratio"].fillna(0)
print(f"Fix 3 - Filled {before:,} avg_discount_ratio NaNs with 0", flush=True)

# Encode gender; demographic NaNs (age, city, gender) stay NaN for XGBoost
before = df["gender"].isnull().sum()
df["gender"] = df["gender"].map({"male": 1, "female": 0})
print(f"Fix 4 - Encoded gender (male=1, female=0). {before:,} NaNs preserved.", flush=True)

out_master = "processed_data/master_churn_dataset.parquet"
df.to_parquet(out_master, index=False, compression="snappy")
print(f"\nSaved master  -> {out_master}", flush=True)

out_model = "processed_data/model_ready_dataset.parquet"
df.drop(columns=["msno"]).to_parquet(out_model, index=False, compression="snappy")
print(f"Saved model-ready -> {out_model}", flush=True)

print("\n--- Post-cleaning check ---", flush=True)
model_df = pd.read_parquet(out_model)

remaining_nulls = model_df.isnull().sum()
remaining_nulls = remaining_nulls[remaining_nulls > 0]
print("\nRemaining NaNs (XGBoost handles natively):")
print(remaining_nulls.to_string())

obj_cols = model_df.select_dtypes(include=["object", "str"]).columns.tolist()
if obj_cols:
    print(f"\nWARNING: Still has string columns: {obj_cols}")
else:
    print("\nSUCCESS: No string columns - model_ready_dataset.parquet is XGBoost-ready.")

print(f"\nFinal shape : {model_df.shape}")
print(f"Churn rate  : {model_df['is_churn'].mean()*100:.2f}%")
