"""
ROI Simulator - Customer Churn Retention Campaign
Scores the test set, targets the top 5% highest-risk users, and computes campaign ROI.
"""

import json
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

print("--- 1. Initializing ROI Simulator ---")

df    = pd.read_parquet("processed_data/master_churn_dataset.parquet")
meta  = json.loads(open("processed_data/model_meta.json").read())

model = xgb.XGBClassifier()
model.load_model("processed_data/churn_xgboost_model.json")

OPTIMAL_THR   = meta["optimal_threshold"]
FEATURE_NAMES = meta["feature_names"]

print(f"   Loaded {len(df):,} users  |  Model threshold: {OPTIMAL_THR:.3f}")

print("\n--- 2. Applying Feature Engineering ---")

# Must match train_xgboost.py exactly - same features, same order
df["songs_per_active_day"]   = df["unique_songs_played"]  / (df["active_days"] + 1)
df["minutes_per_active_day"] = df["total_minutes_played"] / (df["active_days"] + 1)
df["cancel_ratio"]           = df["cancellation_count"]   / (df["transaction_count"] + 1)
df["revenue_per_month"]      = df["total_amount_paid"]    / (df["tenure_days"] / 30.0 + 1)
df["engagement_score"]       = df["completion_ratio"]     * df["active_days"]
df["tenure_x_cancel"]        = df["tenure_days"]          * df["cancel_ratio"]

print(f"   Features ready: {len(FEATURE_NAMES)} columns")

print("\n--- 3. Scoring the Customer Base ---")

X = df[FEATURE_NAMES]
y = df["is_churn"]

# Same split as training so the test users were never seen during model fitting
X_temp, X_test, y_temp, y_test, df_temp, df_test = train_test_split(
    X, y, df, test_size=0.15, random_state=42, stratify=y
)

churn_prob = model.predict_proba(X_test)[:, 1]

roi_df = df_test[["msno", "is_churn", "total_amount_paid"]].copy()
roi_df["churn_probability"] = churn_prob
roi_df["churn_predicted"]   = (churn_prob >= OPTIMAL_THR).astype(int)

# total_amount_paid is cumulative lifetime spend; divide by tenure years to get ARR
roi_df["tenure_years"] = df_test["tenure_days"].clip(lower=365) / 365.0
roi_df["ARR"]          = roi_df["total_amount_paid"] / roi_df["tenure_years"]

print("\n--- 4. Executing the Targeting Strategy ---")

roi_df   = roi_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
cutoff   = int(len(roi_df) * 0.05)
cohort   = roi_df.head(cutoff)

actual_churners_in_cohort = cohort["is_churn"].sum()
cohort_precision          = actual_churners_in_cohort / len(cohort)
total_arr_at_risk         = cohort["ARR"].sum()

print(f"   Test-set users       : {len(roi_df):,}")
print(f"   Top 5% targeted      : {len(cohort):,} users")
print(f"   Actual churners      : {actual_churners_in_cohort:,}  "
      f"(precision = {cohort_precision*100:.1f}%)")
print(f"   Total ARR at risk    : ${total_arr_at_risk:,.0f}")

print("\n--- 5. Calculating Campaign ROI ---")

campaign_cost = 10_000
cost_per_user = campaign_cost / len(cohort)

retention_rate    = 0.35
users_saved       = int(actual_churners_in_cohort * retention_rate)
avg_arr_per_user  = cohort.loc[cohort["is_churn"] == 1, "ARR"].mean()
arr_saved         = users_saved * avg_arr_per_user
roi               = arr_saved / campaign_cost

print(f"   Campaign budget      : ${campaign_cost:,.0f}  (${cost_per_user:.2f}/user)")
print(f"   Assumed retention    : {retention_rate*100:.0f}% of identified churners")
print(f"   Estimated users saved: {users_saved:,}")
print(f"   Avg ARR per churner  : ${avg_arr_per_user:,.0f}")
print(f"   Projected ARR saved  : ${arr_saved:,.0f}")
print(f"   Return on Investment : {roi:.1f}x")

output_path = "processed_data/top_atrisk_customers.csv"
cohort[["msno", "churn_probability", "ARR", "is_churn"]].to_csv(output_path, index=False)

print(f"\n--- Summary ---")
print(f"   ROC-AUC (test)       : {meta['test_auc']:.4f}")
print(f"   Cohort precision     : {cohort_precision*100:.1f}%  (top 5%)")
print(f"   ARR at risk          : ${total_arr_at_risk:,.0f}")
print(f"   Projected ARR saved  : ${arr_saved:,.0f}")
print(f"   Campaign ROI         : {roi:.1f}x")
print(f"\n   Exported {len(cohort):,} at-risk customers -> {output_path}")
print("   ROI Simulator complete.")
