"""
KKBox Customer Churn ETL Pipeline
Builds master_churn_dataset.parquet from raw CSVs.

Memory strategy for the 28 GB user_logs file:
  Pass 1 - Stream CSV -> Parquet (no GROUP BY, ~50 MB peak RAM).
  Pass 2 - GROUP BY from Parquet (~6-8 GB compressed, column-pruned reads).
"""

import os
import sys
import duckdb

sys.stdout.reconfigure(line_buffering=True)

BASE     = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(BASE, "duckdb_temp")
LOGS_PQ  = os.path.join(TEMP_DIR, "user_logs_combined.parquet")

os.makedirs("processed_data", exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

con = duckdb.connect("churn_etl.db")

# DuckDB 1.x uses SET, not PRAGMA
con.execute("SET memory_limit='8GB';")
con.execute("SET preserve_insertion_order=false;")
con.execute(f"SET temp_directory='{TEMP_DIR}';")
con.execute("SET threads=4;")

print("Connected to churn_etl.db", flush=True)

# Pass 1: stream CSV -> Parquet. read_csv_auto + COPY pipelines row-groups
# (~50 MB each), so no hash table and no spill needed.
print("Step 1/4 - Streaming user_logs*.csv -> Parquet ...", flush=True)

con.execute(f"""
COPY (
    SELECT msno, num_25, num_50, num_75, num_985, num_100, num_unq,
           total_secs, date
    FROM read_csv_auto('raw_data/user_logs*.csv')
)
TO '{LOGS_PQ}'
(FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 122880);
""")

pq_gb = os.path.getsize(LOGS_PQ) / 1e9
print(f"  Parquet written: {pq_gb:.1f} GB (compressed from ~29 GB CSV)", flush=True)

# Pass 2: aggregate from Parquet.
# user_logs has one row per (msno, date), so COUNT(*) == COUNT(DISTINCT date)
# and avoids the ~1-2 GB per-user hash sets that DISTINCT would need.
print("Step 2/4 - Building user_logs_agg from Parquet ...", flush=True)

con.execute("SET threads=1;")

con.execute(f"""
CREATE OR REPLACE TABLE user_logs_agg AS
SELECT
    msno,
    SUM(num_25)                                                      AS songs_skipped_early,
    SUM(num_100)                                                      AS songs_completed,
    SUM(num_unq)                                                      AS unique_songs_played,
    SUM(total_secs) / 60.0                                            AS total_minutes_played,
    COUNT(*)                                                          AS active_days,

    -- KKBox completion buckets: num_25=0-25%, num_50=25-50%, num_75=50-75%,
    -- num_985=75-98.5%, num_100=98.5-100%. Weighted avg by bucket midpoint.
    CASE
        WHEN SUM(num_25+num_50+num_75+num_985+num_100) = 0 THEN NULL
        ELSE SUM(0.125*num_25 + 0.375*num_50 + 0.625*num_75
                 + 0.8675*num_985 + 1.0*num_100)
             / SUM(num_25+num_50+num_75+num_985+num_100)
    END                                                               AS avg_completion_pct,

    CASE
        WHEN SUM(num_25+num_100) = 0 THEN NULL
        ELSE SUM(num_100)::DOUBLE / SUM(num_25+num_100)
    END                                                               AS completion_ratio

FROM read_parquet('{LOGS_PQ}')
GROUP BY msno;
""")

os.remove(LOGS_PQ)
print(f"  user_logs_agg: {con.execute('SELECT COUNT(*) FROM user_logs_agg').fetchone()[0]:,} rows", flush=True)

print("Step 3/4 - Building transactions_agg ...", flush=True)

con.execute("SET threads=4;")

con.execute("""
CREATE OR REPLACE TABLE transactions_agg AS
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY msno
               ORDER BY transaction_date DESC
           ) AS rn
    FROM read_csv_auto('raw_data/transactions*.csv')
)
SELECT
    msno,
    SUM(actual_amount_paid)                                          AS total_amount_paid,
    SUM(is_cancel)                                                   AS cancellation_count,
    COUNT(*)                                                         AS transaction_count,
    MAX(CASE WHEN rn = 1 THEN is_auto_renew END)                     AS is_auto_renew,
    MODE(payment_plan_days)                                          AS typical_plan_days,
    AVG(plan_list_price)                                             AS avg_list_price,
    CASE
        WHEN AVG(plan_list_price) = 0 THEN NULL
        ELSE 1.0 - AVG(actual_amount_paid) / AVG(plan_list_price)
    END                                                              AS avg_discount_ratio,
    MAX(membership_expire_date)                                      AS latest_expire_date
FROM ranked
GROUP BY msno;
""")
print(f"  transactions_agg: {con.execute('SELECT COUNT(*) FROM transactions_agg').fetchone()[0]:,} rows", flush=True)

OUTPUT = "processed_data/master_churn_dataset.parquet"
print(f"Step 4/4 - Master join -> {OUTPUT} ...", flush=True)

con.execute(f"""
COPY (
    SELECT
        t.msno,
        t.is_churn,

        m.city,
        CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE NULL END    AS age,
        m.gender,
        m.registered_via,
        m.registration_init_time,

        -- Both dates stored as YYYYMMDD integers
        DATEDIFF('day',
            STRPTIME(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d'),
            STRPTIME(CAST(tx.latest_expire_date     AS VARCHAR), '%Y%m%d')
        )                                                            AS tenure_days,

        tx.total_amount_paid,
        tx.cancellation_count,
        tx.transaction_count,
        tx.is_auto_renew,
        tx.typical_plan_days,
        tx.avg_list_price,
        tx.avg_discount_ratio,

        ul.songs_skipped_early,
        ul.songs_completed,
        ul.unique_songs_played,
        ul.total_minutes_played,
        ul.active_days,
        ul.avg_completion_pct,
        ul.completion_ratio

    FROM read_csv_auto('raw_data/train_v2.csv')         AS t
    LEFT JOIN read_csv_auto('raw_data/members_v3.csv')  AS m  ON t.msno = m.msno
    LEFT JOIN transactions_agg                          AS tx ON t.msno = tx.msno
    LEFT JOIN user_logs_agg                             AS ul ON t.msno = ul.msno
)
TO '{OUTPUT}' (FORMAT PARQUET, COMPRESSION SNAPPY);
""")

r = con.execute(f"""
SELECT
    COUNT(*)                       AS total_rows,
    COUNT(DISTINCT msno)           AS unique_users,
    SUM(is_churn)::BIGINT          AS churn_count,
    ROUND(AVG(is_churn)*100, 2)   AS churn_rate_pct
FROM read_parquet('{OUTPUT}');
""").fetchone()

print("\n--- Export summary ---", flush=True)
print(f"  Total rows  : {r[0]:,}", flush=True)
print(f"  Unique users: {r[1]:,}", flush=True)
print(f"  Churned     : {r[2]:,}", flush=True)
print(f"  Churn rate  : {r[3]}%", flush=True)
print(f"\nDone. Output -> {OUTPUT}", flush=True)

con.close()
