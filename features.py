import sqlite3
import numpy as np
import pandas as pd

SNAP_DATE = "2026-03-31"
SIX_MONTHS_AGO = "2025-09-30"

FEATURE_COLS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]


def build_feature_frame(db_path, subscriber_ids=None):
    """Build the Part B feature DataFrame from SQLite as of 2026-03-31 with None converted to NaN."""
    where_clause = ""
    params = [SIX_MONTHS_AGO, SNAP_DATE, SIX_MONTHS_AGO, SNAP_DATE, SNAP_DATE, SNAP_DATE]
    if subscriber_ids is not None:
        placeholders = ",".join("?" for _ in subscriber_ids)
        where_clause = f"WHERE s.subscriber_id IN ({placeholders})"
        params.extend(list(subscriber_ids))

    query = f"""
    SELECT
        s.subscriber_id,
        s.city,
        s.plan_id,
        s.tenure_months,
        s.age,
        s.payment_mode,
        s.auto_renew,
        s.add_on_count,
        s.monthly_recharge_inr,
        s.hours_watched_per_week,
        s.hd_hours_per_week,
        s.sports_hours_per_week,
        s.channels_watched,
        s.support_calls_90d,
        s.churned,
        COALESCE(SUM(CASE
            WHEN LOWER(TRIM(r.status)) = 'success'
             AND date(r.recharge_date) >= date(?)
             AND date(r.recharge_date) <= date(?)
            THEN 1 ELSE 0 END), 0) AS n_success_6m,
        COALESCE(SUM(CASE
            WHEN LOWER(TRIM(r.status)) = 'failed'
             AND date(r.recharge_date) >= date(?)
             AND date(r.recharge_date) <= date(?)
            THEN 1 ELSE 0 END), 0) AS n_failed_6m,
        CAST(COALESCE(
            julianday(?) - julianday(MAX(CASE
                WHEN LOWER(TRIM(r.status)) = 'success'
                 AND date(r.recharge_date) <= date(?)
                THEN r.recharge_date END)),
            999
        ) AS INTEGER) AS recency_days
    FROM subscribers s
    LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
    {where_clause}
    GROUP BY s.subscriber_id
    """

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    df = df.where(pd.notna(df), np.nan)
    return df