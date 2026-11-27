import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")


def main():
    """Run Q1-Q4 from sql/queries.sql against data/tataplay.db and verify Q1 via pandas groupby."""
    with open(SQL_PATH, "r", encoding="utf-8") as f:
        raw_sql = f.read()

    statements = [stmt.strip() for stmt in raw_sql.split(";") if stmt.strip()]
    with sqlite3.connect(DB_PATH) as conn:
        q1_df = pd.read_sql_query(statements[0], conn)
        q2_df = pd.read_sql_query(statements[1], conn)
        q3_df = pd.read_sql_query(statements[2], conn)
        q4_df = pd.read_sql_query(statements[3], conn)

        subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
        rech = pd.read_sql_query("SELECT * FROM recharges", conn)
        plans = pd.read_sql_query("SELECT * FROM plans", conn)

    print("=== Q1: Revenue by Plan ===")
    print(q1_df.to_string(index=False))

    succ = rech[rech["status"] == "success"].merge(subs, on="subscriber_id", how="inner").merge(plans, on="plan_id", how="inner")
    pd_q1 = (
        succ.groupby("plan_name", as_index=False)
        .agg(
            total_revenue=("amount_inr", "sum"),
            avg_recharge=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    pd_q1["avg_recharge"] = pd_q1["avg_recharge"].round(2)
    print("\n=== Q1 Pandas Groupby Check ===")
    print(pd_q1.to_string(index=False))

    print(f"\n=== Q2: Never Recharged === total={len(q2_df)}, tenure_0={int((q2_df['tenure_months'] == 0).sum())}")

    rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    rownum1_counts = q3_df[q3_df["row_num"] == 1].groupby("city")["subscriber_id"].count().to_dict()
    print("\n=== Q3: RANK()=1 counts per city ===", rank1_counts)
    print("=== Q3: ROW_NUMBER()=1 counts per city ===", rownum1_counts)
    print("\n=== Q3: Kolkata First 4 Rows ===")
    print(q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n=== Q4: Running Total for TP00010 ===")
    print(q4_df.to_string(index=False))


if __name__ == "__main__":
    main()