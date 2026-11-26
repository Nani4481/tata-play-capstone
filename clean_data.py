import os
import sqlite3
import numpy as np
import pandas as pd

CITY_MAP = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}

AUTO_RENEW_MAP = {
    "y": "Yes",
    "yes": "Yes",
    "true": "Yes",
    "1": "Yes",
    "n": "No",
    "no": "No",
    "false": "No",
    "0": "No",
}


def resolve_raw_path(filename):
    """Locate raw CSV files in data/raw or current directory."""
    for folder in [os.path.join("data", "raw"), "."]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Missing raw file: {filename}")


def audit_table(df, name):
    """Print row/column shape, dtypes, and missing counts/percentages."""
    print(f"=== {name} AUDIT ===")
    print("Shape:", df.shape)
    print("Dtypes:\n", df.dtypes.to_string())
    for col in df.columns:
        s = df[col]
        if s.dtype == object:
            miss = int((s.isna() | (s.astype(str).str.strip() == "")).sum())
        else:
            miss = int(s.isna().sum())
        pct = miss / len(df) * 100.0
        print(f"  {col}: missing={miss} ({pct:.2f}%)")


def main():
    """Audit raw tables, clean subscribers and recharges without imputation, and write clean CSVs and SQLite DB."""
    subs_raw = pd.read_csv(resolve_raw_path("subscribers.csv"), keep_default_na=False)
    rech_raw = pd.read_csv(resolve_raw_path("recharges.csv"), keep_default_na=False)
    plans_df = pd.read_csv(resolve_raw_path("plans.csv"), keep_default_na=False)

    audit_table(subs_raw, "subscribers_raw")
    audit_table(rech_raw, "recharges_raw")

    dup_subs = int(subs_raw.duplicated().sum())
    blank_age = int((subs_raw["age"].astype(str).str.strip() == "").sum())
    age_num_raw = pd.to_numeric(subs_raw["age"].replace("", np.nan), errors="coerce")
    out_of_range_age = int(((age_num_raw < 10) | (age_num_raw > 100)).sum())
    blank_pm = int((subs_raw["payment_mode"].astype(str).str.strip() == "").sum())
    raw_city_spellings = int(subs_raw["city"].astype(str).str.strip().str.lower().nunique())
    raw_ar_spellings = int(subs_raw["auto_renew"].astype(str).str.strip().str.lower().nunique())
    blank_next_rech = int((subs_raw["next_cycle_recharge_inr"].astype(str).str.strip() == "").sum())

    print(
        f"Raw subscribers metrics: rows={len(subs_raw)}, exact_dups={dup_subs}, "
        f"distinct_ids={subs_raw['subscriber_id'].nunique()}, blank_age={blank_age}, "
        f"age_outside_10_100={out_of_range_age}, blank_payment_mode={blank_pm}, "
        f"raw_cities={raw_city_spellings}, raw_auto_renew={raw_ar_spellings}, "
        f"blank_next_cycle_recharge_inr={blank_next_rech}"
    )

    dup_rech = int(rech_raw.duplicated().sum())
    non_plain_amt = int(pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum())
    raw_status_spellings = int(rech_raw["status"].astype(str).str.strip().str.lower().nunique())
    valid_ids_raw = set(subs_raw["subscriber_id"].drop_duplicates())
    unknown_sub_rows = int((~rech_raw["subscriber_id"].isin(valid_ids_raw)).sum())

    print(
        f"Raw recharges metrics: rows={len(rech_raw)}, exact_dups={dup_rech}, "
        f"distinct_recharge_ids={rech_raw['recharge_id'].nunique()}, non_plain_amount={non_plain_amt}, "
        f"raw_status={raw_status_spellings}, unknown_subscriber_rows={unknown_sub_rows}"
    )

    subs = subs_raw.drop_duplicates().copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)

    age_clean = pd.to_numeric(subs["age"].replace("", np.nan), errors="coerce")
    subs["age"] = age_clean.where((age_clean >= 10) & (age_clean <= 100), np.nan)
    subs["payment_mode"] = subs["payment_mode"].replace("", np.nan)
    subs["next_cycle_recharge_inr"] = pd.to_numeric(
        subs["next_cycle_recharge_inr"].replace("", np.nan), errors="coerce"
    )

    for col in [
        "tenure_months",
        "add_on_count",
        "monthly_recharge_inr",
        "channels_watched",
        "support_calls_90d",
        "churned",
    ]:
        subs[col] = pd.to_numeric(subs[col]).astype(int)

    for col in ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week"]:
        subs[col] = pd.to_numeric(subs[col]).astype(float)

    print("Clean city counts:", subs["city"].value_counts().to_dict())
    print("Clean auto_renew counts:", subs["auto_renew"].value_counts().to_dict())
    print(
        f"Clean remaining missing: age={int(subs['age'].isna().sum())}, "
        f"payment_mode={int(subs['payment_mode'].isna().sum())}"
    )
    print(
        f"Clean churned: {int(subs['churned'].sum())} of {len(subs)} "
        f"({subs['churned'].mean() * 100:.2f}%)"
    )

    sub_monthly_map = dict(zip(subs["subscriber_id"], subs["monthly_recharge_inr"]))
    valid_subs_set = set(subs["subscriber_id"])

    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(valid_subs_set)].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    parsed_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    rebuilt_mask = parsed_amt.isna()
    rebuilt_count = int(rebuilt_mask.sum())
    fallback_amt = rech["subscriber_id"].map(sub_monthly_map).astype(float)
    rech["amount_inr"] = parsed_amt.fillna(fallback_amt)

    print(f"Clean recharges rows: {len(rech)}, rebuilt_amounts={rebuilt_count}")
    print("Clean status counts:", rech["status"].value_counts().to_dict())
    succ_total = float(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"Total successful recharge amount: INR {succ_total:,.0f}")

    os.makedirs(os.path.join("data", "clean"), exist_ok=True)
    subs.to_csv(os.path.join("data", "clean", "subscribers.csv"), index=False)
    rech.to_csv(os.path.join("data", "clean", "recharges.csv"), index=False)
    plans_df.to_csv(os.path.join("data", "clean", "plans.csv"), index=False)

    db_path = os.path.join("data", "tataplay.db")
    with sqlite3.connect(db_path) as conn:
        subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)


if __name__ == "__main__":
    main()