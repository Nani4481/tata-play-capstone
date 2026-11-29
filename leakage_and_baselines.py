import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import build_feature_frame

DB_PATH = os.path.join("data", "tataplay.db")
NUM_COLS = [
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
]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]


def make_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def main():
    df = build_feature_frame(DB_PATH)
    subs_clean = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
    df = df.merge(
        subs_clean[["subscriber_id", "closure_request_logged", "next_cycle_recharge_inr"]],
        on="subscriber_id",
        how="left",
    )

    y = df["churned"].astype(int)
    print(f"Class balance: {int(y.sum())} of {len(y)} ({y.mean() * 100:.2f}%)")
    print(f"Missing recency_days (999 sentinel): {int((df['recency_days'] == 999).sum())} subscribers")

    df["recency_days"] = df["recency_days"].replace(999, np.nan)

    X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    print(
        f"Splits: train={len(X_train)} ({int(y_train.sum())}), "
        f"val={len(X_val)} ({int(y_val.sum())}), test={len(X_test)} ({int(y_test.sum())})"
    )

    leaky_prep = make_preprocessor(NUM_COLS + ["next_cycle_recharge_inr"], CAT_COLS + ["closure_request_logged"])
    leaky_rf = Pipeline([("prep", leaky_prep), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    leaky_rf.fit(X_train[NUM_COLS + CAT_COLS + ["closure_request_logged", "next_cycle_recharge_inr"]], y_train)
    leaky_preds = leaky_rf.predict(X_val[NUM_COLS + CAT_COLS + ["closure_request_logged", "next_cycle_recharge_inr"]])
    print(f"With leakage -> val accuracy={accuracy_score(y_val, leaky_preds):.3f}, val F1={f1_score(y_val, leaky_preds):.3f}")

    clean_prep = make_preprocessor(NUM_COLS, CAT_COLS)
    clean_rf = Pipeline([("prep", clean_prep), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    clean_rf.fit(X_train[NUM_COLS + CAT_COLS], y_train)
    clean_preds = clean_rf.predict(X_val[NUM_COLS + CAT_COLS])
    print(f"Without leakage -> val accuracy={accuracy_score(y_val, clean_preds):.3f}, val F1={f1_score(y_val, clean_preds):.3f}")

    prep = make_preprocessor(NUM_COLS, CAT_COLS)
    X_tr_t = prep.fit_transform(X_train[NUM_COLS + CAT_COLS])
    X_va_t = prep.transform(X_val[NUM_COLS + CAT_COLS])
    assert not np.isnan(X_tr_t).any() and not np.isnan(X_va_t).any()
    learned_age = prep.named_transformers_["num"].named_steps["imp"].statistics_[NUM_COLS.index("age")]
    learned_tenure = prep.named_transformers_["num"].named_steps["sc"].mean_[NUM_COLS.index("tenure_months")]
    print(
        f"Preprocessed columns={X_tr_t.shape[1]}, learned median age={learned_age:.1f}, "
        f"scaler mean tenure={learned_tenure:.2f} vs full-data mean={df['tenure_months'].mean():.2f}"
    )

    maj_preds = np.zeros(len(y_val), dtype=int)
    print(f"Majority baseline -> val accuracy={accuracy_score(y_val, maj_preds):.3f}, val F1={f1_score(y_val, maj_preds):.3f}")

    lr_pipe = Pipeline([("prep", make_preprocessor(NUM_COLS, CAT_COLS)), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    lr_pipe.fit(X_train[NUM_COLS + CAT_COLS], y_train)
    lr_val = lr_pipe.predict(X_val[NUM_COLS + CAT_COLS])
    print(
        f"Default LR -> acc={accuracy_score(y_val, lr_val):.3f}, prec={precision_score(y_val, lr_val):.3f}, "
        f"rec={recall_score(y_val, lr_val):.3f}, F1={f1_score(y_val, lr_val):.3f}"
    )

    dt_full = Pipeline([("prep", make_preprocessor(NUM_COLS, CAT_COLS)), ("model", DecisionTreeClassifier(random_state=42))])
    dt_full.fit(X_train[NUM_COLS + CAT_COLS], y_train)
    print(
        f"Unrestricted DT -> train acc={accuracy_score(y_train, dt_full.predict(X_train[NUM_COLS + CAT_COLS])):.3f}, "
        f"val F1={f1_score(y_val, dt_full.predict(X_val[NUM_COLS + CAT_COLS])):.3f}"
    )

    rf_def = Pipeline([("prep", make_preprocessor(NUM_COLS, CAT_COLS)), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf_def.fit(X_train[NUM_COLS + CAT_COLS], y_train)
    print(
        f"Default RF -> train acc={accuracy_score(y_train, rf_def.predict(X_train[NUM_COLS + CAT_COLS])):.3f}, "
        f"val F1={f1_score(y_val, rf_def.predict(X_val[NUM_COLS + CAT_COLS])):.3f}"
    )

    print("\nDecision Tree depth sweep (1..10):")
    for depth in range(1, 11):
        dt = Pipeline([("prep", make_preprocessor(NUM_COLS, CAT_COLS)), ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
        dt.fit(X_train[NUM_COLS + CAT_COLS], y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train[NUM_COLS + CAT_COLS]))
        va_f1 = f1_score(y_val, dt.predict(X_val[NUM_COLS + CAT_COLS]))
        print(f"depth={depth}: train_acc={tr_acc:.3f}, val_F1={va_f1:.3f}")


if __name__ == "__main__":
    main()