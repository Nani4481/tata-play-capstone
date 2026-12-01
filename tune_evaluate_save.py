import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])


def eval_threshold(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = int(1200 * fn + 300 * fp)
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    return tn, fp, fn, tp, cost, prec, rec, f1


def best_val_threshold(pipe, X_val, y_val):
    probs = pipe.predict_proba(X_val)[:, 1]
    rows = []
    for t in THRESHOLDS:
        tn, fp, fn, tp, cost, prec, rec, f1 = eval_threshold(y_val, probs, float(t))
        rows.append((float(t), cost, f1))
    res = pd.DataFrame(rows, columns=["t", "cost", "f1"]).sort_values(["cost", "f1", "t"], ascending=[True, False, True])
    return float(res.iloc[0]["t"]), int(res.iloc[0]["cost"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = build_feature_frame(DB_PATH)
    df["recency_days"] = df["recency_days"].replace(999, np.nan)
    y = df["churned"].astype(int)

    X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)

    features = NUM_COLS + CAT_COLS
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train[features], y_train)

    rf_params = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    }
    rf_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("model", RandomForestClassifier(random_state=42))]),
        rf_params,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train[features], y_train)

    n_combos = len(rf_grid.cv_results_["params"])
    n_fits = n_combos * 5
    print(f"RF grid: {n_combos} combinations, {n_fits} fits")
    print(
        f"LR best: {lr_grid.best_params_} -> CV F1={lr_grid.best_score_:.3f} "
        f"(std={lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f})"
    )
    print(
        f"RF best: {rf_grid.best_params_} -> CV F1={rf_grid.best_score_:.3f} "
        f"(std={rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f})"
    )

    lr_best = lr_grid.best_estimator_
    rf_best = rf_grid.best_estimator_
    lr_t, lr_val_cost = best_val_threshold(lr_best, X_val[features], y_val)
    rf_t, rf_val_cost = best_val_threshold(rf_best, X_val[features], y_val)
    print(f"Val best -> RF t={rf_t:.2f} (INR {rf_val_cost:,}) | LR t={lr_t:.2f} (INR {lr_val_cost:,})")

    for label, pipe, t in [("RandomForest", rf_best, rf_t), ("LogisticRegression", lr_best, lr_t)]:
        probs = pipe.predict_proba(X_test[features])[:, 1]
        tn, fp, fn, tp, cost, prec, rec, f1 = eval_threshold(y_test, probs, t)
        print(
            f"Test {label} (t={t:.2f}): TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
            f"prec={prec:.3f}, rec={rec:.3f}, F1={f1:.3f}, cost=INR {cost:,}"
        )

    no_action_cost = int(1200 * y_test.sum())
    offer_all_cost = int(300 * (len(y_test) - y_test.sum()))
    print(f"Policies -> No action: INR {no_action_cost:,} (60% cap: INR {int(0.6 * no_action_cost):,}) | Offer all: INR {offer_all_cost:,}")

    feat_names = rf_best.named_steps["prep"].get_feature_names_out()
    rf_imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=feat_names).nlargest(5).round(4)
    print("\nTop 5 RF features:\n", rf_imp.to_string())

    lr_coefs = pd.Series(lr_best.named_steps["model"].coef_[0], index=feat_names)
    top_lr = lr_coefs.reindex(lr_coefs.abs().nlargest(6).index).round(4)
    print("\nTop 6 LR coefficients:\n", top_lr.to_string())

    if rf_val_cost <= lr_val_cost:
        selected_name, selected_pipe, selected_t = "random_forest", rf_best, rf_t
    else:
        selected_name, selected_pipe, selected_t = "logistic_regression", lr_best, lr_t

    model_path = os.path.join("outputs", "churn_model.joblib")
    joblib.dump(
        {"model_name": selected_name, "pipeline": selected_pipe, "threshold": selected_t, "feature_cols": features},
        model_path,
    )

    reloaded = joblib.load(model_path)
    orig_probs = selected_pipe.predict_proba(X_test[features])[:, 1]
    reload_probs = reloaded["pipeline"].predict_proba(X_test[features])[:, 1]
    assert np.array_equal((orig_probs >= selected_t).astype(int), (reload_probs >= reloaded["threshold"]).astype(int))
    print(f"\nSaved and verified {model_path} ({selected_name}, t={selected_t:.2f})")

    pd.DataFrame({
        "subscriber_id": X_test["subscriber_id"].values,
        "churn_probability": np.round(orig_probs, 6),
        "churned": y_test.values,
    }).to_csv(os.path.join("outputs", "test_scores.csv"), index=False)


if __name__ == "__main__":
    main()