import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

KM_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CORR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
REG_COLS = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def main():
    os.makedirs("outputs", exist_ok=True)
    subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join("outputs", "test_scores.csv"))

    km_scaler = StandardScaler()
    X_km = km_scaler.fit_transform(subs[KM_COLS])

    print("1. K-means sweep (K=2..8):")
    for k in range(2, 9):
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km_tmp.fit_predict(X_km)
        sil = silhouette_score(X_km, labels)
        print(f"K={k}: inertia={km_tmp.inertia_:.1f}, silhouette={sil:.3f}")

    chosen_k = 4
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=42).fit(X_km)
    subs["segment_id"] = km.labels_

    summary = subs.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )

    premium_id = int(summary["mean_recharge"].idxmax())
    at_risk_id = int(summary["churn_rate"].idxmax())
    remaining = [int(i) for i in summary.index if int(i) not in (premium_id, at_risk_id)]
    remaining_sorted = sorted(remaining, key=lambda i: summary.loc[i, "mean_recharge"], reverse=True)

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining_sorted[0]: "Loyal Value",
        remaining_sorted[1]: "Light Tenure",
    }
    action_map = {
        "Premium": "Offer VIP priority support and exclusive sports/4K add-on previews",
        "At-Risk": "Trigger early onboarding check-in and auto-renew setup incentive",
        "Loyal Value": "Offer multi-month renewal discount to lock in retention",
        "Light Tenure": "Recommend tailored regional or entertainment mini-packs to boost viewing",
    }

    subs["segment_name"] = subs["segment_id"].map(name_map)
    profile = subs.groupby(["segment_id", "segment_name"]).agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    ).reset_index()
    profile["recommended_action"] = profile["segment_name"].map(action_map)
    print("\n2. Chosen K=4 segment profile:")
    print(profile.round(3).to_string(index=False))

    new_sub = pd.DataFrame([[4.0, 15.0, 520.0]], columns=KM_COLS)
    new_scaled = km_scaler.transform(new_sub)
    dists = np.linalg.norm(km.cluster_centers_ - new_scaled, axis=1)
    hand_id = int(np.argmin(dists))
    pred_id = int(km.predict(new_scaled)[0])
    assert hand_id == pred_id
    print(
        f"\nNew subscriber (4, 15, 520) -> distances={np.round(dists, 4)}, "
        f"hand={name_map[hand_id]} (id={hand_id}), predict={name_map[pred_id]} (id={pred_id})"
    )

    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(
        os.path.join("outputs", "segments.csv"), index=False
    )

    print("\n3a. Correlation matrix:")
    corr = subs[CORR_COLS].corr()
    print(corr.round(3).to_string())
    high_pairs = []
    for i in range(len(CORR_COLS)):
        for j in range(i + 1, len(CORR_COLS)):
            val = corr.iloc[i, j]
            if abs(val) > 0.9:
                high_pairs.append((CORR_COLS[i], CORR_COLS[j], round(float(val), 3)))
    print("Pairs with |corr| > 0.9:", high_pairs)

    active = subs[subs["churned"] == 0].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        active[REG_COLS], active["next_cycle_recharge_inr"], test_size=0.2, random_state=42
    )
    print(f"\n3b. Spend model split -> train={len(X_train)}, test={len(X_test)}")

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    ols_cv = float(np.mean(cross_val_score(ols_pipe, X_train, y_train, cv=5, scoring="r2")))
    ols_pipe.fit(X_train, y_train)

    ridge_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    ).fit(X_train, y_train)

    lasso_cv = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
        {"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
    ).fit(X_train, y_train)

    models = [
        ("LinearRegression", None, ols_cv, ols_pipe),
        ("Ridge", ridge_cv.best_params_["model__alpha"], float(ridge_cv.best_score_), ridge_cv.best_estimator_),
        ("Lasso", lasso_cv.best_params_["model__alpha"], float(lasso_cv.best_score_), lasso_cv.best_estimator_),
    ]

    for name, alpha, cv_r2, est in models:
        preds = est.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        print(f"{name}: best_alpha={alpha}, cv_R2={cv_r2:.4f}, test_R2={r2:.4f}, MAE={mae:.2f}, RMSE={rmse:.2f}")

    lasso_coefs = lasso_cv.best_estimator_.named_steps["model"].coef_
    zeroed = [col for col, coef in zip(REG_COLS, lasso_coefs) if coef == 0]
    print("3c. Lasso zero coefficients:", zeroed)

    hours_idx = REG_COLS.index("hours_watched_per_week")
    ols_coefs, ridge_coefs = [], []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]
        p_ols = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
        p_rid = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)
        ols_coefs.append(float(p_ols.named_steps["model"].coef_[hours_idx]))
        ridge_coefs.append(float(p_rid.named_steps["model"].coef_[hours_idx]))

    print(
        f"3d. Stability (ddof=0) -> LinearRegression std={np.std(ols_coefs, ddof=0):.3f}, "
        f"Ridge(alpha=30) std={np.std(ridge_coefs, ddof=0):.3f}"
    )

    prob_col = "churn_prob" if "churn_prob" in test_scores.columns else "churn_probability"
    true_col = "y_true" if "y_true" in test_scores.columns else "churned"

    test_merged = test_scores[["subscriber_id", prob_col, true_col]].merge(
        subs[["subscriber_id", "segment_name"] + REG_COLS],
        on="subscriber_id",
        how="left",
    )
    best_ridge = ridge_cv.best_estimator_
    pred_next = best_ridge.predict(test_merged[REG_COLS])

    priority = pd.DataFrame({
        "subscriber_id": test_merged["subscriber_id"],
        "churn_probability": np.round(test_merged[prob_col], 6),
        "predicted_next_recharge_inr": np.round(pred_next, 2),
        "revenue_at_risk_inr": np.round(test_merged[prob_col] * pred_next, 2),
        "segment_name": test_merged["segment_name"],
        "churned": test_merged[true_col].astype(int),
    }).sort_values("revenue_at_risk_inr", ascending=False)

    top15 = priority.head(15)
    top15.to_csv(os.path.join("outputs", "retention_priority.csv"), index=False)
    print(
        f"\n4. Top 15 revenue at risk -> total=INR {top15['revenue_at_risk_inr'].sum():,.2f}, "
        f"churned={int(top15['churned'].sum())} of 15"
    )


if __name__ == "__main__":
    main()