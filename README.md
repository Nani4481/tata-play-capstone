# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a retention and support copilot for Tata Play using synthetic data for the window ending 2026-03-31, with churn measured in April 2026 and all amounts in INR.

We built it across four connected parts:
- **Part A** audits the raw CSV exports, cleans what can be fixed deterministically without filling missing values, saves clean CSVs and a SQLite database (`data/tataplay.db`), and runs four SQL queries (`sql/queries.sql`).
- **Part B** builds leakage-free churn models using retention costs (INR 1,200 for a missed churner vs. INR 300 for a needless offer) and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
- **Part C** segments subscribers with K-Means (`outputs/segments.csv`), compares Linear, Ridge, and Lasso regression on `next_cycle_recharge_inr` under collinearity, and ranks the top 15 test accounts by revenue at risk (`outputs/retention_priority.csv`).
- **Part D** wraps `mock_llm.py` in `llm_client.py` (with `LLM_MODE=live` support via environment variables and no hardcoded keys), builds LangChain chains for ticket classification and Pydantic extraction, evaluates a ChromaDB cosine retriever over policy files, and writes retention briefs in `copilot.py`.

## Reproduce

Run these commands in order from the repository root:

1. python -m venv .venv
2. .venv\Scripts\Activate.ps1
3. python -m pip install --upgrade pip
4. python -m pip install pandas numpy scikit-learn joblib pydantic requests chromadb langchain-core
5. python -m pip freeze > requirements.txt
6. python generate_data.py
7. python clean_data.py
8. python run_queries.py
9. python leakage_and_baselines.py
10. python tune_evaluate_save.py
11. python segments_and_revenue.py
12. python llm_client.py
13. python classify_tickets.py
14. python extract_tickets.py
15. python policy_rag.py
16. python copilot.py

## Part A

### Raw Audit

Before cleaning, `subscribers.csv` has shape `(2415, 17)` (`tenure_months`, `add_on_count`, `monthly_recharge_inr`, `channels_watched`, `support_calls_90d`, and `churned` are `int64`; `hours_watched_per_week`, `hd_hours_per_week`, and `sports_hours_per_week` are `float64`; the remaining columns are `object`). Blank counts are `age`: 99 (4.10%), `payment_mode`: 116 (4.80%), and `next_cycle_recharge_inr`: 516 (21.37%), with 0 (0.00%) blanks in the other 14 columns. Key raw checks: 2,415 rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id` values, 99 blank ages, 6 ages outside 10–100, 116 blank `payment_mode` entries, 22 raw city spellings (13 case-insensitive variants), 6 raw `auto_renew` spellings (4 case-insensitive variants), and 516 blank `next_cycle_recharge_inr` entries.

`recharges.csv` has shape `(13055, 6)` with all columns as `object` and 0 (0.00%) blank values: 13,055 rows, 60 exact duplicate rows, 12,995 distinct `recharge_id` values, 366 non-numeric `amount_inr` entries, 6 raw `status` spellings (3 case-insensitive variants), and 10 rows with a `subscriber_id` not present in `subscribers.csv`.

### Cleaning Rules (No Imputation in Part A)

Missing values are **not** filled in Part A so that imputation is learned strictly inside the Part B pipeline after splitting into train, validation, and test sets, preventing test rows from leaking into preprocessing.

- **Subscribers (2,415 -> 2,400 rows):** Removed 15 exact duplicate rows. Trimmed and lower-cased `city` into 7 cities: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, and Kolkata 156. Mapped `auto_renew` to `No` (1,355) and `Yes` (1,045). Set 6 out-of-range ages (outside 10–100) to missing, leaving 104 missing `age` and 114 missing `payment_mode` values. Churned count is 514 of 2,400 (21.42%).
- **Recharges (13,055 -> 12,985 rows):** Removed 60 exact duplicate rows and 10 orphan rows with unknown `subscriber_id`. Lower-cased `status` (`success`: 11,442, `failed`: 1,422, `pending`: 121). Converted `amount_inr` to numbers and rebuilt 364 text values (such as `"INR 498"`) from the subscriber's `monthly_recharge_inr`. Parsed `recharge_date` as a date. Total successful recharge amount is INR 6,457,573.

Saved `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and `data/clean/plans.csv` (copied as-is), and loaded all three tables into `data/tataplay.db` via `DataFrame.to_sql`.

### SQL Queries (`sql/queries.sql`)

- **Q1 — Revenue by plan (successful recharges only):**

| plan_name | total_revenue | avg_recharge | distinct_subscribers |
| --- | --- | --- | --- |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Checked against a `pandas` `groupby` on successful recharges and matched.

- **Q2 — Never successfully recharged:** 76 subscribers have no matching successful recharge (`r.recharge_id IS NULL` after `LEFT JOIN`), and 68 of them have `tenure_months = 0`. An `INNER JOIN` drops these 76 subscribers because they have no matching row on the recharge side of the join, whereas a `LEFT JOIN` keeps every subscriber and lets us spot missing recharge matches via `NULL`.
- **Q3 — City spend ranking:** Counts with `RANK() = 1` are Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, and Pune 4, while `ROW_NUMBER() = 1` is always 1 per city. First four rows in Kolkata: `TP00074` (6,876; ranks `1 / 1 / 1`), `TP00917` (6,876; `1 / 1 / 2`), `TP00143` (6,582; `3 / 2 / 3`), and `TP01355` (6,582; `3 / 2 / 4`). For "the top spender per city", `RANK()` is the right choice because it keeps tied #1 spenders, whereas `ROW_NUMBER()` arbitrarily picks just one row on ties and `DENSE_RANK()` skips numbering rules only for later ranks rather than identifying all tied #1s.
- **Q4 — Running total for `TP00010`:** Returns 5 successful recharge rows (`R000053`, `R000055`, `R000056`, `R000057`, `R000058` at INR 498 each), ending at running total INR 2,490.

## Part B

### Framing

| Question | Response |
| --- | --- |
| Decision driven | Whether to flag a subscriber for retention outreach ahead of April 2026 |
| Who acts and what they do | Retention desk contacts flagged subscribers with an eligible retention offer |
| Target column | `churned` (1 = cancelled in April 2026, 0 = did not; 514 of 2,400 = 21.42%) |
| Target type | Binary classification target (0 or 1) |
| Wrong-prediction cost | Missing a churner costs INR 1,200; offering to a non-churner costs INR 300 |

### Features, Split, and Leakage

Computed `n_success_6m`, `n_failed_6m`, and `recency_days` as of `2026-03-31` (76 subscribers have no prior successful recharge so `recency_days` is missing), using 12 numeric and 4 categorical features. Stratified splits (`random_state=42`, 20% test then 0.25 of remainder for validation) give **1,440 train** (308 churners), **480 validation** (103 churners), and **480 test** (103 churners). The training set fits preprocessing and models, the validation set tunes hyperparameters and picks the alert threshold, and the test set is held back for a single final evaluation.

`closure_request_logged` (categorical) and `next_cycle_recharge_inr` (numeric) are not available at prediction time and are excluded from modelling. In a diagnostic check with `RandomForestClassifier(n_estimators=100, random_state=42)` (leaving `next_cycle_recharge_inr` blanks for the pipeline's median imputer), adding those two columns gives validation accuracy **0.992** and churn F1 **0.981**, versus **0.827** accuracy and **0.411** F1 without them. We cannot ship the leaky model because closure requests and next-cycle recharge outcomes happen during or after the churn window rather than before outreach.

### Preprocessing, Baselines, and Depth Sweep

One `ColumnTransformer` (median + `StandardScaler` on numeric features; most-frequent + `OneHotEncoder(handle_unknown="ignore")` on categorical features) was fit on the training set only, giving **31** output columns with zero remaining missing values after transform. Learned training median `age` is **38.0**, and scaler mean `tenure_months` is **22.63** compared to **22.46** across all 2,400 rows because it was fit only on the training split.

Validation results:
- Majority baseline (always 0): accuracy **0.785**, churn F1 **0.000**.
- Default `LogisticRegression(max_iter=1000)`: accuracy **0.831**, precision **0.683**, recall **0.398**, churn F1 **0.503**.
- Unrestricted `DecisionTreeClassifier(random_state=42)`: train accuracy **1.000**, validation F1 **0.380**.
- Default `RandomForestClassifier(n_estimators=100, random_state=42)`: train accuracy **1.000**, validation F1 **0.411**.

Decision tree `max_depth` sweep (1 to 10):

| max_depth | Train Accuracy | Validation F1 |
| --- | --- | --- |
| 1 | 0.803 | 0.422 |
| 2 | 0.823 | 0.429 |
| 3 | 0.831 | 0.382 |
| 4 | 0.846 | 0.383 |
| 5 | 0.865 | 0.343 |
| 6 | 0.885 | 0.463 |
| 7 | 0.908 | 0.407 |
| 8 | 0.930 | 0.452 |
| 9 | 0.948 | 0.394 |
| 10 | 0.965 | 0.404 |

As depth grows, training accuracy climbs to 0.965 while validation F1 stays choppy and drops back to 0.404 at depth 10. Deep greedy splits fit narrow training noise instead of general churn patterns, hurting out-of-sample generalization.

### Tuning, Cost Threshold, Test Set, and Saved Artifacts

5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` `GridSearchCV(..., scoring="f1")` on the training set:
- Logistic regression (`C` in `{0.01, 0.1, 1, 10, 100}`): best `C=10`, mean CV F1 **0.504** (std **0.080**).
- Random forest (`45` combinations, `225` fits): best `max_depth=8`, `max_features=5`, `n_estimators=150`, mean CV F1 **0.418** (std **0.071**).

Random forest had slightly lower fold-to-fold std (0.071 vs. 0.080), while logistic regression had higher mean CV F1 (0.504 vs. 0.418); low fold variance matters because it indicates more predictable performance across monthly runs.

Sweeping validation thresholds from 0.10 to 0.90 by 0.05 (`1,200 * FN + 300 * FP`) picked threshold **0.25** for logistic regression (validation cost **INR 52,200**) and **0.20** for random forest (validation cost **INR 52,500**). Single-pass test results on the 480 test subscribers:
- **Logistic Regression (`t=0.25`):** TN=303, FP=74, FN=28, TP=75, precision **0.503**, recall **0.728**, F1 **0.595**, cost **INR 55,800**.
- **Random Forest (`t=0.20`):** TN=269, FP=108, FN=11, TP=92, precision **0.460**, recall **0.893**, F1 **0.607**, cost **INR 45,600**.
- **Baselines:** No action costs **INR 123,600** (60% cap = **INR 74,160**); offering to everyone costs **INR 113,100**.

Based on validation cost (INR 52,200 vs. INR 52,500), we selected **Logistic Regression at threshold 0.25** without using test results to choose. On the test set it stays well below the INR 74,160 cap (INR 55,800, ~45.1% of no-action cost) and clears recall >= 0.55 (0.728) and F1 >= 0.50 (0.595). It also gives retention agents clear, signed feature weights so flags are easy to explain during outreach.

Top 5 random forest importances:
1. `num__support_calls_90d` (0.1765) — repeat support calls in 90 days point to friction and higher churn risk.
2. `num__recency_days` (0.0928) — longer days since last successful recharge align with lapse risk.
3. `num__n_success_6m` (0.0825) — steady successful recharges over 6 months indicate active habit.
4. `num__tenure_months` (0.0801) — longer tenure generally means lower churn risk.
5. `num__n_failed_6m` (0.0658) — more failed recharges in 6 months raise churn risk.

Key logistic regression coefficient signs:
- `cat__auto_renew_Yes` (-1.1577) — auto-renew enabled lowers churn risk.
- `num__support_calls_90d` (+0.9234) — more recent support calls raise churn risk.
- `num__tenure_months` (-0.5540) — longer tenure lowers churn risk.

No imputer, scaler, encoder, or threshold search ever touched test rows (`train -> validation -> test`). Saved `outputs/churn_model.joblib` (verified reload gives identical test predictions) and `outputs/test_scores.csv` (480 rows: `subscriber_id`, `churn_probability`, `churned`).

## Part C

### K-Means Clustering

Standardized `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all 2,400 clean subscribers and ran `KMeans(n_clusters=K, n_init=10, random_state=42)` for `K` = 2 to 8:

| K | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

More clusters always reduce within-cluster sum of squares (inertia), so `K=8` has lower inertia than `K=2`. `K=2` gets the highest silhouette (0.420) by splitting high-usage/high-spend users from everyone else, while higher `K` breaks out distinct lifecycle and spend groups; neither metric alone picks `K`, so we chose `K=4` from `{3, 4, 5}` around the elbow (2813.0 -> 2193.9) with balanced business segments.

Cluster IDs (`0`–`3`) are unordered labels, not rankings. Segment profiles (`outputs/segments.csv`):

| segment_id | segment_name | size | mean_tenure | mean_hours | mean_recharge | churn_rate | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Light Tenure | 593 | 23.583 | 7.077 | 301.325 | 0.224 | Suggest regional or entertainment mini-packs to lift viewing |
| 1 | Loyal Value | 543 | 34.162 | 22.239 | 559.727 | 0.134 | Offer multi-month renewal discount to retain |
| 2 | Premium | 480 | 34.202 | 33.639 | 942.323 | 0.106 | Provide priority support and exclusive sports/4K previews |
| 3 | At-Risk | 784 | 6.316 | 14.851 | 513.508 | 0.328 | Run early check-in and auto-renew setup prompt |

For a subscriber with `tenure_months=4`, `hours_watched_per_week=15`, and `monthly_recharge_inr=520`, scaling with the fitted scaler gives Euclidean distances `[1.7083, 2.0937, 3.1170, 0.1529]` to centroids `0`–`3`—nearest to `At-Risk` (`segment_id=3`, distance `0.1529`, next nearest `1.7083`), matching `kmeans.predict`.

### Collinearity, Spend Regression, and Revenue at Risk

Viewing feature correlations:

| Feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| --- | --- | --- | --- | --- |
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above `|r| > 0.9`: `hours_watched_per_week` & `hd_hours_per_week` (0.979), `hours_watched_per_week` & `sports_hours_per_week` (0.947), `hours_watched_per_week` & `channels_watched` (0.938), `hd_hours_per_week` & `sports_hours_per_week` (0.927), and `hd_hours_per_week` & `channels_watched` (0.921).

On active subscribers (`churned == 0`, 1,508 train / 378 test) predicting `next_cycle_recharge_inr` from the 7 features using `StandardScaler` pipelines and 5-fold `GridSearchCV(..., scoring="r2")` over `{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}`:

| Model | Best Alpha | CV R2 | Test R2 | Test MAE | Test RMSE |
| --- | --- | --- | --- | --- | --- |
| LinearRegression | None | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso zeroes out `tenure_months`, `hours_watched_per_week`, and `channels_watched`. Because those predictors overlap heavily with other features, zeroing redundant ones saves L1 penalty without hurting fit.

Across five 80% training subsamples (`random_state` 0–4), the population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient is **1.945** for `LinearRegression` versus **0.896** for `Ridge(alpha=30)`. Collinear features can trade off large positive and negative weights across samples, so individual raw coefficients are unreliable when predictors are correlated.

Using the best Ridge pipeline on the 480 test subscribers (`churn_probability * predicted_next_recharge_inr`), the top 15 accounts in `outputs/retention_priority.csv` sum to **INR 9,245.58** with **11 of 15** actually churned. Because this list comes from the held-out test set where actual churn outcomes are already known, it illustrates the method rather than serving as a forward-looking evaluation.

## Part D

### `llm_client.py` Demonstrations

`call_llm(messages, temperature=0.0, max_tokens=300)` sets `Authorization: Bearer ...` and `Content-Type` headers, uses `model="openai/gpt-4o-mini"`, calls `mock_llm.post` by default, switches to `requests.post` with an environment-supplied key when `LLM_MODE=live` (never storing keys in code), returns text only on HTTP 200, prints a note when `finish_reason == "length"`, raises immediately on 400/401/404, and retries only on 429 up to 3 times (`0.05 * 2**n` seconds).

After `mock_llm.reset()` for each check:
- **(a)** No `Authorization` header returns HTTP 401; wrong URL returns HTTP 404.
- **(b)** `max_tokens=3` triggers `finish_reason == "length"` (`'I am'`).
- **(c)** `"What is my name?"` alone gives `"I do not know your name."`; including `"My name is Asha."` plus an assistant turn gives `"Your name is Asha."`.
- **(d)** 30 calls in a loop hit 3 rate limits (429), recovered via retry for 33 `post` calls total.

### Ticket Classification (`classify_tickets.py`)

Built with `ChatPromptTemplate.from_messages`, a bridge function reading `.to_messages()` (`.type` and `.content`), and `StrOutputParser()` on the 146 non-`"..."` tickets:
- **Weak:** 0/146 valid labels, 18 recovered 429s.
- **Zero-shot:** 146/146 valid labels, 123/146 correct (**84.25%**), 18 recovered 429s.
- **Few-shot (13 examples):** 146/146 valid labels, 142/146 correct (**97.26%**), 18 recovered 429s.

Saved `outputs/ticket_classification.csv`. The 4 few-shot errors (`T0041`, `T0094`, `T0110`, `T0136`) each mention two intents (for instance, `"I do not want to cancel, but there is no signal"`). Adding an explicit rule to prioritize the primary request/negation over secondary mentions and including a mixed-intent example in the prompt would help resolve them. Chain-of-thought is worth the extra tokens for multi-step rules or ambiguous trade-offs, whereas direct few-shot prompts already handle straightforward routing cheaply.

### Validated Extraction (`extract_tickets.py`)

`TicketRecord` defines `subscriber_id` (`Optional[str]`), `category` (`Literal["billing", "signal", "plan_change", "cancellation", "other"]`), `urgency` (`int`, `Field(ge=1, le=5)`), and `wants_refund` (`bool`). Hand-checked inputs confirm `urgency="3"` coerces to `int` `3`, `urgency=9` raises `ValidationError` on `urgency` (`less_than_equal`), and `category="refund"` raises `ValidationError` on `category` (`literal_error`).

Running `PydanticOutputParser(pydantic_object=TicketRecord)` with `.partial(...)` and up to 2 retries (`VALIDATION ERROR: ...` plus prior bad assistant message) over all 150 tickets:
- **Outcomes:** 118 valid on attempt 1, 28 valid after retry, 4 `manual_review` (the four `"..."` tickets).
- **First-attempt failures:** 32 total — 16 non-JSON (12 prose-wrapped, 4 unreadable) and 16 schema failures (6 with `urgency: 7`, 10 with invalid `category`).
- **Calls & valid counts:** 23 recovered 429s (209 total calls); among 146 valid records, 31 have `wants_refund=True` and 75 have `subscriber_id=None`.

Saved `outputs/ticket_extractions.jsonl`. In production, `manual_review` items go to a human agent queue instead of automated routing.

### Policy RAG (`policy_rag.py`)

With `chunk_text(size=400, overlap=60)`, the 5 policy files split into **13 chunks** (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2). Indexed in an in-memory `chromadb.Client()` cosine collection (`{"hnsw:space": "cosine"}`, similarity `1 - distance`) using `ONNXMiniLM_L6_V2` and `{source, chunk}` metadata.

Evaluation across the 16 `policy_eval.csv` questions:
- **Answerable (12):** 12/12 top-3 file hits, 12/12 top-1 file hits; top-1 similarity **0.334 to 0.637** (mean **0.514**).
- **Unanswerable (4):** top-1 similarities `[0.069, -0.047, 0.295, 0.304]`.
- **Keyword baseline** (words minus `mock_llm.STOP`, alphabetical tie-break): **9/12** top-1 correct.

Vector search handles synonyms and rephrased questions better than raw word overlap, while the unanswerable query at `0.304` comes closest because its words overlap with policy terms. With threshold **0.319** (midpoint of `0.304` and `0.334`), the gap is only **0.030**, so another embedding build could shift borderline queries. Grounded answers include the expected fact for **12/12** answerable questions, **4/4** unanswerable questions return `"I don't have enough information to answer that."`, and ungrounded prompts return the same invented answer. Saved `outputs/rag_eval.csv`.

At `size=200, overlap=30`, there are **25 chunks**, **11/12** expected facts appear in top-3 chunks, and **8/12** grounded answers contain the expected fact. Smaller chunks split sentences across chunk boundaries, breaking up key details.

### Retention Copilot (`copilot.py` and `features.py`)

`features.py` computes `n_success_6m`, `n_failed_6m`, and `recency_days` from SQLite as of `2026-03-31` (`NULL` sums as 0, `None` converted to `np.nan`) for both Part B and `copilot.py`. For the 15 subscribers in `outputs/retention_priority.csv`, `copilot.py` checks saved churn probabilities to 4 decimals, sets `risk_band` (`>= 0.40` High, `>= 0.20` Medium, else Low), pulls `segment_name` from `outputs/segments.csv`, retrieves top-3 chunks with `"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges"`, casts counts to `int`, and validates `RetentionBrief` plus consistency checks.

All 15 briefs were written to `outputs/retention_briefs.jsonl` (`15` High):
- 3: `"Offer an auto-renew setup call and a 7 day grace extension."`
- 6: `"Offer a loyalty discount of 15 percent on the next three recharges."`
- 6: `"Offer a free add-on pack for 2 months."`
(All citing `retention_offers_policy.txt`.)

| Risk Band and Condition | Policy Offer Rule |
| --- | --- |
| High risk with `failed_recharges_6m >= 3` | Auto-renew setup call and 7 day grace extension |
| High risk (otherwise) with `tenure_months >= 12` | Loyalty discount of 15 percent on the next three recharges |
| High risk (otherwise) with `tenure_months < 12` | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer applies |

## Limitations and Next Steps

- Data is synthetic (`generate_data.py`), not live production subscriber data.
- Modeling covers a single snapshot (`2026-03-31`) and a single churn month (April 2026).
- LLM calls run against a deterministic offline mock (`mock_llm.py`) rather than a live model.
- The top-15 priority list is drawn from the held-out test set where actual churn labels are already known.
- The retrieval similarity gap between unanswerable (max `0.304`) and answerable (min `0.334`) questions is narrow (`0.030`).
- Next steps: evaluate across rolling time windows, calibrate predicted probabilities before estimating revenue at risk, and expand retrieval test cases near the threshold.