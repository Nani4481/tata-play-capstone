SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE LOWER(TRIM(r.status)) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

SELECT
    s.subscriber_id,
    s.tenure_months,
    s.city,
    s.plan_id,
    s.churned
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
   AND LOWER(TRIM(r.status)) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

WITH succ_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(CASE WHEN LOWER(TRIM(r.status)) = 'success' THEN r.amount_inr ELSE 0 END), 0) AS total_amount
    FROM subscribers s
    LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_amount,
    RANK() OVER (PARTITION BY city ORDER BY total_amount DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_amount DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_amount DESC, subscriber_id ASC) AS row_num
FROM succ_totals
ORDER BY city, row_num;

SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date ASC, recharge_id ASC) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(TRIM(status)) = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;