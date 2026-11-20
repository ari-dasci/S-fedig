-- Paper report, step 2b: headline accuracy tables (seed runs only). Accuracies in percent.

-- One row per seed run with the dataset's headline metric:
--   CMNIST / synth01 final_test_acc (IRM / V-REx protocol: round chosen once in the sweep, last evaluation reported),
--   CivilComments test acc at best val WGA (test = toxic recall on male_toxic),
--   Waterbirds test WGA at best val, VLCS / PACS test acc at best val.
CREATE OR REPLACE TABLE per_seed AS
SELECT
    r.dataset, i.label, i.ord, r.domain, r.method, r.seed, r.run_id, r."group", r.best_round,
    100 * CASE i.headline_metric
        WHEN 'final_test_acc' THEN r.final_test_acc
        WHEN 'test_wga_at_best_val' THEN r.test_wga_at_best_val
        ELSE r.test_acc
    END AS score,
    100 * r.test_acc AS test_acc_at_best,
    100 * r.final_test_acc AS final_test_acc,
    100 * nullif(r.test_wga_at_best_val, -1) AS test_wga_at_best,
    100 * r.best_val_acc AS best_val_acc,
    100 * nullif(r.best_val_wga, -1) AS best_val_wga
FROM seed_runs r
JOIN dataset_info i USING (dataset);

CREATE OR REPLACE TABLE acc_by_domain AS
SELECT
    dataset, label, ord, domain, method,
    count(*) AS n,
    avg(score) AS mean,
    stddev_samp(score) AS std,
    stddev_samp(score) / sqrt(count(*)) AS se,
    min(score) AS min,
    max(score) AS max
FROM per_seed
GROUP BY ALL
ORDER BY ord, domain, method;

-- Leave-one-domain-out datasets: average over the test domains within each seed, then across seeds
-- (only seeds that have every domain).
CREATE OR REPLACE TABLE acc_avg_domains AS
WITH s AS (
    SELECT dataset, label, ord, method, seed, avg(score) AS score, count(*) AS n_domains
    FROM per_seed
    GROUP BY ALL
),
nd AS (SELECT dataset, count(DISTINCT domain) AS n_dom FROM per_seed GROUP BY ALL)
SELECT
    s.dataset, s.label, s.ord, 'avg' AS domain, s.method,
    count(*) AS n,
    avg(score) AS mean,
    stddev_samp(score) AS std,
    stddev_samp(score) / sqrt(count(*)) AS se,
    min(score) AS min,
    max(score) AS max
FROM s JOIN nd USING (dataset)
WHERE nd.n_dom > 1 AND s.n_domains = nd.n_dom
GROUP BY ALL
ORDER BY s.ord, s.method;

-- Headline table: one column per dataset (LOO datasets use the domain average).
CREATE OR REPLACE TABLE paper_table_long AS
SELECT dataset, label, ord, method, n, mean, std, se FROM acc_avg_domains
UNION ALL
SELECT a.dataset, a.label, a.ord, a.method, a.n, a.mean, a.std, a.se
FROM acc_by_domain a
WHERE a.dataset NOT IN (SELECT dataset FROM acc_avg_domains);

-- Seed-paired differences against FedAvg (same dataset, domain and seed), per domain and for the domain average.
CREATE OR REPLACE TABLE paired_vs_fedavg AS
WITH nd AS (SELECT dataset, count(DISTINCT domain) AS n_dom FROM per_seed GROUP BY ALL HAVING n_dom > 1),
avg_seed AS (
    SELECT p.dataset, p.ord, 'avg' AS domain, p.method, p.seed, avg(p.score) AS score, count(*) AS n, any_value(nd.n_dom) AS n_dom
    FROM per_seed p JOIN nd USING (dataset)
    GROUP BY ALL
),
x AS (
    SELECT dataset, ord, domain, method, seed, score FROM per_seed
    UNION ALL
    SELECT dataset, ord, domain, method, seed, score FROM avg_seed WHERE n = n_dom
),
d AS (
    SELECT m.dataset, m.ord, m.domain, m.method, m.seed, m.score - b.score AS diff
    FROM x m JOIN x b ON m.dataset = b.dataset AND m.domain = b.domain AND m.seed = b.seed AND b.method = 'fedavg'
    WHERE m.method <> 'fedavg'
)
SELECT
    dataset, ord, domain, method,
    count(*) AS n,
    avg(diff) AS mean_diff,
    stddev_samp(diff) AS sd_diff,
    avg(diff) - t_ppf(0.975, count(*) - 1) * stddev_samp(diff) / sqrt(count(*)) AS ci_lo,
    avg(diff) + t_ppf(0.975, count(*) - 1) * stddev_samp(diff) / sqrt(count(*)) AS ci_hi,
    count(*) FILTER (WHERE diff > 0) AS wins,
    count(*) FILTER (WHERE diff < 0) AS losses
FROM d
GROUP BY ALL
ORDER BY ord, domain, method;

-- CivilComments gender fairness at the selected checkpoint (best_round) of each seed run. Groups: 0 male_toxic,
-- 1 male_nontoxic, 2 female_toxic, 3 female_nontoxic. Each group holds one class, so a group's accuracy is the recall
-- of that class. The held-out group comes from the test split, the others from the validation holdouts.
CREATE OR REPLACE TABLE civil_fairness_seed AS
WITH sel AS (
    SELECT r.method, r.seed, r.run_id, r.domain, e.eval_idx
    FROM seed_runs r
    JOIN evals e ON e.run_id = r.run_id AND e."round" = r.best_round
    WHERE r.dataset = 'civil_comments'
),
g AS (
    SELECT s.method, s.seed, s.run_id, a.grp, 100 * a.acc AS acc
    FROM sel s
    JOIN group_accs a ON a.run_id = s.run_id AND a.eval_idx = s.eval_idx
    WHERE a.split = 'val' OR (a.split = 'test' AND a.grp = CASE s.domain WHEN 'male_toxic' THEN 0 WHEN 'male_nontoxic' THEN 1 END)
)
SELECT
    method, seed, run_id,
    max(acc) FILTER (WHERE grp = 0) AS male_tox,
    max(acc) FILTER (WHERE grp = 2) AS female_tox,
    max(acc) FILTER (WHERE grp = 0) - max(acc) FILTER (WHERE grp = 2) AS gap_tox,
    max(acc) FILTER (WHERE grp = 1) AS male_non,
    max(acc) FILTER (WHERE grp = 3) AS female_non,
    max(acc) FILTER (WHERE grp = 1) - max(acc) FILTER (WHERE grp = 3) AS gap_non,
    min(acc) AS worst,
    avg(acc) AS avg,
    count(*) AS n_groups
FROM g
GROUP BY ALL;

CREATE OR REPLACE TABLE civil_fairness AS
SELECT
    method, count(*) AS n,
    avg(male_tox) AS male_tox_mean, stddev_samp(male_tox) AS male_tox_std,
    avg(female_tox) AS female_tox_mean, stddev_samp(female_tox) AS female_tox_std,
    avg(gap_tox) AS gap_tox_mean, stddev_samp(gap_tox) AS gap_tox_std,
    avg(male_non) AS male_non_mean, stddev_samp(male_non) AS male_non_std,
    avg(female_non) AS female_non_mean, stddev_samp(female_non) AS female_non_std,
    avg(gap_non) AS gap_non_mean, stddev_samp(gap_non) AS gap_non_std,
    avg(worst) AS worst_mean, stddev_samp(worst) AS worst_std,
    avg(avg) AS avg_mean, stddev_samp(avg) AS avg_std
FROM civil_fairness_seed
GROUP BY ALL
ORDER BY method;
