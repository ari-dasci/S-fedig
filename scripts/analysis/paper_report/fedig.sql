-- Paper report, step 2d: FedIG client weights (lambda) of the canonical FedIG seed runs.
-- Input: fedig_lambdas (per round: lambda_min / lambda_max / lambda_std over the K clients and n_negative, the number
-- of clients with lambda < 0). Negative weights mean the server extrapolates beyond the convex hull of the client
-- risks; lambda_bound is the configured lower bound (hyperparameter lambda_min). Uniform weights are 1/K.
-- Only rounds with the penalty on count (round > penalty_anneal_rounds; before that the weights are uniform).

CREATE OR REPLACE TABLE fedig_lambda_trace AS
SELECT r.dataset, r.domain, r.seed, l.*
FROM fedig_lambdas l
JOIN seed_runs r USING (run_id)
WHERE r.method = 'fedig'
ORDER BY r.dataset, r.domain, r.seed, l."round";

CREATE OR REPLACE TABLE fedig_lambda_runs AS
WITH s AS (
    SELECT
        r.dataset, i.label, i.ord, r.domain, r.seed, r.run_id, r.num_clients,
        TRY_CAST(r.hp_lambda_min AS DOUBLE) AS lambda_bound,
        TRY_CAST(r.hp_mu AS DOUBLE) AS mu,
        TRY_CAST(r.hp_beta AS DOUBLE) AS beta,
        coalesce(TRY_CAST(r.hp_penalty_anneal_rounds AS INTEGER), 0) AS anneal_rounds,
        -- the checkpoint the run reports: last round for test_env datasets, CMNIST / synth01 (round fixed by the sweep), best validation otherwise
        CASE
            WHEN i.test_env THEN TRY_CAST(r.hp_rounds AS INTEGER)
            ELSE CAST(r.best_round AS INTEGER)
        END AS selected_round
    FROM seed_runs r
    JOIN dataset_info i USING (dataset)
    WHERE r.method = 'fedig'
),
l AS (
    SELECT l.run_id, l."round", l.lambda_min, l.lambda_max, l.lambda_std, l.n_negative
    FROM fedig_lambdas l JOIN s USING (run_id)
    WHERE l."round" > s.anneal_rounds
)
SELECT
    s.*,
    1.0 / s.num_clients AS lambda_uniform,
    count(l."round") AS n_rounds_penalty,
    max(l.lambda_min) FILTER (WHERE l."round" = s.selected_round) AS lambda_min_selected,
    max(l.lambda_max) FILTER (WHERE l."round" = s.selected_round) AS lambda_max_selected,
    max(l.n_negative) FILTER (WHERE l."round" = s.selected_round) AS n_negative_selected,
    min(l.lambda_min) AS lambda_min_overall,
    avg(l.lambda_min) AS lambda_min_mean,
    max(l.lambda_max) AS lambda_max_overall,
    avg(l.lambda_max) AS lambda_max_mean,
    avg(l.lambda_std) AS lambda_std_mean,
    avg(CAST(l.n_negative > 0 AS DOUBLE)) AS frac_rounds_extrapolating,
    avg(l.n_negative) AS mean_n_negative,
    avg(CAST(l.lambda_min <= s.lambda_bound + 1e-6 AS DOUBLE)) AS frac_rounds_at_bound
FROM s
LEFT JOIN l USING (run_id)
GROUP BY ALL
ORDER BY s.ord, s.domain, s.seed;

-- Across seeds, per dataset / held-out domain (the hyperparameters are shared by the seeds of one domain).
CREATE OR REPLACE TABLE fedig_lambda_summary AS
SELECT
    dataset, label, ord, domain,
    count(*) AS n_seeds,
    any_value(num_clients) AS num_clients,
    any_value(lambda_uniform) AS lambda_uniform,
    any_value(lambda_bound) AS lambda_bound,
    any_value(mu) AS mu,
    any_value(beta) AS beta,
    any_value(anneal_rounds) AS anneal_rounds,
    avg(lambda_min_selected) AS lambda_min_selected_mean,
    stddev_samp(lambda_min_selected) AS lambda_min_selected_std,
    avg(lambda_max_selected) AS lambda_max_selected_mean,
    avg(n_negative_selected) AS n_negative_selected_mean,
    avg(lambda_min_mean) AS lambda_min_mean,
    min(lambda_min_overall) AS lambda_min_overall,
    avg(frac_rounds_extrapolating) AS frac_rounds_extrapolating,
    avg(mean_n_negative) AS mean_n_negative,
    avg(frac_rounds_at_bound) AS frac_rounds_at_bound
FROM fedig_lambda_runs
GROUP BY ALL
ORDER BY ord, domain;
