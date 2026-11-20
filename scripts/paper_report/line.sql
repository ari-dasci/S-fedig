-- Paper report, step 2c: accuracy on the line (Miller et al. 2021; Salaudeen et al. for the federated/domain axis).
-- x = probit(ID accuracy), y = probit(OOD accuracy); fits are least squares in probit space.
-- Variables (set by build.py): degenerate_margin.
--
-- Caveat: except for CMNIST / synth01 (test env is validation group 2, logged every evaluation), test is only evaluated when
-- validation improves or at the last round, so per-checkpoint points are a selection-biased subset of each run.

-- id_bal: a class-balanced ID score used only to flag degenerate (near-constant) models. A constant predictor scores
-- 1/K on it: balanced val accuracy for DomainBed, the per-group macro mean elsewhere (each group is single-class or
-- class-balanced in CMNIST / synth01 / CivilComments / Waterbirds).
CREATE OR REPLACE TABLE line_points AS
SELECT
    p.*,
    i.label, i.ord, i.num_classes,
    CASE WHEN p.dataset IN ('pacs', 'vlcs') THEN p.val_bal_acc ELSE p.id_macro END AS id_bal,
    (CASE WHEN p.dataset IN ('pacs', 'vlcs') THEN p.val_bal_acc ELSE p.id_macro END)
        < 1.0 / i.num_classes + getvariable('degenerate_margin') AS degenerate,
    coalesce(p.id_macro <= i.id_min, false) AS below_id_min,
    -- left out of the fits: degenerate, or below the dataset's ID cutoff (dataset_info.id_min)
    (CASE WHEN p.dataset IN ('pacs', 'vlcs') THEN p.val_bal_acc ELSE p.id_macro END)
        < 1.0 / i.num_classes + getvariable('degenerate_margin')
        OR coalesce(p.id_macro <= i.id_min, false) AS excluded,
    probit(p.id_macro) AS x_macro,
    probit(p.id_train) AS x_train,
    probit(p.id_pooled) AS x_pooled,
    probit(p.ood_acc) AS y_acc,
    probit(p.ood_wga) AS y_wga,
    -- the checkpoint the run reports: last evaluation for test_env seeds (CMNIST, synth01) (round fixed by the sweep), best val otherwise
    CASE WHEN p.kind = 'seed' AND i.test_env THEN p.is_last ELSE p.is_best END AS is_selected
FROM eval_points p
JOIN dataset_info i USING (dataset)
WHERE p.ood_acc IS NOT NULL OR p.ood_wga IS NOT NULL;

-- Per run: training quality and the selected point.
CREATE OR REPLACE TABLE run_quality AS
SELECT
    kind, dataset, domain, method, run_id, seed, trial_number,
    count(*) AS n_points,
    max(id_bal) AS max_id_bal,
    max(id_macro) AS max_id_macro,
    arg_max(train_loss, eval_idx) AS final_train_loss,
    bool_and(degenerate) AS always_degenerate,
    bool_or(is_selected AND degenerate) AS selected_degenerate,
    bool_or(is_selected AND below_id_min) AS selected_below_id_min
FROM line_points
GROUP BY ALL;

CREATE OR REPLACE VIEW line_points_run AS
SELECT * FROM line_points WHERE is_selected;

-- Long form: one row per (point, unit, OOD metric, ID axis) so every fit is a plain GROUP BY.
CREATE OR REPLACE VIEW line_long AS
WITH u AS (
    SELECT 'checkpoint' AS unit, * FROM line_points
    UNION ALL
    SELECT 'run' AS unit, * FROM line_points WHERE is_selected
)
SELECT u.*, m.ood_metric, a.id_axis,
       CASE m.ood_metric WHEN 'acc' THEN u.y_acc ELSE u.y_wga END AS y,
       CASE a.id_axis WHEN 'macro' THEN u.x_macro WHEN 'train' THEN u.x_train ELSE u.x_pooled END AS x
FROM u
CROSS JOIN (VALUES ('acc'), ('wga')) m(ood_metric)
CROSS JOIN (VALUES ('macro'), ('train'), ('pooled')) a(id_axis);

CREATE OR REPLACE TABLE line_fits AS
WITH base AS (
    SELECT *, 'all' AS subset FROM line_long
    UNION ALL
    SELECT *, 'filtered' AS subset FROM line_long WHERE NOT excluded
),
sets AS (
    SELECT *, 'all' AS methods FROM base
    UNION ALL
    SELECT *, 'all_but_fedig' AS methods FROM base WHERE method <> 'fedig'
    UNION ALL
    SELECT *, method AS methods FROM base
)
SELECT
    dataset, label, ord, domain, ood_metric, id_axis, unit, subset, methods,
    count(*) AS n,
    count(DISTINCT run_id) AS n_runs,
    corr(y, x) AS r,
    regr_slope(y, x) AS slope,
    regr_intercept(y, x) AS intercept
FROM sets
WHERE x IS NOT NULL AND y IS NOT NULL
GROUP BY ALL
HAVING count(*) >= 3
ORDER BY ord, domain, ood_metric, id_axis, unit, subset, methods;

-- Effective robustness: residual (probit) of each method's seed runs at their selected checkpoint against the line
-- fitted on all non-excluded checkpoints (not degenerate, above id_min) of the *other* methods (seeds + sweep trials).
CREATE OR REPLACE TABLE line_residuals AS
WITH methods AS (SELECT DISTINCT dataset, domain, method FROM line_points),
lmo AS (
    SELECT m.dataset, m.domain, m.method AS left_out, l.ood_metric, l.id_axis,
           regr_slope(l.y, l.x) AS slope, regr_intercept(l.y, l.x) AS intercept, count(*) AS n_fit
    FROM methods m
    JOIN line_long l ON l.dataset = m.dataset AND l.domain = m.domain AND l.method <> m.method
    WHERE l.unit = 'checkpoint' AND NOT l.excluded AND l.x IS NOT NULL AND l.y IS NOT NULL
    GROUP BY ALL
)
SELECT
    s.dataset, s.label, s.ord, s.domain, s.method, s.ood_metric, s.id_axis,
    count(*) AS n,
    avg(s.y - (f.intercept + f.slope * s.x)) AS mean_residual,
    stddev_samp(s.y - (f.intercept + f.slope * s.x)) AS sd_residual,
    any_value(f.slope) AS fit_slope,
    any_value(f.n_fit) AS fit_n
FROM line_long s
JOIN lmo f ON f.dataset = s.dataset AND f.domain = s.domain AND f.left_out = s.method
          AND f.ood_metric = s.ood_metric AND f.id_axis = s.id_axis
WHERE s.unit = 'run' AND s.kind = 'seed' AND s.x IS NOT NULL AND s.y IS NOT NULL
GROUP BY ALL
ORDER BY s.ord, s.domain, s.ood_metric, s.id_axis, s.method;
