-- Paper report, step 2a: typed run table, canonical run selection, per-evaluation table.
-- Inputs (loaded by build.py): runs, evals, group_accs (from dump_wandb.py).

-- Seed runs reported in the paper: one W&B group per (method, dataset, test domain) in project fedig-best-configs.
CREATE OR REPLACE TABLE seed_groups AS
SELECT * FROM (VALUES
    ('irm_prob_colored_mnist', '[a-z]+_irm_prob_colored_mnist_None_simple_cnn_testenv-cos-wu100-anneal500-adam', DATE '2026-11-11'),
    -- 2026-10-29 runs in the same group trained on 3 of the 15 groups (bug fixed on 2026-11-05).
    ('civil_comments',         '[a-z]+_civil_comments_male_toxic_mlp',                                         DATE '2026-11-05'),
    ('waterbirds',             '[a-z]+_waterbirds_resnet18',                                                      DATE '2026-10-01'),
    ('vlcs',                   '[a-z]+_vlcs_(Caltech101|LabelMe|SUN09|VOC2007)_resnet18',                         DATE '2026-10-15'),
    -- excludes the stray 5-seed <m>_pacs_resnet18 group
    ('pacs',                   '[a-z]+_pacs_(art_painting|cartoon|photo|sketch)_resnet18',                        DATE '2026-10-15'),
    ('synth01',                '[a-z]+_synth01_None_resnet18_testenv-cos-wu50-anneal250-adam',                    DATE '2026-11-19')
) t(dataset, group_regex, created_from);

-- Sweep trials (project fedig) that tuned the seed configs above; they add points to accuracy-on-the-line.
-- The group names come from results/paper/inventory.tsv. CMNIST: the studies behind the canonical seed configs
-- (FedAvg / V-REx were copied from the hotpatch studies, whose W&B runs keep the hotpatch group; the 10 Nov
-- non-hotpatch V-REx sweep used the narrow w range, the 10 Nov FedIIR sweep the old gamma range, and the hotpatch /
-- hotpatch2 FedIG sweeps predate the built-in rescaling).
CREATE OR REPLACE TABLE sweep_groups AS
SELECT * FROM (VALUES
    ('irm_prob_colored_mnist', 'fedavg-sweep-irm_prob_colored_mnist-testenv-hotpatch-cos-wu100-anneal500-adam', DATE '2026-11-08'),
    ('irm_prob_colored_mnist', 'vrex-sweep-irm_prob_colored_mnist-testenv-hotpatch-cos-wu100-anneal500-adam',   DATE '2026-11-11'),
    ('irm_prob_colored_mnist', 'fedig-sweep-irm_prob_colored_mnist-testenv-cos-wu100-anneal500-adam',           DATE '2026-11-11'),
    ('irm_prob_colored_mnist', 'fediir-sweep-irm_prob_colored_mnist-testenv-cos-wu100-anneal500-adam',          DATE '2026-11-12'),
    ('irm_prob_colored_mnist', 'fedsr-sweep-irm_prob_colored_mnist-testenv-cos-wu100-anneal500-adam',           DATE '2026-11-08'),
    ('civil_comments',         '[a-z]+-sweep-civil_comments-male_toxic',                                     DATE '2026-10-25'),
    -- Waterbirds sweeps ran on simple_cnn; the seed runs use resnet18 (see REPORT caveats).
    ('waterbirds',             '[a-z]+-sweep-waterbirds',                                                       DATE '2026-10-01'),
    ('vlcs',                   '[a-z]+-sweep-vlcs-(Caltech101|LabelMe|SUN09|VOC2007)',                          DATE '2026-10-15'),
    ('pacs',                   '[a-z]+-sweep-pacs-(art_painting|cartoon|photo|sketch)',                         DATE '2026-10-15'),
    ('synth01',                '[a-z]+-sweep-synth01-testenv-cos-wu50-anneal250-adam',                          DATE '2026-11-18')
) t(dataset, group_regex, created_from);

-- Per-dataset protocol: the headline metric, the number of classes and test_env (the IRM / V-REx protocol of
-- Colored MNIST and synth01: K=2 envs, validation groups 0 / 1 = train-env holdouts, group 2 = whole test env, the
-- round chosen once by the sweep and the seeds reporting their last evaluation).
-- id_min: accuracy-on-the-line fits drop points whose macro ID accuracy is at or below it (NULL = no cutoff). synth01:
-- below the shape-only ID accuracy 0.80 the checkpoints are undertrained (both accuracies low) and flatten the inverse
-- line between shape-only (0.80, 0.80) and background-only (0.85, 0.10); 0.78 = 0.80 minus 2 standard errors of the
-- 2000-image ID holdout, so seeds at the invariant point stay in (0.80 itself drops 4 FedIG / 3 V-REx seeds).
CREATE OR REPLACE TABLE dataset_info AS
SELECT * FROM (VALUES
    ('irm_prob_colored_mnist', 'CMNIST',        1, 'final_test_acc',       2, true, NULL),
    ('civil_comments',         'CivilComments', 2, 'test_acc',             2, false, NULL),
    ('waterbirds',             'Waterbirds',    3, 'test_wga_at_best_val', 2, false, NULL),
    ('vlcs',                   'VLCS',          4, 'test_acc',             5, false, NULL),
    ('pacs',                   'PACS',          5, 'test_acc',             7, false, NULL),
    ('synth01',                'synth01',       6, 'final_test_acc',       2, true, 0.78)
) t(dataset, label, ord, headline_metric, num_classes, test_env, id_min);

CREATE OR REPLACE VIEW runs_t AS
SELECT
    r.*,
    coalesce(r.test_domain, '-') AS domain,
    CAST(r.created AS TIMESTAMP) AS created_ts,
    CAST(CAST(r.created AS TIMESTAMP) AS DATE) AS created_day,
    TRY_CAST(r.hp_num_clients AS INTEGER) AS num_clients
FROM runs r;

-- Latest finished run per (group, seed): drops the duplicated FedIG civil seed 0 and keeps the FedIIR CMNIST rerun.
CREATE OR REPLACE VIEW seed_runs AS
SELECT * EXCLUDE (rn) FROM (
    SELECT r.*, row_number() OVER (PARTITION BY r."group", r.seed ORDER BY r.created_ts DESC) AS rn
    FROM runs_t r
    JOIN seed_groups g
      ON r.dataset = g.dataset AND regexp_full_match(r."group", g.group_regex) AND r.created_day >= g.created_from
    WHERE r.role = 'seed' AND r.state = 'finished'
)
WHERE rn = 1 AND (dataset <> 'civil_comments' OR domain = 'male_toxic');

CREATE OR REPLACE VIEW sweep_runs AS
SELECT r.*
FROM runs_t r
JOIN sweep_groups g
  ON r.dataset = g.dataset AND regexp_full_match(r."group", g.group_regex) AND r.created_day >= g.created_from
WHERE r.role IN ('sweep', 'stage2') AND r.state = 'finished'
  AND (r.dataset <> 'civil_comments' OR (r.domain = 'male_toxic' AND r.num_clients = 15));

-- Runs entering the report.
CREATE OR REPLACE VIEW report_runs AS
SELECT 'seed' AS kind, * FROM seed_runs
UNION ALL BY NAME
SELECT 'sweep' AS kind, * FROM sweep_runs;

-- One row per evaluation of a report run, with the ID / OOD accuracies used for accuracy-on-the-line.
--   id_pooled : pooled validation accuracy (val_acc). For test_env datasets it includes the test env (group 2), so it is not used.
--   id_macro  : unweighted mean of the training-domain validation groups (Salaudeen et al. axis):
--               CMNIST / synth01 env 0/1 holdouts, CivilComments the 15 training groups, Waterbirds the 4 (y, place) groups;
--               DomainBed validation has no groups, so it falls back to pooled val acc.
--   id_train  : Waterbirds validation reweighted to the training group mix (3498 / 184 / 56 / 1057); else id_macro.
--   ood_acc   : test accuracy where test was evaluated (CMNIST / synth01: test env = val group 2, every evaluation).
--   ood_wga   : test worst-group accuracy (Waterbirds).
CREATE OR REPLACE TABLE eval_points AS
WITH g AS (
    SELECT
        run_id, eval_idx,
        avg(acc) FILTER (WHERE split = 'val') AS val_macro_all,
        avg(acc) FILTER (WHERE split = 'val' AND grp < 2) AS val_macro_env01,
        max(acc) FILTER (WHERE split = 'val' AND grp = 2) AS val_g2,
        sum(acc * CASE grp WHEN 0 THEN 3498 WHEN 1 THEN 184 WHEN 2 THEN 56 WHEN 3 THEN 1057 END)
            FILTER (WHERE split = 'val') / 4795.0 AS val_wb_train_weighted,
        count(*) FILTER (WHERE split = 'val') AS n_val_groups
    FROM group_accs
    GROUP BY ALL
)
SELECT
    r.kind, r.dataset, r.domain, r.method, r.run_id, r.seed, r.trial_number, r."group",
    e.eval_idx, e."round", e.train_loss, e.val_bal_acc, e.val_wga, e.val_loss,
    -- best_round from the summary; replayed selection when it is missing (old Waterbirds V-REx runs), except for
    -- pruned trials, which never reached a final selection.
    CASE
        WHEN r.best_round IS NOT NULL THEN e."round" = r.best_round
        WHEN coalesce(r.trial_state, '') <> 'PRUNED' THEN
            e.eval_idx = max(e.eval_idx) FILTER (WHERE e.improved) OVER (PARTITION BY e.run_id)
    END AS is_best,
    (e.eval_idx = max(e.eval_idx) OVER (PARTITION BY e.run_id)) AS is_last,
    CASE WHEN i.test_env THEN NULL ELSE e.val_acc END AS id_pooled,
    CASE
        WHEN i.test_env THEN g.val_macro_env01
        WHEN coalesce(g.n_val_groups, 0) > 0 THEN g.val_macro_all
        ELSE e.val_acc
    END AS id_macro,
    CASE
        WHEN r.dataset = 'waterbirds' AND g.n_val_groups = 4 THEN g.val_wb_train_weighted
        WHEN i.test_env THEN g.val_macro_env01
        WHEN coalesce(g.n_val_groups, 0) > 0 THEN g.val_macro_all
        ELSE e.val_acc
    END AS id_train,
    CASE
        WHEN i.test_env THEN g.val_g2
        WHEN e.tested AND e.test_acc_cur >= 0 THEN e.test_acc_cur
    END AS ood_acc,
    CASE WHEN e.tested AND e.test_wga >= 0 THEN e.test_wga END AS ood_wga
FROM report_runs r
JOIN dataset_info i USING (dataset)
JOIN evals e USING (run_id)
LEFT JOIN g USING (run_id, eval_idx)
WHERE e.val_acc IS NOT NULL;
