import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from fedig.config import DOMAINBED_DATASETS

LOGGER = logging.getLogger(__name__)


DEFAULT_STORAGE = "sqlite:///optuna.db"


def get_metric_direction(metric: str) -> str:
    """Return Optuna study direction ('minimize' or 'maximize') based on the metric name."""
    metric_lower = metric.lower()
    if "loss" in metric_lower or "err" in metric_lower:
        return "minimize"
    return "maximize"


def extract_objective_value(results: dict[str, Any], metric: str = "val_loss_ema") -> float:
    """Extract the appropriate objective value from training results based on metric name."""
    candidates = [
        f"best_{metric}",
        metric,
        f"final_{metric}",
    ]
    for key in candidates:
        val = results.get(key)
        if val is not None:
            return float(val)
    if "loss" in metric.lower():
        fallback = (
            results.get("best_val_loss_ema") or results.get("final_val_loss_ema") or results.get("final_test_loss")
        )
        return float(fallback) if fallback is not None else float("inf")
    fallback = results.get("best_val_wga") or results.get("best_val_acc") or results.get("final_val_acc")
    return float(fallback) if fallback is not None else 0.0


def get_optuna_storage(storage: str | None = None) -> str | None:
    """Resolve storage URI, defaulting to SQLite optuna.db unless memory requested."""
    if storage is None:
        return DEFAULT_STORAGE
    if storage in ("memory", ":memory:"):
        return None
    if "://" not in storage:
        return f"sqlite:///{storage}"
    return storage


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def fixed_variant(fixed: dict[str, Any] | None) -> str:
    """Name suffix for hyperparameters held fixed in a sweep (``--fixed-optimizer`` / ``--fixed-lr``), e.g.
    ``adam-lr5e-05``. Empty when nothing is fixed."""
    fixed = fixed or {}
    parts = []
    if "optimizer" in fixed:
        parts.append(str(fixed["optimizer"]))
    if "learning_rate" in fixed:
        parts.append(f"lr{fixed['learning_rate']:g}")
    return "-".join(parts)


def config_variant(cfg: Any, fixed: dict[str, Any] | None = None) -> str:
    """Name suffix for settings that make a different experiment beyond dataset / test domain / skew mode.

    CelebA and Spawrious: the input mode (frozen embeddings, or end-to-end images with the model name), for Spawrious
    a non-official client partition, label noise and the test-holdout validation, a loss-based selection metric (``val_loss``) and
    the selection start (``sel50``). DomainBed datasets: ``embeddings`` for the frozen ResNet-18 features (fine-tuned
    images add nothing). Colored MNIST: ``testenv`` for the IRM / V-REx selection, else a loss-based selection metric.
    Optuna study names do not otherwise contain the selection metric. Every dataset: the training schedule
    (:func:`schedule_variant`, e.g. ``cos`` for the default cosine learning rate) and hyperparameters held fixed in
    the sweep (:func:`fixed_variant`). Empty with a constant learning rate and nothing else set, so studies and
    configs from before the schedule options are found with ``--lr-schedule constant``.
    """
    parts = []
    if cfg.dataset in ("celeba", "spawrious"):
        parts.append(cfg.input_mode if cfg.input_mode == "embeddings" else f"{cfg.input_mode}_{cfg.model}")
        if cfg.dataset == "spawrious" and cfg.env_partition != "official":
            parts.append(cfg.env_partition)
        if cfg.label_noise:
            parts.append(f"noise{round(100 * cfg.label_noise)}")
        if cfg.val_source == "test_holdout":
            parts.append(f"testhold{round(100 * cfg.test_holdout_fraction)}")
        if cfg.model_selection_metric not in ("val_acc", "val_wga"):  # accuracy / WGA runs predate this suffix
            parts.append(cfg.model_selection_metric)
        if cfg.selection_start_fraction:
            parts.append(f"sel{round(100 * cfg.selection_start_fraction)}")
    if cfg.dataset in DOMAINBED_DATASETS and cfg.input_mode == "embeddings":
        parts.append("embeddings")
    if cfg.dataset == "irm_prob_colored_mnist":
        if cfg.val_source == "test_env":
            parts.append("testenv")
        elif cfg.model_selection_metric not in ("val_acc", "val_wga"):
            parts.append(cfg.model_selection_metric)
        hotpatch = os.environ.get("FEDIG_CMNIST_HOTPATCH")  # HOTPATCH: separate study / best config for new ranges
        if hotpatch == "1":
            parts.append("hotpatch")
        elif hotpatch == "2":
            parts.append("hotpatch2")
    parts.extend(schedule_variant(cfg))
    if fixed_variant(fixed):
        parts.append(fixed_variant(fixed))
    return "-".join(parts)


def schedule_variant(cfg: Any) -> list[str]:
    """Name parts for the training schedule: ``cos`` (cosine learning rate), ``wu<N>`` (warmup), ``dec<N>`` (explicit
    decay horizon), ``clip<v>`` (gradient clipping), ``anneal<N>`` (FedIG / V-REx penalty annealing) and ``rescale``
    (FedIG ``penalty_rescale``).

    Empty for a constant learning rate without the others, the setting of every study before these options existed.
    """
    parts = []
    if cfg.lr_schedule != "constant":
        parts.append("cos")
    if cfg.warmup_rounds:
        parts.append(f"wu{cfg.warmup_rounds}")
    if cfg.lr_decay_rounds is not None:
        parts.append(f"dec{cfg.lr_decay_rounds}")
    if cfg.grad_clip_norm is not None:
        parts.append(f"clip{cfg.grad_clip_norm:g}")
    if cfg.penalty_anneal_rounds:
        parts.append(f"anneal{cfg.penalty_anneal_rounds}")
    if getattr(cfg, "penalty_rescale", False):
        parts.append("rescale")
    return parts


def build_study_name(
    method_name: str,
    dataset: str,
    clients: int,
    rounds: int,
    skew_mode: str = "unidirectional",
    batch_size: int = 64,
    test_domain: str | None = None,
    variant: str = "",
) -> str:
    """Standardized Optuna study naming convention."""
    base = f"{method_name}-sweep-{dataset}"
    if test_domain:
        base = f"{base}-domain-{test_domain}"
    if variant:
        base = f"{base}-{variant}"
    if skew_mode and skew_mode != "unidirectional":
        base = f"{base}-{skew_mode}"
    base = f"{base}-c{clients}-r{rounds}"
    if batch_size != 64:
        base = f"{base}-b{batch_size}"
    return base


def create_study_with_retry(
    study_name: str,
    storage: str | None = None,
    direction: str = "minimize",
    pruner: optuna.pruners.BasePruner | None = None,
    sampler: optuna.samplers.BaseSampler | None = None,
    max_attempts: int = 8,
    sleep_seconds: float = 1.0,
) -> optuna.study.Study:
    """Create or load Optuna study, handling SQLite concurrency locks on cluster nodes."""
    resolved_storage = get_optuna_storage(storage)
    for attempt in range(1, max_attempts + 1):
        try:
            return optuna.create_study(
                study_name=study_name,
                storage=resolved_storage,
                direction=direction,
                pruner=pruner,
                sampler=sampler,
                load_if_exists=True,
            )

        except sqlite3.OperationalError as error:
            message = str(error).lower()
            if "locked" not in message or attempt == max_attempts:
                raise
            wait_seconds = sleep_seconds * attempt
            LOGGER.warning(
                "SQLite locked during study creation, retrying in %.1fs (%d/%d)",
                wait_seconds,
                attempt,
                max_attempts,
            )
            time.sleep(wait_seconds)
    raise RuntimeError("Failed to create Optuna study due to persistent SQLite locks.")


def get_camelyon_pruner(rounds: int, pruner_type: str = "nop") -> optuna.pruners.BasePruner:
    """Return pruner for Camelyon17 / Two-Stage Racing.

    Defaults to NopPruner() because multi-fidelity epoch pruning on noisy OOD metrics
    causes a frozen-median deadlock (trials 5+ get pruned and the completed pool never updates).
    Catastrophic divergences (NaN/Inf/loss explosion) are caught directly in eval_callback.
    """
    if pruner_type == "median":
        warmup_steps = max(1, int(0.4 * rounds))
        return optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=warmup_steps,
            interval_steps=1,
        )
    return optuna.pruners.NopPruner()


def get_tpe_sampler(
    d: int = 4,
    seed: int = 42,
    n_startup_trials: int = 10,
    multivariate: bool = True,
    group: bool = True,
    constant_liar: bool = True,
) -> optuna.samplers.TPESampler:
    """High-performance TPESampler for vision and clinical benchmarks (Fed-ISIC-2019, PACS, Camelyon17).

    Features:
      - n_startup_trials: Default 10 random exploration trials (ideal for 25-30 trial sweeps).
      - multivariate=True: Models joint hyperparameter covariances (e.g. lr vs regularization / dual multipliers).
      - group=True: Decomposes and models joint parameter subspaces in modern Optuna.
      - constant_liar=True: Penalizes running trials to avoid concurrent cluster workers sampling duplicate points.
      - warn_independent_sampling=False: Clean logging output.
    """
    return optuna.samplers.TPESampler(
        n_startup_trials=n_startup_trials,
        multivariate=multivariate,
        group=group,
        constant_liar=constant_liar,
        seed=seed,
    )


def get_sobol_sampler(seed: int = 42) -> optuna.samplers.QMCSampler:
    """Scrambled Sobol (quasi-Monte Carlo) sampler: covers the search space more evenly than independent random draws.

    Optuna draws the first trial at random to learn the search space; Sobol points start from the second.
    """
    return optuna.samplers.QMCSampler(qmc_type="sobol", scramble=True, seed=seed, warn_independent_sampling=False)


def get_camelyon_sampler(d: int, seed: int = 42) -> optuna.samplers.TPESampler:
    """High-startup TPESampler with n_startup_trials >= 5d and multivariate=True."""
    startup_trials = max(10, int(5 * d))
    return optuna.samplers.TPESampler(
        n_startup_trials=startup_trials,
        multivariate=True,
        seed=seed,
    )


def run_stage2_verification(
    study: optuna.study.Study,
    make_config_fn: Any,
    train_fn: Any,
    base_seed: int = 42,
    top_k: int = 5,
    n_seeds: int = 3,
    metric: str = "val_loss_ema",
    direction: str = "minimize",
) -> dict[str, Any]:
    """Execute Stage 2 Verification Racing across random seeds for top Stage 1 candidate configurations.

    Evaluates the top-k unique parameter configurations from Stage 1 on (n_seeds - 1) additional
    random seeds (seeds = [base_seed, base_seed + 1, ..., base_seed + n_seeds - 1]).
    Ranks candidates by:
        - direction == "minimize": mean + 0.5 * std (pessimistic upper confidence bound)
        - direction == "maximize": mean - 0.5 * std (pessimistic lower confidence bound)
    """
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        completed_trials = [t for t in study.trials if t.value is not None]

    if not completed_trials:
        LOGGER.warning("No completed trials found in study for Stage 2 verification.")
        fallback_params = dict(study.best_trial.params) if study.best_trial else {}
        return {"best_params": fallback_params, "all_candidates": []}

    is_min = direction.lower() == "minimize"
    sorted_trials = sorted(
        completed_trials,
        key=lambda t: t.value if t.value is not None else (float("inf") if is_min else float("-inf")),
        reverse=not is_min,
    )

    # Deduplicate configurations by params
    seen_params: list[dict[str, Any]] = []
    unique_candidates: list[optuna.trial.FrozenTrial] = []
    for t in sorted_trials:
        if t.params not in seen_params:
            seen_params.append(t.params)
            unique_candidates.append(t)
        if len(unique_candidates) >= top_k:
            break

    LOGGER.info(
        "Starting Stage 2 Verification Racing on top %d configs across %d seeds (base_seed=%d)",
        len(unique_candidates),
        n_seeds,
        base_seed,
    )
    print("\n" + "=" * 70)
    print(f" FedIG Stage 2 Verification Racing (Top {len(unique_candidates)} configs × {n_seeds} seeds)")
    print("=" * 70)

    evaluated_candidates: list[dict[str, Any]] = []
    seeds = [base_seed + i for i in range(n_seeds)]

    stage2_study = None
    if getattr(study, "_storage", None) is not None:
        try:
            stage2_study_name = f"{study.study_name}-stage2"
            stage2_study = optuna.create_study(
                study_name=stage2_study_name,
                storage=study._storage,
                direction=direction,
                load_if_exists=True,
            )
        except Exception as e:
            LOGGER.warning("Could not initialize Stage 2 companion study: %s", e)

    for rank, candidate_trial in enumerate(unique_candidates, 1):
        params = dict(candidate_trial.params)
        print(
            f"\n[Candidate {rank}/{len(unique_candidates)}] Stage 1 Trial #{candidate_trial.number} | Params: {params}"
        )

        # Seed 0 is the Stage 1 run
        seed_scores = [candidate_trial.value]
        val_accs = [candidate_trial.user_attrs.get("best_val_acc")]
        test_accs = [candidate_trial.user_attrs.get("test_acc_at_best_val")]

        if stage2_study is not None:
            try:
                stage2_study.add_trial(
                    optuna.trial.create_trial(
                        params=params,
                        distributions=candidate_trial.distributions,
                        value=candidate_trial.value,
                        user_attrs={
                            "candidate_rank": rank,
                            "seed": seeds[0],
                            "best_val_acc": candidate_trial.user_attrs.get("best_val_acc"),
                            "test_acc_at_best_val": candidate_trial.user_attrs.get("test_acc_at_best_val"),
                            "stage": 2,
                            "stage1_trial": candidate_trial.number,
                        },
                    )
                )
            except Exception as e:
                LOGGER.debug("Could not log seed 0 to stage2 study: %s", e)

        # Run remaining seeds
        for s in seeds[1:]:
            cfg = make_config_fn(params, s)
            try:
                res = train_fn(cfg)
                s_obj = extract_objective_value(res, metric=metric)
                seed_scores.append(s_obj)
                val_accs.append(res.get("best_val_acc"))
                test_accs.append(res.get("test_acc"))
                val_acc_display = f"{res['best_val_acc']:.4f}" if res.get("best_val_acc") is not None else "N/A"
                test_acc_display = f"{res['test_acc']:.4f}" if res.get("test_acc") is not None else "N/A"
                print(f"  Seed {s}: {metric}={s_obj:.4f} | val_acc={val_acc_display} | test_acc={test_acc_display}")

                if stage2_study is not None and s_obj is not None and np.isfinite(s_obj):
                    stage2_study.add_trial(
                        optuna.trial.create_trial(
                            params=params,
                            distributions=candidate_trial.distributions,
                            value=s_obj,
                            user_attrs={
                                "candidate_rank": rank,
                                "seed": s,
                                "best_val_acc": res.get("best_val_acc"),
                                "test_acc_at_best_val": res.get("test_acc"),
                                "stage": 2,
                                "stage1_trial": candidate_trial.number,
                            },
                        )
                    )
            except Exception as e:
                LOGGER.error("Stage 2 run failed on seed %d with error: %s", s, e)
                seed_scores.append(float("inf") if is_min else float("-inf"))

        valid_scores = [sc for sc in seed_scores if sc is not None and np.isfinite(sc)]
        if valid_scores:
            mean_score = float(np.mean(valid_scores))
            std_score = float(np.std(valid_scores, ddof=1)) if len(valid_scores) > 1 else 0.0
        else:
            mean_score = float("inf") if is_min else float("-inf")
            std_score = 0.0

        if is_min:
            selection_score = mean_score + 0.5 * std_score
        else:
            selection_score = mean_score - 0.5 * std_score

        valid_val_accs = [a for a in val_accs if a is not None]
        mean_val_acc = float(np.mean(valid_val_accs)) if valid_val_accs else None
        valid_test_accs = [a for a in test_accs if a is not None]
        mean_test_acc = float(np.mean(valid_test_accs)) if valid_test_accs else None

        val_acc_str = f"{mean_val_acc:.4f}" if mean_val_acc is not None else "N/A"
        print(
            f"  --> Score (mean {('+' if is_min else '-')} 0.5*std): {selection_score:.4f} "
            f"(mean={mean_score:.4f}, std={std_score:.4f}) | mean_val_acc={val_acc_str}"
        )

        evaluated_candidates.append(
            {
                "stage1_trial": candidate_trial.number,
                "params": params,
                "seed_scores": seed_scores,
                "mean_score": mean_score,
                "std_score": std_score,
                "selection_score": selection_score,
                "mean_val_acc": mean_val_acc,
                "mean_test_acc": mean_test_acc,
            }
        )

    # Sort candidates by selection_score
    evaluated_candidates.sort(key=lambda c: c["selection_score"], reverse=not is_min)
    best_candidate = evaluated_candidates[0]

    study.set_user_attr("stage2_verified_best_params", best_candidate["params"])
    study.set_user_attr("stage2_rankings", evaluated_candidates)
    if stage2_study is not None:
        study.set_user_attr("stage2_study_name", stage2_study.study_name)

    print("\n" + "=" * 70)
    print(" Stage 2 Verification Final Rankings")
    print("=" * 70)
    for idx, c in enumerate(evaluated_candidates, 1):
        v_acc = f"{c['mean_val_acc']:.4f}" if c["mean_val_acc"] is not None else "N/A"
        print(
            f"  #{idx} Stage 1 #{c['stage1_trial']} | Score: {c['selection_score']:.4f} "
            f"| Mean: {c['mean_score']:.4f} ± {c['std_score']:.4f} | Val Acc: {v_acc} "
            f"| Params: {c['params']}"
        )
    print(f"\nWinner: Stage 1 Trial #{best_candidate['stage1_trial']} with params: {best_candidate['params']}\n")

    return {
        "best_params": best_candidate["params"],
        "best_candidate": best_candidate,
        "all_candidates": evaluated_candidates,
    }


def best_config_path(
    dataset: str, test_domain: str | None = None, variant: str = "", skew_mode: str = "unidirectional"
) -> Path:
    """``configs/best_<dataset>[_<test_domain>].json`` in the repository (hyperparameters tuned per held-out domain).

    A ``variant`` (:func:`config_variant`) adds ``_<variant>[_<skew_mode>]``, so e.g. CelebA embeddings and
    end-to-end runs, or different skew modes, never share tuned hyperparameters.
    """
    suffix = f"_{test_domain}" if test_domain else ""
    if variant:
        suffix += f"_{variant}" + (f"_{skew_mode}" if skew_mode != "unidirectional" else "")
    return Path(__file__).resolve().parent.parent / "configs" / f"best_{dataset}{suffix}.json"


def update_best_config_file(
    config_path: str | Path,
    method: str,
    params: dict[str, Any],
) -> None:
    """Update or create a JSON config file with verified best parameters for a method."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    current_data = {}
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                current_data = json.load(f)
        except Exception as e:
            LOGGER.warning("Could not read existing config at %s (%s), writing fresh file.", path, e)
    current_data[method] = params
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current_data, f, indent=2)
    LOGGER.info("Saved best configuration for '%s' to %s", method, path)
    print(f"Updated best config file: {path} (method '{method}')")
