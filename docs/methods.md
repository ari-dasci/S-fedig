# Methods, optimization and models

## Algorithms

| Algorithm | Identifier | Core Mechanism | Key Hyperparameters |
|---|---|---|---|
| **FedIG** | `fedig` | Closed-form $\chi^2$-KKT dual solver with bounded simplex projection $\Pi_{\Delta_K(\lambda_{\min})}$ and momentum reweighting | `mu`, `lambda_min`, `beta` (sweeps fix `use_projection=True`) |
| **FedAvg** | `fedavg` | Uniform average of client gradients (FedSGD) | `learning_rate`, `optimizer`, `weight_decay` (swept for every method) |
| **FedSR** | `fedsr` | Disentangled representations using L2-norm penalty and conditional mutual information (CMI) upper bound | `l2r_coeff`, `cmi_coeff`, `z_dim` |
| **FedIIR** | `fediir` | Inter-client invariant risk penalization using second-order classifier gradient matching | `gamma` |
| **V-REx** | `vrex` | Centralized risk extrapolation with environmental loss variance penalty ($\text{ddof}=1$) | `variance_weight` |

Weight decay is applied by `build_optimizer` for every method as coupled L2 (`2 * weight_decay * params` added to the aggregated gradient before the optimizer).

## Schedule, clipping, annealing

Shared options in `fedig/cli.py`, one optimizer update per round:
- `--lr-schedule` defaults to `cosine`: linear warmup from 0 over `--warmup-rounds`, then decay to 0 at `--lr-decay-rounds`, which defaults to all rounds. `constant` with no warmup is exactly the old constant-LR optimizer. Every study and best config tuned before Nov 2026 used it.
- `--grad-clip-norm` clips the aggregated gradient's global norm before weight decay.
- `--penalty-anneal-rounds N` (FedIG, V-REx, FedIIR) trains without the penalty for N rounds, as the IRM / V-REx code does. FedIG uses uniform lambdas (exactly FedAvg), with the momentum state kept uniform. V-REx uses weight 1, then the full weight with the objective divided by it. FedIIR uses gamma 0 (exactly FedAvg), then the full gamma with the objective divided by max(gamma, 1). FedSR has no annealing (its paper has none).
- With annealing, FedIG likewise divides its update by its V-REx-equivalent weight $w = (K-1)/(4\mu K)$ (when $w > 1$) once the penalty is on; the lambdas themselves are unchanged. Without annealing nothing is rescaled.
  - Why: the lambda-weighted gradient jumps by about $w \cdot$ (loss gap) at the switch while Adam's second moment still holds the FedAvg scale, so the steps overshoot for hundreds of rounds.
  - On CMNIST the unscaled update reached 0.46 test against 0.67 rescaled; rescaling with weight decay divided by $w$ (same effective L2) also gave 0.67, so the cause is Adam's moment history, not the L2 scaling.
  - Without momentum or a binding bound, FedIG then takes exactly V-REx's step (`tests/test_methods.py`).
- `TrainState.step` counts rounds.
- These settings name studies and best configs (`schedule_variant` in `sweeps/common.py`: `cos`, `wu<N>`, `dec<N>`, `clip<v>`, `anneal<N>`). A constant LR adds nothing, so older configs are found only with `--lr-schedule constant`.
- Colored MNIST `test_env` export writes `lr_decay_rounds` (the sweep's horizon) next to the truncated `rounds`, so seeds stop at `best_round` on the sweep's schedule.

## Bounded simplex projection

The projection onto the bounded simplex
$$\Delta_K(\lambda_{\min}) = \left\{ p \in \mathbb{R}^K : \sum_{k=1}^K p_k = 1, \; p_k \ge \lambda_{\min} \right\}$$
is implemented in [`fedig.optim.simplex`](../fedig/optim/simplex.py) via `project_to_bounded_simplex`.
- Handles infeasibility guardrail: when $K \lambda_{\min} \ge 1.0$, defaults safely to uniform weights $1/K$.
- Employs active-set sorting with rank clipping `rho = jnp.clip(jnp.sum(valid), 1, K)` to strictly eliminate negative index wrapping in JAX.

## Models

- **ResNet-18** uses BatchNorm by default (`norm_type="group_norm"` available); `freeze_bn` keeps running statistics during training (DomainBed style). Pretrained loading maps conv kernels and BN affine + running stats. The ImageNet 7x7/s2 + maxpool stem is used when pretrained or `image_size >= 128`; smaller inputs use a 3x3/s1 stem. `remat` is opt-in.
- **ResNet-50** (`resnet50`, `resnet50_v1`) and the frozen-feature `mlp` head are used by the spurious-correlation benchmarks; **DistilBERT** features for CivilComments. See [datasets.md](datasets.md).

## Sweeps

`sweeps/sweep.py` holds one `SearchSpace` per method in `SEARCH_SPACES`; `sweeps/<method>_sweep.py` are thin wrappers kept for existing job scripts.
- `DATASET_SEARCH_SPACES` overrides a method's space for one dataset, used only where the penalty scale lies outside the shared ranges (currently Colored MNIST and the synth datasets (synth01, synth01_l, synth02_*) FedIG, V-REx and FedIIR, see [datasets.md](datasets.md#irm-probabilistic-colored-mnist)). Its `defaults` are written to exported configs. The ranges are not part of study names, so changing an override needs a fresh study.
- `--fixed-lr` / `--fixed-optimizer` hold the learning rate / optimizer constant (e.g. DomainBed's Adam 5e-5) and add `-adam-lr5e-05` to the study, best-config and wandb group names; pass the same flags to `export_best_configs.py` and `run_best_configs.py`.
- `--sobol-trials N` runs the study's first N of `--n-trials` with a scrambled Sobol sampler, then TPE models them all (default 0: TPE only, whose first 10 trials are random). Optuna's first trial is random, so N = 2^m + 1 gives one balanced Sobol block. A rerun of the study only adds TPE trials; the sampler is not part of the study name.
- `--resume` counts the study's finished (complete or pruned) trials towards `--n-trials`, so a rerun tops the study up instead of adding `--n-trials` more; failed trials are retried. `run_domainbed_loo.sh` always passes it.
- `--wandb-group G` (sweeps and `run_best_configs.py`) logs every run of a campaign to one W&B group; names become `sweep_<method>_<domain>_trial_<n>` / `seed_<method>_<domain>_seed_<s>` and tags carry the kind, method, `test_<domain>` and trial / seed. It does not change study or best-config names.
