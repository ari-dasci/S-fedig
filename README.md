# FedIG: Federated Domain Generalization via Invariances

JAX and Flax NNX implementation of **FedIG** (Federated Domain Generalization via Invariances) together with four baselines and six domain generalization benchmarks.

Client forward passes, loss evaluations, and backpropagation are vectorized across clients via `jax.vmap` and a single VJP per communication round, paired with Grain/ArrayRecord data loading, on-device augmentation, and `lax.scan` round fusion.

---

## Methods

| Identifier | Method | Summary |
|---|---|---|
| `fedig` | **FedIG** | Closed-form $\chi^2$-KKT dual reweighting with bounded simplex projection $\Delta_K(\lambda_{\min})$ and momentum blending |
| `fedavg` | **FedAvg** | Uniform average of client gradients |
| `fedsr` | **FedSR** | Representation regularization with L2-norm and conditional mutual information penalties |
| `fediir` | **FedIIR** | Inter-client invariant risk regularization via second-order gradient alignment |
| `vrex` | **V-REx** | Centralized risk extrapolation with environmental loss variance penalty ($\text{ddof}=1$) |

## Datasets

| Identifier | Benchmark | Protocol |
|---|---|---|
| `pacs` | **PACS** | DomainBed leave-one-domain-out (4 domains, 7 classes, 20% training-domain val holdout) |
| `vlcs` | **VLCS** | DomainBed leave-one-domain-out (4 domains, 5 classes, 20% training-domain val holdout) |
| `waterbirds` | **Waterbirds** | Binary spurious-correlation benchmark with extreme `Beta(0.5, 0.5)` client skew |
| `civil_comments` | **CivilComments** | 16 single-identity × toxicity groups, leave-one-group-out on frozen DistilBERT [CLS] embeddings |
| `irm_prob_colored_mnist` | **Colored MNIST** | Binary digits with inverted environment colouring (0.25 label noise) |
| `synth01` | **synth01** | Latent-controlled Blender shapes analogue of Colored MNIST (cube/sphere, 0.20 label noise) |

See [docs/datasets.md](docs/datasets.md), [docs/methods.md](docs/methods.md), [docs/synth01.md](docs/synth01.md), and [docs/architecture.md](docs/architecture.md) for full details.

---

## Installation

Using [`uv`](https://github.com/astral-sh/uv):

```bash
git clone <repo-url> fedig
cd fedig
uv sync
```

Optional extras:
- `uv sync --extra text` — `tokenizers` for extracting CivilComments DistilBERT embeddings.
- `uv sync --extra report` — `duckdb` for reproducing paper tables and accuracy-on-the-line figures.

---

## Dataset Preparation

Set a default storage directory with `DATA_DIR` (or pass `--data-dir` to any command):

```bash
export DATA_DIR=./data
```

Download benchmarks:

```bash
# Download all downloadable datasets (MNIST, PACS, VLCS, Waterbirds, CivilComments)
uv run python scripts/data/download_datasets.py --data-dir "$DATA_DIR"

# Or download a single dataset
uv run python scripts/data/download_datasets.py --dataset pacs --data-dir "$DATA_DIR"
```

Convert DomainBed datasets to ArrayRecord bundles (fast path for training):

```bash
uv run python scripts/data/convert_pacs_to_arrayrecord.py --data-dir "$DATA_DIR/PACS" --test-domain all
uv run python scripts/data/convert_vlcs_to_arrayrecord.py --data-dir "$DATA_DIR/VLCS" --test-domain all
```

Extract frozen backbone embeddings:

```bash
# Waterbirds (ResNet-50, JAX)
uv run python scripts/data/extract_embeddings.py --dataset waterbirds --data-dir "$DATA_DIR"

# CivilComments (DistilBERT [CLS], JAX)
uv run --extra text python scripts/data/extract_embeddings.py --dataset civil_comments --data-dir "$DATA_DIR"

# Optional frozen ResNet-18 embeddings for PACS / VLCS
uv run python scripts/data/extract_embeddings.py --dataset pacs --data-dir "$DATA_DIR" --test-domain all
```

Render and pack `synth01` (requires Blender or `bpy`):

```bash
uv run --script scripts/data/render_blender_shapes.py --n 5000
uv run python scripts/data/convert_blender_shapes.py
```

---

## Usage

### Single Run

All methods share `main.py` (run with `--help` for all options):

```bash
# FedIG on Colored MNIST
uv run python main.py --method fedig --dataset irm_prob_colored_mnist --model simple_cnn --rounds 100

# FedIG on PACS (held-out domain: sketch) with pretrained ResNet-18
uv run python main.py --method fedig --dataset pacs --test-domain sketch --pretrained --rounds 200

# FedAvg baseline
uv run python main.py --method fedavg --dataset pacs --model resnet18 --clients 3 --rounds 200

# Centralized V-REx baseline
uv run python main.py --method vrex --dataset pacs --model resnet18 --epochs 200
```

### Optuna Sweeps

```bash
# Single method sweep
uv run python -m sweeps.sweep --method fedig --dataset pacs --n-trials 40 --rounds 5120

# Multi-method / multi-dataset sweeps
uv run python scripts/run/run_all_sweeps.py \
    --methods fedig,fedavg,fedsr,fediir,vrex \
    --datasets pacs,vlcs,waterbirds,irm_prob_colored_mnist,synth01 \
    --n-trials 30
```

### Export Best Configs & Multi-Seed Evaluation

Pass the same study-defining flags used for the sweep:

```bash
uv run python scripts/run/export_best_configs.py --datasets pacs --test-domain cartoon --rounds 5120 --metric val_acc
uv run python scripts/run/run_best_configs.py \
    --methods fedig,fedavg,fedsr,fediir,vrex \
    --datasets pacs \
    --test-domain cartoon \
    --seeds 0,1,2,3,4,5,6,7,8,9 \
    --rounds 5120 \
    --metric val_acc
```

### Leave-One-Domain-Out Pipelines

```bash
# PACS / VLCS / CivilComments (convert/extract -> sweep -> export -> seeds)
DATASET=pacs ./scripts/run/run_domainbed_loo.sh
DATASET=vlcs ./scripts/run/run_domainbed_loo.sh
DATASET=civil_comments ./scripts/run/run_domainbed_loo.sh

# All 16 CivilComments groups held out
./scripts/run/run_civil_comments_all_domains.sh
```

### Paper Analysis & Tables

```bash
# Dump W&B runs, build DuckDB tables, and plot accuracy-on-the-line figures
uv run python scripts/analysis/paper_report/dump_wandb.py --out results/paper
uv run --extra report python scripts/analysis/paper_report/build.py --out results/paper
uv run --extra report python scripts/analysis/paper_report/plot_line.py --out results/paper

# synth01 counterfactual latent attribution (see docs/synth01.md)
uv run python scripts/data/render_blender_shapes.py --probe 1000
uv run python scripts/analysis/synth01_latents.py pack
uv run python scripts/analysis/synth01_latents.py run --seeds 0,1,2,3,4
uv run --with pandas --with matplotlib python scripts/analysis/synth01_latents.py analyze
uv run python scripts/analysis/synth01_nuisance_bins.py
```

---

## Development & Tests

```bash
uv run pytest                 # unit tests (CPU)
uv run ruff check .           # lint
uv run ruff format --check .  # format check
```

---

## Repository Structure

```
.
├── main.py                              # Unified CLI entry point (all 5 methods)
├── fedig/
│   ├── cli.py                           # Shared CLI options -> ExperimentConfig
│   ├── config.py                        # ExperimentConfig dataclass and dataset defaults
│   ├── logging.py                       # Weights & Biases logging wrapper
│   ├── optim/simplex.py                 # Bounded simplex projection and KKT solver
│   ├── models/                          # simple_cnn, resnet (18/50), mlp, distilbert, fedsr_model
│   ├── methods/                         # base, fedig, fedavg, fedsr, fediir, vrex
│   ├── data/                            # Grain/ArrayRecord pipeline, augmentation, 6 dataset loaders
│   └── training/                        # builders, fused lax.scan step, evaluation, runner
├── sweeps/
│   ├── common.py                        # Optuna helpers, study naming, config export paths
│   └── sweep.py                         # Search spaces and Optuna sweep runner
├── scripts/
│   ├── data/                            # Download, ArrayRecord conversion, embedding extraction, synth01 renderer
│   ├── run/                             # Sweep/seed runners, LOO pipelines, H100 profiler
│   └── analysis/                        # synth01 latent attribution and paper_report (DuckDB + plots)
├── docs/                                # architecture.md, datasets.md, methods.md, synth01.md
└── tests/                               # Unit and smoke tests
```
