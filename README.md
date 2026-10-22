# FedIG: Federated Domain Generalization via Invariances

High-performance federated domain generalization framework rewritten in **JAX** and **Flax NNX**.

FedIG replaces the legacy PyTorch architecture with a vectorized, device-agnostic execution pipeline that leverages `jax.vmap` across clients and environments, achieving orders-of-magnitude faster communication rounds while eliminating PyTorch DataLoader IPC overhead.

---

## Key Features

- **JAX & Flax NNX Vectorization**: Client forward passes, loss evaluations, and backpropagation are fully vectorized across clients via `jax.vmap`, enabling concurrent client simulation within unified compute kernels.
- **Robust Bounded Simplex Projection**: Implements exact closed-form $\chi^2$-KKT dual reweighting $\lambda_k^* = \frac{1}{K} + \frac{R_k - \bar{R}}{2\mu K}$ with projection onto the bounded simplex $\Delta_K(\lambda_{\min}) = \{p : \sum p_i = 1, p_i \ge \lambda_{\min}\}$ and momentum blending.
- **Pruned Hyperparameters**: Pruned legacy dead configuration options, focusing strictly on relevant variables tuned with Optuna.
- **Implemented Baselines**:
  - `fedig`: Federated Domain Generalization via Invariances (formerly AFLREx / FedDoGI / FedDACI).
  - `fedavg`: Classical Federated Averaging baseline.
  - `fedsr`: Federated Representation Disentanglement with L2-norm and conditional mutual information regularization.
  - `fediir`: Federated Invariant Inter-client Risk minimization (second-order client penalty matching).
  - `vrex`: Centralized Risk Extrapolation baseline with sample variance penalization ($\text{ddof}=1$).
- **Supported Datasets**:
  - **PACS** (Photo, Art Painting, Cartoon, Sketch)
  - **VLCS** (VOC2007, LabelMe, Caltech101, SUN09)
  - **Waterbirds** (Spurious correlation benchmark with Beta client skew)
  - **IRM Probabilistic Colored MNIST** ($e_0=0.2, e_1=0.1$, test $e=0.9$, label flip 0.25)
- **Zero-I/O In-Memory Vectorized Data Loaders**: Contiguous NumPy batch slicing directly yields batches of shape $(K, B, H, W, C)$ and $(K, B)$ ready for JAX JIT kernels.
- **Configurable Dataset Storage & Automation**: No hardcoded paths; supports `--data-dir`, `DATA_DIR` env vars, and automated dataset downloading (`download_datasets.py`).
- **Cluster & CPU Compatibility**: Device-agnostic code automatically executes on CPU for local development/testing and scales seamlessly to GPU on SLURM clusters.
- **Pure W&B Logging**: Clean experiment tracking with Weights & Biases; legacy TensorBoard dependencies removed.

---

## Installation

Using [`uv`](https://github.com/astral-sh/uv):

```bash
git clone <repo-url> fedig
cd fedig
uv sync
```

---

## Dataset Preparation

Datasets can be automatically downloaded and extracted using the downloader script:

```bash
# Download all supported datasets to ./data
uv run python scripts/download_datasets.py --data-dir ./data

# Or download a specific dataset (e.g. PACS)
uv run python scripts/download_datasets.py --dataset pacs --data-dir ./data

# Generate synthetic mock data for offline smoke testing
uv run python scripts/download_datasets.py --dataset all --data-dir ./data --mock
```

You can also set the default dataset directory via environment variable:
```bash
export DATA_DIR=~/datasets
```

---

## Usage

### 1. Standalone Training

Run training using `main.py` (all methods) or `scripts/run_federated.py` / `scripts/run_centralized.py`
(all share the options in `fedig/cli.py`; run with `--help`):

```bash
# Run FedIG on IRM Colored MNIST with Simple CNN
uv run python main.py --method fedig --dataset irm_prob_colored_mnist --model simple_cnn --rounds 100

# Run FedIG on PACS (held-out domain: sketch) with an ImageNet-pretrained BatchNorm ResNet-18
uv run python main.py --method fedig --dataset pacs --test-domain sketch --pretrained --rounds 200

# Run FedAvg baseline
uv run python main.py --method fedavg --dataset pacs --model resnet18 --clients 3 --rounds 200

# Run centralized V-REx baseline
uv run python scripts/run_centralized.py --dataset pacs --model resnet18 --epochs 200
```

**PACS protocol (DomainBed).** Leave one domain out; each of the 3 training domains is a client and
holds out 20% (fixed `split_seed`) for a pooled validation split used for model selection; the held-out
domain is the test set in full. Pack it once per test domain for the ArrayRecord fast path:

```bash
uv run python scripts/convert_pacs_to_arrayrecord.py --data-dir <pacs_dir> --test-domain all
```

**Fed-ISIC2019 protocol (leave one center out).** `--test-domain <t>` holds center `t` out as the test set;
the other 5 centers are clients and each holds out a class-stratified 20% for the pooled validation split.
The classes are highly imbalanced, so use balanced accuracy (`--metric val_bal_acc`, logged as
`val/bal_acc` and `test/bal_acc`). Pack one bundle per test center (about 3.5 GB each):

```bash
uv run python scripts/convert_fed_isic2019_to_arrayrecord.py --data-dir <isic_dir> --test-center all
```

Bundles converted with another protocol are detected from their metadata and ignored.

**Training augmentation** runs on the accelerator inside the jitted step (`--augmentation auto|none|domainbed|flamby_isic`):
PACS uses the DomainBed transforms and Fed-ISIC2019 the FLamby transforms (200px random crop for training,
200px center crop for evaluation).

**Round fusion.** `--rounds-per-step N` runs N communication rounds inside one jitted `lax.scan`
(default: the largest divisor of `gcd(eval_every, rounds)` up to 32), so the accelerator is not
idle between rounds. Profile on the GPU with:

```bash
uv run python scripts/profile_h100.py --method fedig --dataset pacs --rounds 64 --rounds-per-step 16
```

### 2. Optuna Hyperparameter Sweeps

Run Bayesian optimization sweeps using Optuna:

```bash
# Sweep FedIG hyperparameters on PACS (same as: uv run python -m sweeps.sweep --method fedig ...)
uv run python scripts/run_sweep.py --method fedig --dataset pacs --n-trials 25 --rounds 100

# Launch sweeps across all algorithms and datasets
uv run python scripts/run_all_sweeps.py --methods fedig,fedavg,fedsr,fediir,vrex --datasets pacs,vlcs,waterbirds,irm_prob_colored_mnist --n-trials 20
```

### 3. Multi-Seed Best Configuration Evaluation

Evaluate tuned configurations across multiple seeds (0-4):

```bash
uv run python scripts/run_best_configs.py --methods fedig,fedavg,fedsr,fediir,vrex --datasets pacs,vlcs --seeds 0,1,2,3,4 --rounds 200
```

---

## Running Tests

Run the complete pytest test suite:

```bash
uv run pytest
```

The suite (simplex projection, models, method equivalence tests, data pipelines, download CLI and CPU
smoke tests) runs on CPU.

---

## Codebase Organization

```
fedig/
├── fedig/
│   ├── cli.py                    # Shared command-line options -> ExperimentConfig
│   ├── config.py                 # ExperimentConfig dataclass and dataset defaults
│   ├── logging.py                # Weights & Biases logging wrapper
│   ├── optim/simplex.py          # Bounded simplex projection and KKT solver
│   ├── models/
│   │   ├── simple_cnn.py         # Small CNN backbone + StandardClassifier head
│   │   ├── resnet.py             # ResNet-18 (BatchNorm default, GroupNorm optional)
│   │   ├── efficientnet.py       # EfficientNet-B0 (GroupNorm)
│   │   ├── mlp.py                # MLP for pre-extracted embeddings
│   │   └── fedsr_model.py        # Probabilistic representation model for FedSR
│   ├── methods/
│   │   ├── base.py               # TrainState, losses, preprocessing, client VJP helper
│   │   ├── fedig.py              # FedIG (adversarial reweighting via chi2-KKT)
│   │   ├── fedavg.py             # Federated Averaging
│   │   ├── fedsr.py              # FedSR (representation regularization)
│   │   ├── fediir.py             # FedIIR (inter-client gradient alignment)
│   │   └── vrex.py               # Centralized V-REx baseline
│   ├── data/
│   │   ├── base.py               # In-memory client source/loader, DatasetSplit
│   │   ├── arrayrecord.py        # ArrayRecord bundle discovery and loading
│   │   ├── fl_datasource.py      # Round-indexed Grain source + record codec
│   │   ├── loader.py             # Grain DataLoader + device prefetcher (fused blocks)
│   │   └── <dataset>.py          # colored_mnist, pacs, vlcs, waterbirds, camelyon17, fed_isic2019
│   └── training/
│       ├── common.py             # Model / optimizer / method builders, fused lax.scan step
│       ├── evaluation.py         # Device-resident evaluation
│       └── runner.py             # Training loop and validation-based model selection
├── sweeps/sweep.py               # Optuna sweeps for every method (registry of search spaces)
├── scripts/                      # CLIs, converters, profiler and batch runners
└── tests/
```
