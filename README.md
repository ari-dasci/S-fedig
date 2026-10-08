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

Run federated training using `main.py` or `scripts/run_federated.py`:

```bash
# Run FedIG on IRM Colored MNIST with Simple CNN
uv run python main.py --method fedig --dataset irm_prob_colored_mnist --model simple_cnn --rounds 100

# Run FedIG on PACS (held-out domain: sketch) with ResNet-18
uv run python main.py --method fedig --dataset pacs --model resnet18 --clients 3 --rounds 200

# Run FedAvg baseline
uv run python main.py --method fedavg --dataset pacs --model resnet18 --clients 3 --rounds 200

# Run centralized V-REx baseline
uv run python scripts/run_centralized.py --dataset pacs --model resnet18 --epochs 200
```

### 2. Optuna Hyperparameter Sweeps

Run Bayesian optimization sweeps using Optuna:

```bash
# Sweep FedIG hyperparameters on PACS
uv run python scripts/run_sweep.py --method fedig --dataset pacs --model resnet18 --n-trials 25 --rounds 100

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

All 35 unit tests (covering simplex projection, models, methods, data pipelines, download CLI, and CPU smoke tests) pass out-of-the-box on CPU.

---

## Codebase Organization

```
fedig/
├── fedig/
│   ├── config.py                 # Dataclass schemas for configurations
│   ├── logging.py                # Weights & Biases logging wrapper
│   ├── optim/
│   │   ├── simplex.py            # Bounded simplex projection and KKT solver
│   │   └── schedulers.py         # Learning rate schedules
│   ├── models/
│   │   ├── simple_cnn.py         # Fast 3-conv CNN backbone
│   │   ├── resnet.py             # ResNet-18 with GroupNorm / LayerNorm
│   │   └── fedsr_model.py        # Disentangled representation model
│   ├── methods/
│   │   ├── base.py               # Abstract federated method base class
│   │   ├── fedig.py              # FedIG (adversarial reweighting via chi2-KKT)
│   │   ├── fedavg.py             # Federated Averaging
│   │   ├── fedsr.py              # FedSR (representation disentanglement)
│   │   ├── fediir.py             # FedIIR (inter-client invariance)
│   │   └── vrex.py               # Centralized V-REx baseline
│   ├── data/
│   │   ├── base.py               # VectorizedClientDataLoader & batch dataclasses
│   │   ├── colored_mnist.py      # IRM Probabilistic Colored MNIST
│   │   ├── pacs.py               # PACS dataset loader
│   │   ├── vlcs.py               # VLCS dataset loader
│   │   └── waterbirds.py         # Waterbirds dataset loader
│   └── training/
│       ├── federated_runner.py   # Outer communication loop for FL
│       └── centralized_runner.py # Centralized training loop for V-REx
├── sweeps/                       # Optuna sweep modules per method
├── scripts/                      # Standalone CLI tools and batch runners
└── tests/                        # Comprehensive unit and integration test suite
```
