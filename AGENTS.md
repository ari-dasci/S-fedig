# Agent Guidelines for FedIG

This document outlines key technical decisions, idioms, and guidelines for maintaining and extending the `fedig` codebase.

---

## 1. Core Architecture & Philosophy

The repository implements Federated Domain Generalization via Invariance (FedIG) in **JAX** and **Flax NNX**.
The original PyTorch implementation suffered from severe I/O and orchestration bottlenecks:
- Multi-process PyTorch `DataLoader` spawning caused thread contention and high IPC latency.
- Client steps were evaluated sequentially in Python for-loops.
- Redundant hyperparameters cluttered experiment configurations.

### Key Architectural Tenets:
1. **Flax NNX Split/Merge**: All models use Flax NNX. In training loops, `graphdef, params = nnx.split(model, nnx.Param)` separates static graph structure from mutable parameters. Inside JIT/vmap kernels, `nnx.merge(graphdef, params)` is used to execute forward passes.
2. **Pure JAX Vectorization**: Parallelism across federated clients is achieved via `jax.vmap(client_step, in_axes=(None, 0, 0))`. Never loop sequentially over clients in Python during a communication round.
3. **Zero-Copy In-Memory Data Loaders with Grain**: Datasets are preloaded or cached in memory as contiguous NumPy arrays. `VectorizedClientDataLoader` is powered underneath by **Grain** (`FederatedClientDataSource`), producing vectorized minibatches into tensors of shape `(num_clients, batch_size, ...)`. Supports Grain prefetching, background reader threads, multi-process workers, and custom transformations without thread contention.
4. **Device Agnosticism**: All JAX functions and array operations work seamlessly across CPU (local development/tests) and GPU (production cluster). Never write hardware-specific assumptions into model or method logic.

---

## 2. Algorithms Implemented

| Algorithm | Identifier | Core Mechanism | Key Hyperparameters |
|---|---|---|---|
| **FedIG** | `fedig` | Closed-form $\chi^2$-KKT dual solver with bounded simplex projection $\Pi_{\Delta_K(\lambda_{\min})}$ and momentum reweighting | `mu`, `lambda_min`, `beta`, `use_projection` |
| **FedAvg** | `fedavg` | Standard federated averaging of client parameter updates | `learning_rate`, `optimizer` |
| **FedSR** | `fedsr` | Disentangled representations using L2-norm penalty and conditional mutual information (CMI) upper bound | `l2r_coeff`, `cmi_coeff`, `z_dim` |
| **FedIIR** | `fediir` | Inter-client invariant risk penalization using second-order classifier gradient matching | `gamma` |
| **V-REx** | `vrex` | Centralized risk extrapolation with environmental loss variance penalty ($\text{ddof}=1$) | `variance_weight` |

---

## 3. Bounded Simplex Projection

The projection onto the bounded simplex:
$$\Delta_K(\lambda_{\min}) = \left\{ p \in \mathbb{R}^K : \sum_{k=1}^K p_k = 1, \; p_k \ge \lambda_{\min} \right\}$$
is implemented in [`fedig.optim.simplex`](file:///home/mariogmarq/Documentos/fedig/fedig/optim/simplex.py) via `project_to_bounded_simplex`.
- Handles infeasibility guardrail: when $K \lambda_{\min} \ge 1.0$, defaults safely to uniform weights $1/K$.
- Employs active-set sorting with rank clipping `rho = jnp.clip(jnp.sum(valid), 1, K)` to strictly eliminate negative index wrapping in JAX.

---

## 4. Dataset Pipelines

All datasets support both automatic discovery, disk caching, and configurable paths via `--data-dir` or `DATA_DIR`:
- **PACS**: 4 domains (`art_painting`, `cartoon`, `photo`, `sketch`), 7 classes.
- **VLCS**: 4 domains (`Caltech101`, `LabelMe`, `SUN09`, `VOC2007`), 5 classes.
- **Waterbirds**: Binary classification with spurious correlation background and Beta client skew.
- **IRM Probabilistic Colored MNIST**: Binary digit classification with inverted environment coloring and 0.25 label noise.

### Downloading Datasets:
Use `scripts/download_datasets.py` or `./scripts/download_datasets.sh`.
Supports `--mock` flag to quickly generate valid mock data for offline tests.

---

## 5. Development & Testing Commands

```bash
# Run all unit tests
uv run pytest

# Run linter
uv run ruff check .

# Run code formatter check
uv run ruff format --check .
```
