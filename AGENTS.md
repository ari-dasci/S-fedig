# Agent Guidelines for FedIG

This document outlines key technical decisions, idioms, and guidelines for maintaining and extending the `fedig` codebase.

---

## 1. Core Architecture & Philosophy

The repository implements Federated Domain Generalization via Invariance (FedIG) in **JAX** and **Flax NNX**.
The original PyTorch implementation suffered from severe I/O and orchestration bottlenecks:
- Multi-process PyTorch `DataLoader` spawning caused thread contention, IPC latency, and random disk thrashing.
- Client steps were evaluated sequentially in Python for-loops.
- Redundant hyperparameters and host-side floating-point conversions bottlenecked accelerator usage.

### Key Architectural Tenets:
1. **Flax NNX Split/Merge**: All models use Flax NNX. In training loops, `graphdef, params = nnx.split(model, nnx.Param)` separates static graph structure from mutable parameters. Inside JIT/vmap kernels, `nnx.merge(graphdef, params)` is used to execute forward passes.
2. **Pure JAX Vectorization**: Parallelism across federated clients is achieved via `jax.vmap(client_step, in_axes=(None, 0, 0))`. Never loop sequentially over clients in Python during a communication round.
3. **Buffer Donation (`donate_argnums=(0, 1)`)**: In both [`federated_runner.py`](file:///home/mariogmarq/Documentos/fedig/fedig/training/federated_runner.py) and [`centralized_runner.py`](file:///home/mariogmarq/Documentos/fedig/fedig/training/centralized_runner.py), step updates reuse HBM3 buffers in place without reallocation churn.
4. **Out-of-Core & Zero-Copy Data Loading Philosophy (Google Grain)**:
   - **Inverted Grain Indexing (1 Element = 1 FL Round)**: Never instantiate one `grain.DataLoader` per client. Instead, [`FLRoundDataSource`](file:///home/mariogmarq/Documentos/fedig/fedig/data/fl_datasource.py) implements `__getitem__(round_idx)` to assemble the full cohort tensor of shape `(clients_per_round, batch_size, ...)` for that round. Grain's background workers generate future rounds in parallel.
   - **Index Coalescing & Monotonic NVMe Seeks**: When assembling rounds, sample indices across clients are flattened and monotonically sorted via `np.unique(flat_indices, return_inverse=True)` before disk access, turning scattered random seeks into sequential reads and deduplicating record loads.
   - **Physically Contiguous ArrayRecord Format**: High-volume datasets are stored in Google `ArrayRecord` files accompanied by CSR partition offsets ([`PrecomputedCSRPartitioner`](file:///home/mariogmarq/Documentos/fedig/fedig/data/partitioners.py)). Multiple Grain workers access the exact same memory-mapped index arrays without IPC pickling copies.
   - **Compact `uint8` Ingestion & On-Device Preprocessing**: Raw image batches remain in compact `uint8` through host workers, POSIX shared memory (`shm`), and PCIe transfers, reducing PCIe bandwidth and host RAM by 4x. Casting to `bfloat16` and ImageNet normalization are performed on Tensor Cores inside the `@jax.jit` step function via `preprocess_model_input`.
   - **Asynchronous H100 Double-Buffering**: [`H100PrefetchIterator`](file:///home/mariogmarq/Documentos/fedig/fedig/data/loader.py) wraps loaders with a background device queue, asynchronously pushing batch $t+1$ to GPU HBM via non-blocking `jax.device_put` while the GPU executes round $t$, achieving 99.7% compute-I/O overlap (<0.6 ms stall).
5. **Device Agnosticism**: All JAX functions and array operations work seamlessly across CPU (local development/tests) and GPU (remote H100 cluster). Never write hardware-specific assumptions into model or method logic.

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

All datasets support automatic discovery, disk caching, and configurable paths via `--data-dir` or `DATA_DIR`:
- **CAMELYON17-WILDS**: 5 hospital centers (0, 3, 4 for training clients; 1 for OOD validation; 2 for OOD test), 2 classes.
  - *High-Performance ArrayRecord Mode*: Automatically discovered if `camelyon17_train.arrayrecord` and `camelyon17_partition.npz` exist. Evaluates 15,000+ images/sec on H100.
  - *Parquet Streaming Mode*: Fallback on-the-fly streaming from Hugging Face Parquet shards using [`Camelyon17ParquetSource`](file:///home/mariogmarq/Documentos/fedig/fedig/data/camelyon17.py) with persistent thread pools and lazy arrays ([`LazyParquetArray`](file:///home/mariogmarq/Documentos/fedig/fedig/data/camelyon17.py)).
- **PACS**: 4 domains (`art_painting`, `cartoon`, `photo`, `sketch`), 7 classes. Downloaded directly from Hugging Face `flwrlabs/pacs`.
  - *High-Performance ArrayRecord Mode*: Automatically discovered if `pacs_train.arrayrecord` and `pacs_partition.npz` exist. Out-of-core zero-copy streaming via Grain and asynchronous `H100PrefetchIterator`.
  - *Image Directory Fallback*: Automatically reads legacy extracted folder structure `<domain>/<class>/*.jpg`.
- **FED-ISIC2019**: 6 clinical centers (`0`, `1`, `2`, `3` for training clients; `4` for OOD validation; `5` for OOD test), 8 classes (`MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`). Downloaded from Hugging Face `flwrlabs/fed-isic2019`.
  - *Architecture & Loss*: ResNet-18 backbone (default, with optional ImageNet pretraining; EfficientNet-B0 also supported), paired with FLamby's 8-class weighted focal loss ($\gamma=2.0$).
  - *High-Performance ArrayRecord Mode*: Automatically discovered if `fed_isic2019_train.arrayrecord` and `fed_isic2019_partition.npz` exist.
- **VLCS**: 4 domains (`Caltech101`, `LabelMe`, `SUN09`, `VOC2007`), 5 classes.
- **Waterbirds**: Binary classification with spurious correlation background and Beta client skew.
- **IRM Probabilistic Colored MNIST**: Binary digit classification with inverted environment coloring and 0.25 label noise.

### Dataset Utilities & Scripts:
- **Dataset Download**: `scripts/download_datasets.py` or `./scripts/download_datasets.sh` (supports `--mock` flag for offline tests and `--to-arrayrecord` to automatically repack).
- **Repack to Contiguous ArrayRecord**:
  ```bash
  uv run python scripts/convert_camelyon17_to_arrayrecord.py --data-dir <path_to_camelyon17>
  uv run python scripts/convert_pacs_to_arrayrecord.py --data-dir <path_to_pacs>
  uv run python scripts/convert_fed_isic2019_to_arrayrecord.py --data-dir <path_to_fed_isic2019>
  ```
- **H100 Hardware & Pipeline Profiler**:
  ```bash
  uv run python scripts/profile_h100.py --method fedig --dataset camelyon17 --rounds 30 --precision bfloat16
  ```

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
