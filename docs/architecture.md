# Architecture

The repository implements Federated Domain Generalization via Invariance (FedIG) in **JAX** and **Flax NNX**.
The original PyTorch implementation suffered from severe I/O and orchestration bottlenecks:
- Multi-process PyTorch `DataLoader` spawning caused thread contention, IPC latency, and random disk thrashing.
- Client steps were evaluated sequentially in Python for-loops.
- Redundant hyperparameters and host-side floating-point conversions bottlenecked accelerator usage.

## Training

1. **Flax NNX Split/Merge + `TrainState`**: `graphdef, params, model_state = nnx.split(model, nnx.Param, ...)` separates the static graph, parameters and non-parameter state (BatchNorm running stats). Methods carry `TrainState(params, model_state, opt_state, method_state)` and implement a pure `step_round(state, x, y, rng) -> (state, metrics)`. Training uses the train-mode graphdef; evaluation uses `method.eval_graphdef` (BatchNorm running averages). Pass `model_state` to `vmap` as an argument (`in_axes=None`), never via closure, or BatchNorm cannot update it.
2. **Pure JAX Vectorization, one VJP per round**: Clients are vectorized with `vmap`; `BaseFederatedMethod.client_vjp` returns per-client losses plus `weighted_grad(w) = sum_k w_k grad loss_k` from a single backward pass, so per-client gradient copies are never materialized and the weights may depend on the losses (FedIG lambdas, V-REx chain rule). BatchNorm stats are averaged uniformly across clients by `server_update`. Never loop over clients in Python.
3. **Round Fusion + Buffer Donation**: [`make_train_step`](../fedig/training/common.py) jits a `lax.scan` over `rounds_per_step` rounds with `donate_argnums=(0,)` (whole `TrainState` updated in place). `rounds_per_step` must divide `eval_every` and the number of rounds; metrics come back once per block. All runs go through [`run_training`](../fedig/training/runner.py).
4. **Device Agnosticism**: All JAX functions and array operations work seamlessly across CPU (local development/tests) and GPU (remote H100 cluster). Never write hardware-specific assumptions into model or method logic.

## Data loading (Google Grain, out-of-core, zero-copy)

- **Inverted Grain Indexing (1 Element = 1 FL Round)**: Never instantiate one `grain.DataLoader` per client. Instead, [`FLRoundDataSource`](../fedig/data/fl_datasource.py) implements `__getitem__(round_idx)` to assemble the full cohort tensor of shape `(clients_per_round, batch_size, ...)` for that round. Grain's background workers generate future rounds in parallel.
- **Index Coalescing & Monotonic NVMe Seeks**: When assembling rounds, sample indices across clients are flattened and monotonically sorted via `np.unique(flat_indices, return_inverse=True)` before disk access, turning scattered random seeks into sequential reads and deduplicating record loads.
- **Physically Contiguous ArrayRecord Format**: High-volume datasets are stored in Google `ArrayRecord` files accompanied by CSR partition offsets ([`PrecomputedCSRPartitioner`](../fedig/data/partitioners.py)). Multiple Grain workers access the exact same memory-mapped index arrays without IPC pickling copies.
- **Compact `uint8` Ingestion & On-Device Preprocessing**: Images stay raw `uint8` everywhere on the host (dataset loaders, in-memory client sources, ArrayRecord, shared memory) and across PCIe, including fused round blocks and the device-resident eval sets. Never normalize or cast to float on the host. `preprocess_model_input` divides integer inputs by 255 and applies ImageNet normalization inside jit; float inputs are assumed to be already-scaled features (embeddings, synthetic data).
- **Asynchronous Device Prefetch**: [`H100PrefetchIterator`](../fedig/data/loader.py) stacks `rounds_per_step` host rounds into one `(n, C, B, ...)` uint8 block and issues a single `jax.device_put` from a background thread while the accelerator runs the previous block.
- **On-Device Augmentation**: [`fedig/data/augment.py`](../fedig/data/augment.py) implements training augmentation in pure JAX, applied per round inside the fused `lax.scan` (uint8 still crosses PCIe; augmented floats exist only in HBM). `config.augmentation="auto"` selects `domainbed` for PACS and VLCS (RandomResizedCrop(0.7-1) + flip + ColorJitter(0.3x4, random order) + grayscale 0.1) and `flamby_isic` for Fed-ISIC2019 (FLamby albumentations pipeline: scale/rotate/brightness-contrast/flip/shear/RandomCrop(200)/CoarseDropout; eval = CenterCrop(200)). Eval transforms run inside the eval kernel.
- **Evaluation**: [`prepare_eval_set`](../fedig/training/evaluation.py) uploads each split once (full batches as a reshaped view, only the remainder padded); `evaluate` runs one `lax.map` dispatch per split and one host transfer.

## Profiling

```bash
uv run python scripts/profile_h100.py --method fedig --dataset camelyon17 --rounds 64 --rounds-per-step 16
```
