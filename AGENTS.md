# Agent Guidelines for FedIG

Federated Domain Generalization via Invariance (FedIG) in **JAX** + **Flax NNX**, data via **Grain** / ArrayRecord. Five methods: `fedig`, `fedavg`, `fedsr`, `fediir`, `vrex`. All runs go through [`run_training`](fedig/training/runner.py).

Details live in `docs/`; read the relevant file before working in that area:

| File | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | TrainState / split-merge, client vmap + single VJP, round fusion, Grain data pipeline, prefetch, on-device augmentation, evaluation |
| [docs/methods.md](docs/methods.md) | Algorithms and hyperparameters, LR schedule / clipping / annealing, bounded simplex projection, models, sweep options |
| [docs/datasets.md](docs/datasets.md) | Every dataset: download, ArrayRecord bundles, split and selection protocols, disclosed differences from papers, CivilComments results |

## Invariants (do not break)

- **No Python loops over clients.** Clients are `vmap`ped; `BaseFederatedMethod.client_vjp` gives per-client losses and `weighted_grad(w)` from one backward pass. Never materialize per-client gradients.
- **Pure `step_round(state, x, y, rng) -> (state, metrics)`** on `TrainState(params, model_state, opt_state, method_state)`. Pass `model_state` to `vmap` as an argument (`in_axes=None`), never via closure. Evaluate with `method.eval_graphdef`.
- **Round fusion**: `make_train_step` scans `rounds_per_step` rounds with the state donated; `rounds_per_step` must divide `eval_every` and the number of rounds.
- **uint8 on the host and across PCIe.** Never normalize or cast images to float on the host; `preprocess_model_input` and augmentation run inside jit.
- **One Grain element = one FL round** (`FLRoundDataSource`). Never one `DataLoader` per client. Never rewrite ArrayRecord records per seed (partitions and label noise are applied at load time).
- **Device agnostic**: code runs on CPU (dev box, tests) and H100. No hardware-specific logic in models or methods.
- **Never install CUDA torch**: it breaks the JAX install. Pretrained backbones (ResNet-50, DistilBERT) are JAX ports.
- **Study names encode the protocol** (schedule variant, `config_variant`, fixed LR / optimizer, noise). Pass the same study-defining flags to sweeps, `scripts/run/export_best_configs.py` and `scripts/run/run_best_configs.py`.
- **New benchmark option** -> `fedig/cli.py` (`add_benchmark_args` / `benchmark_kwargs`, `BENCHMARK_FIELDS`) and `ExperimentConfig` only. **New DomainBed dataset** -> see [docs/datasets.md](docs/datasets.md#adding-things).

Keep this file short: put new detail in the matching `docs/` file and only add a line here if it is a rule every change must respect.

## Development

```bash
uv run pytest                 # unit tests
uv run ruff check .           # lint
uv run ruff format --check .  # format check
```
