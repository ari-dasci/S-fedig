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
1. **Flax NNX Split/Merge + `TrainState`**: `graphdef, params, model_state = nnx.split(model, nnx.Param, ...)` separates the static graph, parameters and non-parameter state (BatchNorm running stats). Methods carry `TrainState(params, model_state, opt_state, method_state)` and implement a pure `step_round(state, x, y, rng) -> (state, metrics)`. Training uses the train-mode graphdef; evaluation uses `method.eval_graphdef` (BatchNorm running averages). Pass `model_state` to `vmap` as an argument (`in_axes=None`), never via closure, or BatchNorm cannot update it.
2. **Pure JAX Vectorization, one VJP per round**: Clients are vectorized with `vmap`; `BaseFederatedMethod.client_vjp` returns per-client losses plus `weighted_grad(w) = sum_k w_k grad loss_k` from a single backward pass, so per-client gradient copies are never materialized and the weights may depend on the losses (FedIG lambdas, V-REx chain rule). BatchNorm stats are averaged uniformly across clients by `server_update`. Never loop over clients in Python.
3. **Round Fusion + Buffer Donation**: [`make_train_step`](fedig/training/common.py) jits a `lax.scan` over `rounds_per_step` rounds with `donate_argnums=(0,)` (whole `TrainState` updated in place). `rounds_per_step` must divide `eval_every` and the number of rounds; metrics come back once per block. All runs go through [`run_training`](fedig/training/runner.py).
4. **Out-of-Core & Zero-Copy Data Loading Philosophy (Google Grain)**:
   - **Inverted Grain Indexing (1 Element = 1 FL Round)**: Never instantiate one `grain.DataLoader` per client. Instead, [`FLRoundDataSource`](file:///home/mariogmarq/Documentos/fedig/fedig/data/fl_datasource.py) implements `__getitem__(round_idx)` to assemble the full cohort tensor of shape `(clients_per_round, batch_size, ...)` for that round. Grain's background workers generate future rounds in parallel.
   - **Index Coalescing & Monotonic NVMe Seeks**: When assembling rounds, sample indices across clients are flattened and monotonically sorted via `np.unique(flat_indices, return_inverse=True)` before disk access, turning scattered random seeks into sequential reads and deduplicating record loads.
   - **Physically Contiguous ArrayRecord Format**: High-volume datasets are stored in Google `ArrayRecord` files accompanied by CSR partition offsets ([`PrecomputedCSRPartitioner`](file:///home/mariogmarq/Documentos/fedig/fedig/data/partitioners.py)). Multiple Grain workers access the exact same memory-mapped index arrays without IPC pickling copies.
   - **Compact `uint8` Ingestion & On-Device Preprocessing**: Images stay raw `uint8` everywhere on the host (dataset loaders, in-memory client sources, ArrayRecord, shared memory) and across PCIe, including fused round blocks and the device-resident eval sets. Never normalize or cast to float on the host. `preprocess_model_input` divides integer inputs by 255 and applies ImageNet normalization inside jit; float inputs are assumed to be already-scaled features (embeddings, synthetic data).
   - **Asynchronous Device Prefetch**: [`H100PrefetchIterator`](fedig/data/loader.py) stacks `rounds_per_step` host rounds into one `(n, C, B, ...)` uint8 block and issues a single `jax.device_put` from a background thread while the accelerator runs the previous block.
   - **On-Device Augmentation**: [`fedig/data/augment.py`](fedig/data/augment.py) implements training augmentation in pure JAX, applied per round inside the fused `lax.scan` (uint8 still crosses PCIe; augmented floats exist only in HBM). `config.augmentation="auto"` selects `domainbed` for PACS and VLCS (RandomResizedCrop(0.7-1) + flip + ColorJitter(0.3x4, random order) + grayscale 0.1) and `flamby_isic` for Fed-ISIC2019 (FLamby albumentations pipeline: scale/rotate/brightness-contrast/flip/shear/RandomCrop(200)/CoarseDropout; eval = CenterCrop(200)). Eval transforms run inside the eval kernel.
   - **Evaluation**: [`prepare_eval_set`](fedig/training/evaluation.py) uploads each split once (full batches as a reshaped view, only the remainder padded); `evaluate` runs one `lax.map` dispatch per split and one host transfer.
5. **Device Agnosticism**: All JAX functions and array operations work seamlessly across CPU (local development/tests) and GPU (remote H100 cluster). Never write hardware-specific assumptions into model or method logic.

---

## 2. Algorithms Implemented

| Algorithm | Identifier | Core Mechanism | Key Hyperparameters |
|---|---|---|---|
| **FedIG** | `fedig` | Closed-form $\chi^2$-KKT dual solver with bounded simplex projection $\Pi_{\Delta_K(\lambda_{\min})}$ and momentum reweighting | `mu`, `lambda_min`, `beta` (sweeps fix `use_projection=True`) |
| **FedAvg** | `fedavg` | Uniform average of client gradients (FedSGD) | `learning_rate`, `optimizer`, `weight_decay` (swept for every method) |
| **FedSR** | `fedsr` | Disentangled representations using L2-norm penalty and conditional mutual information (CMI) upper bound | `l2r_coeff`, `cmi_coeff`, `z_dim` |
| **FedIIR** | `fediir` | Inter-client invariant risk penalization using second-order classifier gradient matching | `gamma` |
| **V-REx** | `vrex` | Centralized risk extrapolation with environmental loss variance penalty ($\text{ddof}=1$) | `variance_weight` |

Weight decay is applied by `build_optimizer` for every method as coupled L2 (`2 * weight_decay * params` added to the aggregated gradient before the optimizer).

**Schedule, clipping, annealing** (shared options in `fedig/cli.py`, one optimizer update per round):
- `--lr-schedule` defaults to `cosine`: linear warmup from 0 over `--warmup-rounds`, then decay to 0 at `--lr-decay-rounds`, which defaults to all rounds. `constant` with no warmup is exactly the old constant-LR optimizer. Every study and best config tuned before Nov 2026 used it.
- `--grad-clip-norm` clips the aggregated gradient's global norm before weight decay.
- `--penalty-anneal-rounds N` (FedIG, V-REx) trains without the penalty for N rounds, as the IRM / V-REx code does. FedIG uses uniform lambdas (exactly FedAvg), with the momentum state kept uniform. V-REx uses weight 1, then the full weight with the objective divided by it.
- `TrainState.step` counts rounds.
- These settings name studies and best configs (`schedule_variant` in `sweeps/common.py`: `cos`, `wu<N>`, `dec<N>`, `clip<v>`, `anneal<N>`). A constant LR adds nothing, so older configs are found only with `--lr-schedule constant`.
- Colored MNIST `test_env` export writes `lr_decay_rounds` (the sweep's horizon) next to the truncated `rounds`, so seeds stop at `best_round` on the sweep's schedule.

### Models
- **ResNet-18** uses BatchNorm by default (`norm_type="group_norm"` available); `freeze_bn` keeps running statistics during training (DomainBed style). Pretrained loading maps conv kernels and BN affine + running stats. The ImageNet 7x7/s2 + maxpool stem is used when pretrained or `image_size >= 128`; smaller inputs use a 3x3/s1 stem. `remat` is opt-in.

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
  - *Evaluation protocol (DomainBed)*: leave one domain out; each training domain is one client and contributes a 20% holdout (`domainbed_holdout`, fixed by `split_seed`, independent of the training seed and of the test domain) to a pooled validation split used for model selection; the held-out domain is the full test set.
  - *High-Performance ArrayRecord Mode*: `pacs_<test>_{train,val,test}.arrayrecord` + `pacs_<test>_partition.npz` written by `scripts/convert_pacs_to_arrayrecord.py --test-domain all`. The partition metadata records `protocol`, `test_domain`, `image_size`, `val_fraction` and `split_seed`; bundles that do not match are skipped by `find_arrayrecord_bundle`.
  - *Image Directory Fallback*: Automatically reads legacy extracted folder structure `<domain>/<class>/*.jpg`.
- **FED-ISIC2019**: 6 clinical centers, 8 classes (`MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`). Downloaded from Hugging Face `flwrlabs/fed-isic2019`.
  - *Evaluation protocol (leave-one-center-out)*: `--test-domain <t>` holds center `t` out in full for testing; the other five centers are clients and each contributes a class-stratified 20% holdout (`center_holdout`, fixed by `split_seed`, independent of the training seed and of `t`) to the pooled validation split. Classes are very imbalanced (center 5 is 80% NV, center 1 94%), so report and select on balanced accuracy (`val_bal_acc`, `test_bal_acc`), as FLamby does.
  - *Architecture & Loss*: ResNet-18 backbone (default, with optional ImageNet pretraining; EfficientNet-B0 also supported), paired with FLamby's 8-class weighted focal loss ($\gamma=2.0$).
  - *High-Performance ArrayRecord Mode*: `fed_isic2019_center<t>_{train,val,test}.arrayrecord` + `fed_isic2019_center<t>_partition.npz` written by `scripts/convert_fed_isic2019_to_arrayrecord.py --test-center all` (about 3.5 GB per center). The partition metadata records `protocol`, `test_center`, `image_size`, `preprocess`, `val_fraction` and `split_seed`; bundles that do not match are skipped.
  - *Preprocessing*: FLamby short-side resize to 224 (aspect kept; the HF images already are 224x{224,298,337}) then a centred 224x224 crop (`resize_short_side_center_crop`), so eval CenterCrop(200) matches FLamby exactly. Partitions record `preprocess="short_side_center_crop"`; older squashed bundles are skipped.
- **VLCS**: 4 domains (`Caltech101`, `LabelMe`, `SUN09`, `VOC2007`), 5 classes. Downloaded from the DomainBed release on Hugging Face (`PTeterwak/DomainBed_OOP`, `all/VLCS.tar.gz`, 3.8 GB, 10,729 images).
  - Same DomainBed protocol, 224x224 default, `domainbed` augmentation and loader code as PACS: both are a `DomainBedSpec` in [`fedig/data/domainbed.py`](fedig/data/domainbed.py). Domain names are case-insensitive (`--test-domain voc2007`); the canonical name is stored in the bundle metadata.
  - *High-Performance ArrayRecord Mode*: `vlcs_<test_lower>_{train,val,test}.arrayrecord` + `vlcs_<test_lower>_partition.npz` written by `scripts/convert_vlcs_to_arrayrecord.py --test-domain all` (or `download_datasets.py --dataset vlcs --to-arrayrecord`).
  - Leave-one-domain-out pipeline for both: `DATASET=vlcs ./scripts/run_domainbed_loo.sh` (`run_pacs_loo.sh` = `DATASET=pacs`).
- **Covid-CXR** (`covid_cxr`, Salaudeen et al., TMLR 2025): 5 COVID-19 chest X-ray sources = domains (`cov_caldas`, `covid_chestxray`, `covid_gr`, `covid_qu_ex`, `polcovid`), 2 classes (COVID-19 positive vs. everything else). The same DomainBed protocol and code as PACS / VLCS (`COVID_CXR_SPEC` in [`fedig/data/covid_cxr.py`](fedig/data/covid_cxr.py), 4 clients, ResNet-18, `domainbed` augmentation, selection on `val_acc`, balanced accuracy logged). Salaudeen et al. report an inverse ID/OOD correlation when `covid_chestxray` or `covid_qu_ex` is held out, so `DATASET=covid_cxr ./scripts/run_domainbed_loo.sh` runs only those two.
  - *Download*: `SYNAPSE_AUTH_TOKEN=... uv run python scripts/download_datasets.py --dataset covid_cxr [--to-arrayrecord]` fetches the five sources over plain HTTPS (GitHub archive / release, public Kaggle URL, Figshare API, Synapse REST with a personal access token for POLCOVID; a source that fails is skipped) into `data/covid_cxr_raw/<domain>`, then prepares and optionally packs them. `scripts/prepare_covid_cxr.py` normalizes them into `<root>/<domain>/<negative|positive>/*.png` (8-bit grayscale, longest side 256; DICOMs: modality LUT, 0.5-99.5% percentile scaling (stored display windows are inconsistent across hospitals), MONOCHROME1 inverted; `uv run --extra prep` for `pydicom` and its JPEG-Lossless decoders). Each source is a folder read by its adapter or a `path,label` CSV manifest, passed as `--<domain>` or found in `data/covid_cxr_raw/<domain>`. `covid_chestxray` keeps the frontal X-rays of `metadata.csv` (782, as in the paper); Cov-Caldas the frontal MIDS PNGs (16-bit, 3,767; paper 3,935); COVID-QU-Ex uses the "Lung Segmentation Data" Train + Test images (28,503, as in the paper; `kagglehub` downloads it without credentials). The paper's file list is not public, so other source sizes differ from theirs, and COVID-QU-Ex contains Cohen's images (the paper keeps that overlap too). Then `scripts/convert_covid_cxr_to_arrayrecord.py --test-domain covid_chestxray,covid_qu_ex`.
  - *Frozen backbone* (all DomainBed datasets): `--input-mode embeddings` trains the `mlp` head (512 -> 512 + LayerNorm + ReLU -> classifier; FedSR's Gaussian layer on top of it) on frozen ImageNet ResNet-18 features, `<name>_<test>_resnet18.npz` written next to each bundle by `scripts/extract_embeddings.py --dataset <name> --test-domain ...` (same split and client offsets as the bundle, no augmentation). It mirrors Salaudeen et al.'s `transfer=True` models, the ones that drive their inverse correlation on Covid-CXR. Names get an `embeddings` suffix; `INPUT_MODE=embeddings ./scripts/run_domainbed_loo.sh` adds the `extract` stage.
- **CivilComments** (`civil_comments`, Salaudeen et al. App. C.10): the WILDS comments (HF mirror `pietrolesci/civilcomments-wilds`, splits pooled) that mention exactly one of 8 identities, in 16 groups `<identity>_<toxic|nontoxic>` (paper order: Env 2i = toxic, 2i + 1 = non-toxic; 125,392 comments, 608 to 27,740 per group; toxic = toxicity >= 0.5). Leave one group out, the other 15 are clients with the DomainBed 20% holdout (`domainbed_holdout`) pooled into validation; `--test-domain` takes a group name or `env<k>` (default `male_nontoxic` = Env 1, the paper's inverse line, R = -0.47). The group fixes the label: every client holds one class and test accuracy is the held-out class's recall, so the paper's inverse lines (all non-toxic groups) and positive lines (all toxic groups) reflect how often a model predicts "toxic". Report that with any result.
  - *Features*: frozen `distilbert-base-uncased` [CLS] (768-d, at most 512 tokens) from [`fedig/models/distilbert.py`](fedig/models/distilbert.py), a Flax NNX port checked against transformers (`tests/test_distilbert.py`, 4e-6 on the real weights); the `tokenizers` package (`uv run --extra text`), length buckets 64/128/256/512 (the mask keeps [CLS] unchanged). `scripts/download_datasets.py --dataset civil_comments`, then `uv run --extra text python scripts/extract_embeddings.py --dataset civil_comments` writes `civil_comments_distilbert.npz`; training uses the `mlp` head (input mode is always `embeddings`). `DATASET=civil_comments ./scripts/run_domainbed_loo.sh` (extract, sweeps, seeds for `male_nontoxic` and `male_toxic`).
  - *Our split: `male_toxic` (Env 0) held out*, chosen after the runs because accuracy is not on the line there (paper +0.28; ours -0.59 on pooled val acc, +0.09 on val balanced acc over all checkpoints, negative within 4 of 5 methods). The training male comments are all non-toxic, so the test measures whether a method avoids the "male => non-toxic" shortcut. Report `male_nontoxic` too (the paper's headline; FedIG +4.4 over FedAvg there, tied with V-REx / FedIIR). Results (10 seeds, at the best-val checkpoint, val balanced acc / toxic recall): FedAvg 77.7 / 31.9, **FedIG 76.6 / 66.4**, FedSR 77.9 / 29.5, FedIIR 78.2 / 35.8, V-REx 77.7 / 40.6. FedIG's gain is not a threshold shift: its `female_toxic` / `female_nontoxic` validation recall (75.6 / 76.1) matches FedAvg's (72.8 / 76.0).
- **Waterbirds**: Binary classification with spurious correlation background and Beta client skew.
- **Spurious-correlation benchmarks (CelebA, Spawrious)** share [`fedig/data/spurious.py`](fedig/data/spurious.py). Two input modes (`config.input_mode`, `auto` = `embeddings` for these datasets):
  - *embeddings*: frozen ImageNet ResNet-50 features + MLP head (the Waterbirds protocol), from `scripts/extract_embeddings.py`. It runs in **JAX** (`ResNet50Backbone`, torchvision `IMAGENET1K_V2` weights via `timm/resnet50.tv2_in1k`, parity-tested in `tests/test_resnet50.py`). Never install CUDA torch: it breaks the JAX install; the old torch Waterbirds script is CPU-only.
  - *images*: fine-tuned `resnet50` (pretrained torchvision V2 weights, linear head, optional `--remat`; `resnet50_v1` loads the original IMAGENET1K_V1 weights of DomainBed / the Spawrious paper via `timm/resnet50.tv_in1k`, much less robust than V2), about 128 images per round (CelebA 15 x 8, Spawrious 2 x 64); one uint8 ArrayRecord bundle written once by the converter. The seed-dependent client partition is computed at load time and cached as `<prefix>_partition_<tag>.npz` (CSR) next to the bundle; never rewrite records per seed.
  - Clients use `beta_skew_partition` ([`fedig/data/partitioners.py`](fedig/data/partitioners.py)), the group-agnostic version of `partition_waterbirds_indices` (bit-identical for Waterbirds groups).
  - Study / best-config names add `config_variant` (input mode, Spawrious partition, selection start) so embedding and end-to-end runs never share tuned hyperparameters.
  - Model selection only considers evaluations from 50% of training on (`selection_start_fraction`, default 0.5 for these datasets, 0 elsewhere): a near-chance early model scores ~50% WGA on CelebA and would otherwise be selected over ERM.
  - Sweep them with `--pruner nop`: Hyperband (the single-stage default) prunes at the first evaluation, where WGA is uninformative.
- **CelebA**: `Blond_Hair` vs `Male`, g = 2y + a, aligned groups (non-blond male, blond female); official splits from HF `flwrlabs/celeba` parquet. Group DRO preprocessing (center crop 178, resize). Selection on validation WGA. Default 15 clients. `--skew-mode groups` makes each of the 4 groups one client (4 clients): FedIG's client-level worst case then spans the Group DRO set, and uniform FedAvg becomes group-balanced ERM, a much stronger baseline than ERM. `scripts/convert_celeba_to_arrayrecord.py` writes `celeba_{train,val,test}.arrayrecord` + `celeba_partition.npz` (groups).
- **Spawrious**: `--test-domain` is the benchmark (`o2o_{easy,medium,hard}`, `m2m_{easy,medium,hard}`; default `o2o_hard`). The authors' full release is packed once (`spawrious_train.arrayrecord` + per-record class/location/folder/rank); `build_spawrious` reproduces upstream `build_combination` (files in sorted order). `env_partition="official"` splits the two environments into `num_clients // 2` clients each (2 = original); `"beta_skew"` pools them and skews (class, source) groups. Validation is a fixed 20% holdout per environment (`val_source=train_domain`), or `val_source=test_holdout`: a fixed, disclosed 5% of the test environment, removed from the reported test set and selected on accuracy (it carries no group ids). The metric is test accuracy, plus WGA over class x location. Selection protocols: `--metric val_loss` (no peeking) and test holdout / CelebA official val WGA. `--label-noise p` flips a fraction p of the training-environment labels (train + its validation holdout) to a random other class, fixed per record by `split_seed` (`noisy_labels` in `spurious.py`; applied through `FLRoundDataSource(label_map=...)`, records are never rewritten); test and the test holdout stay clean. Names get `-noise25`.
- **IRM Probabilistic Colored MNIST**: Binary digit classification with inverted environment coloring and 0.25 label noise, `simple_cnn` by default. Validation groups 0 / 1 are the 20% env holdouts. `--val-source test_env` is the protocol we report, disclosed in the paper: the IRM / V-REx rule (`reproduce_paper_results.sh` of the IRM repository), which picks hyperparameters and the round on `min(env 0, env 1, test)` (`val_wga` with the whole test environment as group 2; the test split stays complete). As there, the choice is made once: `export_best_configs` writes the winning trial's `best_round` as `rounds` (`epochs` for V-REx), and `run_best_configs` trains fresh seeds to that round and reports the last evaluation (`final_test_acc`, env accuracies), never a per-seed checkpoint. Differences from the paper to disclose: 20% env holdouts instead of training accuracy, the 60k / t10k digits instead of 50k / 10k of the training set, `simple_cnn` on 28x28 minibatches instead of an MLP on 14x14 full batches, no penalty annealing, and more candidate rounds. The other selection metrics stay test-free. Sweep with `--val-source test_env --metric val_wga --rounds 5000 --eval-every 100 --batch-size 1024 --precision float32 --pruner nop --n-trials 40 --sobol-trials 33` through `scripts/run_all_sweeps.py`, then pass the same study-defining flags to `scripts/export_best_configs.py` and `scripts/run_best_configs.py`.

### Dataset Utilities & Scripts:
- **DomainBed-style datasets** are listed once in `fedig/config.py` (`DOMAINBED_DATASETS`, `DOMAINBED_NUM_DOMAINS`, `DEFAULT_TEST_DOMAIN`) and dispatched through `fedig.data.DOMAINBED_SPECS`: a new one needs a `DomainBedSpec` module, those entries, a converter script and a `run_domainbed_loo.sh` case.
- **Benchmark options** (`--input-mode`, `--env-partition`, `--val-source`, `--test-holdout-fraction`, `--label-noise`, `--remat`) are defined once in `fedig/cli.py` (`add_benchmark_args` / `benchmark_kwargs`, `BENCHMARK_FIELDS`) and shared by the runner, sweeps, export and `run_best_configs`: a new option goes there and in `ExperimentConfig` only.
- **Sweeps**: `sweeps/sweep.py` holds one `SearchSpace` per method in `SEARCH_SPACES`; `sweeps/<method>_sweep.py` are thin wrappers kept for existing job scripts. `--fixed-lr` / `--fixed-optimizer` hold the learning rate / optimizer constant (e.g. DomainBed's Adam 5e-5) and add `-adam-lr5e-05` to the study, best-config and wandb group names; pass the same flags to `export_best_configs.py` and `run_best_configs.py`. `--sobol-trials N` runs the study's first N of `--n-trials` with a scrambled Sobol sampler, then TPE models them all (default 0: TPE only, whose first 10 trials are random). Optuna's first trial is random, so N = 2^m + 1 gives one balanced Sobol block. A rerun of the study only adds TPE trials; the sampler is not part of the study name.
- **Dataset Download**: `scripts/download_datasets.py` or `./scripts/download_datasets.sh` (supports `--mock` flag for offline tests and `--to-arrayrecord` to automatically repack).
- **Repack to Contiguous ArrayRecord**:
  ```bash
  uv run python scripts/convert_camelyon17_to_arrayrecord.py --data-dir <path_to_camelyon17>
  uv run python scripts/convert_pacs_to_arrayrecord.py --data-dir <path_to_pacs>
  uv run python scripts/convert_vlcs_to_arrayrecord.py --data-dir <path_to_vlcs>
  uv run python scripts/convert_celeba_to_arrayrecord.py --data-dir <path_to_celeba>
  uv run python scripts/convert_spawrious_to_arrayrecord.py --data-dir <path_to_spawrious>
  uv run python scripts/extract_embeddings.py --dataset celeba|spawrious|waterbirds   # JAX, GPU
  uv run python scripts/convert_fed_isic2019_to_arrayrecord.py --data-dir <path_to_fed_isic2019>
  ```
- **H100 Hardware & Pipeline Profiler**:
  ```bash
  uv run python scripts/profile_h100.py --method fedig --dataset camelyon17 --rounds 64 --rounds-per-step 16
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
