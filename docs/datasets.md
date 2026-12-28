# Datasets and evaluation protocols

All datasets support automatic discovery, disk caching, and configurable paths via `--data-dir` or `DATA_DIR`.

The active benchmarks are:
1. **Colored MNIST** (`irm_prob_colored_mnist`)
2. **PACS** (`pacs`)
3. **VLCS** (`vlcs`)
4. **Waterbirds** (`waterbirds`, extreme `Beta(0.5, 0.5)` partitioning only)
5. **CivilComments** (`civil_comments`)
6. **synth01** (`synth01`)

(`synthetic` is kept only for unit tests.)

## Adding things

- **DomainBed-style datasets** are listed once in `fedig/config.py` (`DOMAINBED_DATASETS`, `DOMAINBED_NUM_DOMAINS`, `DEFAULT_TEST_DOMAIN`) and dispatched through `fedig.data.DOMAINBED_SPECS`: a new one needs a `DomainBedSpec` module, those entries, a converter script and a `run_domainbed_loo.sh` case.
- **Benchmark options** (`--input-mode`, `--val-source`, `--remat`, `--lr-schedule`, `--warmup-rounds`, `--lr-decay-rounds`, `--grad-clip-norm`, `--penalty-anneal-rounds`) are defined once in `fedig/cli.py` (`add_benchmark_args` / `benchmark_kwargs`, `BENCHMARK_FIELDS`) and shared by the runner, sweeps, export and `run_best_configs`: a new option goes there and in `ExperimentConfig` only.

## Download and repacking

- `scripts/data/download_datasets.py` (supports `--mock` for offline tests and `--to-arrayrecord` to repack automatically).
- Repack to contiguous ArrayRecord / extract embeddings:
  ```bash
  uv run python scripts/data/convert_pacs_to_arrayrecord.py --data-dir <path_to_pacs>
  uv run python scripts/data/convert_vlcs_to_arrayrecord.py --data-dir <path_to_vlcs>
  uv run python scripts/data/extract_embeddings.py --dataset waterbirds   # JAX, GPU
  ```

## DomainBed protocol (PACS, VLCS)

Leave one domain out; each training domain is one client and contributes a 20% holdout (`domainbed_holdout`, fixed by `split_seed`, independent of the training seed and of the test domain) to a pooled validation split used for model selection; the held-out domain is the full test set. Both are a `DomainBedSpec` ([`fedig/data/domainbed.py`](../fedig/data/domainbed.py)) and share loader code. Leave-one-domain-out pipeline: `DATASET=<name> ./scripts/run/run_domainbed_loo.sh`.

*Frozen backbone* (DomainBed datasets): `--input-mode embeddings` trains the `mlp` head (512 -> 512 + LayerNorm + ReLU -> classifier; FedSR's Gaussian layer on top of it) on frozen ImageNet ResNet-18 features, `<name>_<test>_resnet18.npz` written next to each bundle by `scripts/data/extract_embeddings.py --dataset <name> --test-domain ...` (same split and client offsets as the bundle, no augmentation). Names get an `embeddings` suffix; `INPUT_MODE=embeddings ./scripts/run/run_domainbed_loo.sh` adds the `extract` stage.

### PACS

4 domains (`art_painting`, `cartoon`, `photo`, `sketch`), 7 classes. Downloaded from Hugging Face `flwrlabs/pacs`.
- *High-Performance ArrayRecord Mode*: `pacs_<test>_{train,val,test}.arrayrecord` + `pacs_<test>_partition.npz` written by `scripts/data/convert_pacs_to_arrayrecord.py --test-domain all`. The partition metadata records `protocol`, `test_domain`, `image_size`, `val_fraction` and `split_seed`; bundles that do not match are skipped by `find_arrayrecord_bundle`.
- *Image Directory Fallback*: reads the legacy extracted folder structure `<domain>/<class>/*.jpg`.

### VLCS

4 domains (`Caltech101`, `LabelMe`, `SUN09`, `VOC2007`), 5 classes. Downloaded from the DomainBed release on Hugging Face (`PTeterwak/DomainBed_OOP`, `all/VLCS.tar.gz`, 3.8 GB, 10,729 images).
- 224x224 default, `domainbed` augmentation. Domain names are case-insensitive (`--test-domain voc2007`); the canonical name is stored in the bundle metadata.
- *High-Performance ArrayRecord Mode*: `vlcs_<test_lower>_{train,val,test}.arrayrecord` + `vlcs_<test_lower>_partition.npz` written by `scripts/data/convert_vlcs_to_arrayrecord.py --test-domain all` (or `download_datasets.py --dataset vlcs --to-arrayrecord`).

## CivilComments

`civil_comments` (Salaudeen et al. App. C.10): the WILDS comments (HF mirror `pietrolesci/civilcomments-wilds`, splits pooled) that mention exactly one of 8 identities, in 16 groups `<identity>_<toxic|nontoxic>` (paper order: Env 2i = toxic, 2i + 1 = non-toxic; 125,392 comments, 608 to 27,740 per group; toxic = toxicity >= 0.5). Leave one group out, the other 15 are clients with the DomainBed 20% holdout (`domainbed_holdout`) pooled into validation; `--test-domain` takes a group name or `env<k>` (default `male_nontoxic` = Env 1, the paper's inverse line, R = -0.47). The group fixes the label: every client holds one class and test accuracy is the held-out class's recall, so the paper's inverse lines (all non-toxic groups) and positive lines (all toxic groups) reflect how often a model predicts "toxic". Report that with any result.
- *Features*: frozen `distilbert-base-uncased` [CLS] (768-d, at most 512 tokens) from [`fedig/models/distilbert.py`](../fedig/models/distilbert.py), a Flax NNX port checked against transformers (`tests/test_distilbert.py`, 4e-6 on the real weights); the `tokenizers` package (`uv run --extra text`), length buckets 64/128/256/512 (the mask keeps [CLS] unchanged). `scripts/data/download_datasets.py --dataset civil_comments`, then `uv run --extra text python scripts/data/extract_embeddings.py --dataset civil_comments` writes `civil_comments_distilbert.npz`; training uses the `mlp` head (input mode is always `embeddings`). `DATASET=civil_comments ./scripts/run/run_domainbed_loo.sh` (extract, sweeps, seeds for `male_nontoxic` and `male_toxic`).
- *Our split: `male_toxic` (Env 0) held out*, chosen after the runs because accuracy is not on the line there (paper +0.28; ours -0.59 on pooled val acc, +0.09 on val balanced acc over all checkpoints, negative within 4 of 5 methods). The training male comments are all non-toxic, so the test measures whether a method avoids the "male => non-toxic" shortcut. Report `male_nontoxic` too (the paper's headline; FedIG +4.4 over FedAvg there, tied with V-REx / FedIIR).
- *Results* (10 seeds, at the best-val checkpoint, val balanced acc / toxic recall): FedAvg 77.7 / 31.9, **FedIG 76.6 / 66.4**, FedSR 77.9 / 29.5, FedIIR 78.2 / 35.8, V-REx 77.7 / 40.6. FedIG's gain is not a threshold shift: its `female_toxic` / `female_nontoxic` validation recall (75.6 / 76.1) matches FedAvg's (72.8 / 76.0).
- *All 16 groups held out*: `./scripts/run/run_civil_comments_all_domains.sh` runs, domain by domain on one GPU, the sweeps (40 FedIG / 30 baseline trials), export and 10 seeds of every method, all in W&B group `civil_comments_loo16` (project `fedig`, sweeps and seeds alike). It keeps its own Optuna DBs (`optuna_civil_comments_loo16_<domain>.db`), best configs (`configs/civil_comments_loo16/`) and logs (`logs/civil_comments_loo16/`), so the canonical `male_*` results are untouched. Rerunning the command resumes (done markers in `logs/civil_comments_loo16/done/`). `scripts/analysis/paper_report` keys runs by `(group, seed)`, so it needs method and domain added to that key before it can read this group.

## Waterbirds (extreme partitioning)

Binary classification with spurious correlation background and extreme U-shaped `Beta(0.5, 0.5)` client skew (`skew_mode="extreme"`, the only supported mode).
- *Embeddings*: frozen ImageNet ResNet-50 features (`waterbirds_resnet50.npz`) + MLP head, extracted in **JAX** (`ResNet50Backbone`, torchvision `IMAGENET1K_V2` weights via `timm/resnet50.tv2_in1k`, parity-tested in `tests/test_resnet50.py`) via `scripts/data/extract_embeddings.py --dataset waterbirds`. Never install CUDA torch: it breaks the JAX install.

## synth01 (Blender shapes, label noise)

`synth01` (paper brief with every number: [synth01.md](synth01.md)), our synthetic benchmark built from Blender shapes (cube / sphere fully visible, 20% label noise, background follows the observed label with rho 0.9 / 0.8 in the two clients). It is Colored MNIST with a latent-controlled generator: background-only scores 0.85 in distribution and 0.10 on `test_flip`, shape-only 0.80 on both, so ERM is pulled to the background and the model zoo lies on an inverse line between them.
- *Data*: `data/synth01/blender_shapes.npz` (render with `scripts/data/render_blender_shapes.py`, pack with `scripts/data/convert_blender_shapes.py`; sha256 `4ef84b37...`). The test split is `test_flip` only (`SYNTH01_TEST_ENVS`), the analogue of CMNIST's test environment; `test_neutral` / `test_shift` are stored in the npz for analysis only. Default model ResNet-18 from scratch: the small CNN only ever learned the background.
- *Protocol*: as [Colored MNIST](#irm-probabilistic-colored-mnist), `--val-source test_env` selects on min(train_a, train_b, whole `test_flip`) (`val_wga`), the round is chosen once by the sweep and seeds report their last evaluation. Penalty ranges (`DATASET_SEARCH_SPACES`) are CMNIST's (same K = 2 / binary / noisy-label structure; the zoo's strengths lie inside them).
- *Sweep*: `--val-source test_env --metric val_wga --rounds 1000 --eval-every 50 --fixed-optimizer adam --warmup-rounds 50 --penalty-anneal-rounds 250 --pruner nop --n-trials 40 --sobol-trials 33` through `scripts/run/run_all_sweeps.py --datasets synth01`, then the same flags to `export_best_configs.py` and `run_best_configs.py`.
- *Results (10 seeds, `test_flip` at the sweep's round)*: V-REx 0.704 +- 0.025 = FedIG 0.703 +- 0.020 (ID ~0.80, the shape-only point) >> FedIIR 0.395 +- 0.168 (unstable, 4 seeds near chance ID) > FedAvg 0.286 +- 0.094 > FedSR 0.204 +- 0.126. FedIG's tuned lr 1.1e-5 is at the lower edge of the range.

## IRM Probabilistic Colored MNIST

Binary digit classification with inverted environment coloring and 0.25 label noise, `simple_cnn` by default. Validation groups 0 / 1 are the 20% env holdouts.
- *Reported protocol*: `--val-source test_env`, disclosed in the paper: the IRM / V-REx rule (`reproduce_paper_results.sh` of the IRM repository), which picks hyperparameters and the round on `min(env 0, env 1, test)` (`val_wga` with the whole test environment as group 2; the test split stays complete). As there, the choice is made once: `export_best_configs` writes the winning trial's `best_round` as `rounds` (`epochs` for V-REx), and `run_best_configs` trains fresh seeds to that round and reports the last evaluation (`final_test_acc`, env accuracies), never a per-seed checkpoint. The other selection metrics stay test-free.
- *Differences from the paper to disclose*: 20% env holdouts instead of training accuracy, the 60k / t10k digits instead of 50k / 10k of the training set, `simple_cnn` on 28x28 minibatches instead of an MLP on 14x14 full batches, Adam on a cosine schedule with warmup, and more candidate rounds. Penalty annealing follows the IRM / V-REx code (500 rounds without the penalty, then the full weight with the update divided by it).
- *Sweep*: `--model simple_cnn --val-source test_env --metric val_wga --rounds 2000 --eval-every 100 --batch-size 1024 --precision float32 --fixed-optimizer adam --warmup-rounds 100 --penalty-anneal-rounds 500 --pruner nop --n-trials 40 --sobol-trials 33` through `scripts/run/run_all_sweeps.py`, then pass the same study-defining flags (including `--batch-size`, which names the study) to `scripts/run/export_best_configs.py` and `scripts/run/run_best_configs.py`.
  - 2000 rounds: in 5000-round runs the test accuracy peaked right after the switch and then drifted back to colour.
  - Penalty ranges (`DATASET_SEARCH_SPACES`): V-REx `variance_weight` in [10, 1e4] and FedIG `mu` in [1.25e-5, 1.25e-2], the same strengths via $w = 1/(8\mu)$ at K=2. The shared ranges stop below the winning strengths (V-REx w about 2000-6000, upstream about 1e4).
  - FedIG fixes `beta = 0` and `lambda_min = -500` (not binding), which makes its update V-REx's. In an ablation on V-REx's best config, momentum (beta 0.9: 0.63, 0.99: 0.59) and a binding bound (lambda_min -3: 0.58) only lowered test accuracy against 0.67.
  - FedIIR anneals the same way (gamma 0, then full gamma with the objective divided by it) and sweeps `gamma` in [1, 1e6]. With the shared gamma in [0.1, 10] and no annealing its penalty did nothing: the top trials were untrained constant predictors (0.503), and its 10 seeds matched FedAvg's to 4 decimals on 7 of 10.
  - FedSR keeps the shared ranges and no annealing: its coefficients were not at an edge, and every trial learned colour (best 0.34).
