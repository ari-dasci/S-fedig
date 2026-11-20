# Datasets and evaluation protocols

All datasets support automatic discovery, disk caching, and configurable paths via `--data-dir` or `DATA_DIR`.

## Adding things

- **DomainBed-style datasets** are listed once in `fedig/config.py` (`DOMAINBED_DATASETS`, `DOMAINBED_NUM_DOMAINS`, `DEFAULT_TEST_DOMAIN`) and dispatched through `fedig.data.DOMAINBED_SPECS`: a new one needs a `DomainBedSpec` module, those entries, a converter script and a `run_domainbed_loo.sh` case.
- **Benchmark options** (`--input-mode`, `--env-partition`, `--val-source`, `--test-holdout-fraction`, `--label-noise`, `--remat`) are defined once in `fedig/cli.py` (`add_benchmark_args` / `benchmark_kwargs`, `BENCHMARK_FIELDS`) and shared by the runner, sweeps, export and `run_best_configs`: a new option goes there and in `ExperimentConfig` only.

## Download and repacking

- `scripts/download_datasets.py` or `./scripts/download_datasets.sh` (supports `--mock` for offline tests and `--to-arrayrecord` to repack automatically).
- Repack to contiguous ArrayRecord:
  ```bash
  uv run python scripts/convert_camelyon17_to_arrayrecord.py --data-dir <path_to_camelyon17>
  uv run python scripts/convert_pacs_to_arrayrecord.py --data-dir <path_to_pacs>
  uv run python scripts/convert_vlcs_to_arrayrecord.py --data-dir <path_to_vlcs>
  uv run python scripts/convert_celeba_to_arrayrecord.py --data-dir <path_to_celeba>
  uv run python scripts/convert_spawrious_to_arrayrecord.py --data-dir <path_to_spawrious>
  uv run python scripts/extract_embeddings.py --dataset celeba|spawrious|waterbirds   # JAX, GPU
  uv run python scripts/convert_fed_isic2019_to_arrayrecord.py --data-dir <path_to_fed_isic2019>
  ```

## CAMELYON17-WILDS

5 hospital centers (0, 3, 4 for training clients; 1 for OOD validation; 2 for OOD test), 2 classes.
- *High-Performance ArrayRecord Mode*: automatically discovered if `camelyon17_train.arrayrecord` and `camelyon17_partition.npz` exist. Evaluates 15,000+ images/sec on H100.
- *Parquet Streaming Mode*: fallback on-the-fly streaming from Hugging Face Parquet shards using [`Camelyon17ParquetSource`](../fedig/data/camelyon17.py) with persistent thread pools and lazy arrays (`LazyParquetArray`).

## DomainBed protocol (PACS, VLCS, Covid-CXR)

Leave one domain out; each training domain is one client and contributes a 20% holdout (`domainbed_holdout`, fixed by `split_seed`, independent of the training seed and of the test domain) to a pooled validation split used for model selection; the held-out domain is the full test set. All three are a `DomainBedSpec` ([`fedig/data/domainbed.py`](../fedig/data/domainbed.py)) and share loader code. Leave-one-domain-out pipeline: `DATASET=<name> ./scripts/run_domainbed_loo.sh` (`run_pacs_loo.sh` = `DATASET=pacs`).

*Frozen backbone* (all DomainBed datasets): `--input-mode embeddings` trains the `mlp` head (512 -> 512 + LayerNorm + ReLU -> classifier; FedSR's Gaussian layer on top of it) on frozen ImageNet ResNet-18 features, `<name>_<test>_resnet18.npz` written next to each bundle by `scripts/extract_embeddings.py --dataset <name> --test-domain ...` (same split and client offsets as the bundle, no augmentation). It mirrors Salaudeen et al.'s `transfer=True` models, the ones that drive their inverse correlation on Covid-CXR. Names get an `embeddings` suffix; `INPUT_MODE=embeddings ./scripts/run_domainbed_loo.sh` adds the `extract` stage.

### PACS

4 domains (`art_painting`, `cartoon`, `photo`, `sketch`), 7 classes. Downloaded from Hugging Face `flwrlabs/pacs`.
- *High-Performance ArrayRecord Mode*: `pacs_<test>_{train,val,test}.arrayrecord` + `pacs_<test>_partition.npz` written by `scripts/convert_pacs_to_arrayrecord.py --test-domain all`. The partition metadata records `protocol`, `test_domain`, `image_size`, `val_fraction` and `split_seed`; bundles that do not match are skipped by `find_arrayrecord_bundle`.
- *Image Directory Fallback*: reads the legacy extracted folder structure `<domain>/<class>/*.jpg`.

### VLCS

4 domains (`Caltech101`, `LabelMe`, `SUN09`, `VOC2007`), 5 classes. Downloaded from the DomainBed release on Hugging Face (`PTeterwak/DomainBed_OOP`, `all/VLCS.tar.gz`, 3.8 GB, 10,729 images).
- 224x224 default, `domainbed` augmentation. Domain names are case-insensitive (`--test-domain voc2007`); the canonical name is stored in the bundle metadata.
- *High-Performance ArrayRecord Mode*: `vlcs_<test_lower>_{train,val,test}.arrayrecord` + `vlcs_<test_lower>_partition.npz` written by `scripts/convert_vlcs_to_arrayrecord.py --test-domain all` (or `download_datasets.py --dataset vlcs --to-arrayrecord`).

### Covid-CXR

`covid_cxr` (Salaudeen et al., TMLR 2025): 5 COVID-19 chest X-ray sources = domains (`cov_caldas`, `covid_chestxray`, `covid_gr`, `covid_qu_ex`, `polcovid`), 2 classes (COVID-19 positive vs. everything else). `COVID_CXR_SPEC` in [`fedig/data/covid_cxr.py`](../fedig/data/covid_cxr.py), 4 clients, ResNet-18, `domainbed` augmentation, selection on `val_acc`, balanced accuracy logged. Salaudeen et al. report an inverse ID/OOD correlation when `covid_chestxray` or `covid_qu_ex` is held out, so `DATASET=covid_cxr ./scripts/run_domainbed_loo.sh` runs only those two.
- *Download*: `SYNAPSE_AUTH_TOKEN=... uv run python scripts/download_datasets.py --dataset covid_cxr [--to-arrayrecord]` fetches the five sources over plain HTTPS (GitHub archive / release, public Kaggle URL, Figshare API, Synapse REST with a personal access token for POLCOVID; a source that fails is skipped) into `data/covid_cxr_raw/<domain>`, then prepares and optionally packs them.
- *Preparation*: `scripts/prepare_covid_cxr.py` normalizes them into `<root>/<domain>/<negative|positive>/*.png` (8-bit grayscale, longest side 256; DICOMs: modality LUT, 0.5-99.5% percentile scaling (stored display windows are inconsistent across hospitals), MONOCHROME1 inverted; `uv run --extra prep` for `pydicom` and its JPEG-Lossless decoders). Each source is a folder read by its adapter or a `path,label` CSV manifest, passed as `--<domain>` or found in `data/covid_cxr_raw/<domain>`. Then `scripts/convert_covid_cxr_to_arrayrecord.py --test-domain covid_chestxray,covid_qu_ex`.
- *Source sizes*: `covid_chestxray` keeps the frontal X-rays of `metadata.csv` (782, as in the paper); Cov-Caldas the frontal MIDS PNGs (16-bit, 3,767; paper 3,935); COVID-QU-Ex uses the "Lung Segmentation Data" Train + Test images (28,503, as in the paper; `kagglehub` downloads it without credentials). The paper's file list is not public, so other source sizes differ from theirs, and COVID-QU-Ex contains Cohen's images (the paper keeps that overlap too).

## Fed-ISIC2019

6 clinical centers, 8 classes (`MEL`, `NV`, `BCC`, `AK`, `BKL`, `DF`, `VASC`, `SCC`). Downloaded from Hugging Face `flwrlabs/fed-isic2019`.
- *Evaluation protocol (leave-one-center-out)*: `--test-domain <t>` holds center `t` out in full for testing; the other five centers are clients and each contributes a class-stratified 20% holdout (`center_holdout`, fixed by `split_seed`, independent of the training seed and of `t`) to the pooled validation split. Classes are very imbalanced (center 5 is 80% NV, center 1 94%), so report and select on balanced accuracy (`val_bal_acc`, `test_bal_acc`), as FLamby does.
- *Architecture & Loss*: ResNet-18 backbone (default, with optional ImageNet pretraining; EfficientNet-B0 also supported), paired with FLamby's 8-class weighted focal loss ($\gamma=2.0$).
- *High-Performance ArrayRecord Mode*: `fed_isic2019_center<t>_{train,val,test}.arrayrecord` + `fed_isic2019_center<t>_partition.npz` written by `scripts/convert_fed_isic2019_to_arrayrecord.py --test-center all` (about 3.5 GB per center). The partition metadata records `protocol`, `test_center`, `image_size`, `preprocess`, `val_fraction` and `split_seed`; bundles that do not match are skipped.
- *Preprocessing*: FLamby short-side resize to 224 (aspect kept; the HF images already are 224x{224,298,337}) then a centred 224x224 crop (`resize_short_side_center_crop`), so eval CenterCrop(200) matches FLamby exactly. Partitions record `preprocess="short_side_center_crop"`; older squashed bundles are skipped.

## CivilComments

`civil_comments` (Salaudeen et al. App. C.10): the WILDS comments (HF mirror `pietrolesci/civilcomments-wilds`, splits pooled) that mention exactly one of 8 identities, in 16 groups `<identity>_<toxic|nontoxic>` (paper order: Env 2i = toxic, 2i + 1 = non-toxic; 125,392 comments, 608 to 27,740 per group; toxic = toxicity >= 0.5). Leave one group out, the other 15 are clients with the DomainBed 20% holdout (`domainbed_holdout`) pooled into validation; `--test-domain` takes a group name or `env<k>` (default `male_nontoxic` = Env 1, the paper's inverse line, R = -0.47). The group fixes the label: every client holds one class and test accuracy is the held-out class's recall, so the paper's inverse lines (all non-toxic groups) and positive lines (all toxic groups) reflect how often a model predicts "toxic". Report that with any result.
- *Features*: frozen `distilbert-base-uncased` [CLS] (768-d, at most 512 tokens) from [`fedig/models/distilbert.py`](../fedig/models/distilbert.py), a Flax NNX port checked against transformers (`tests/test_distilbert.py`, 4e-6 on the real weights); the `tokenizers` package (`uv run --extra text`), length buckets 64/128/256/512 (the mask keeps [CLS] unchanged). `scripts/download_datasets.py --dataset civil_comments`, then `uv run --extra text python scripts/extract_embeddings.py --dataset civil_comments` writes `civil_comments_distilbert.npz`; training uses the `mlp` head (input mode is always `embeddings`). `DATASET=civil_comments ./scripts/run_domainbed_loo.sh` (extract, sweeps, seeds for `male_nontoxic` and `male_toxic`).
- *Our split: `male_toxic` (Env 0) held out*, chosen after the runs because accuracy is not on the line there (paper +0.28; ours -0.59 on pooled val acc, +0.09 on val balanced acc over all checkpoints, negative within 4 of 5 methods). The training male comments are all non-toxic, so the test measures whether a method avoids the "male => non-toxic" shortcut. Report `male_nontoxic` too (the paper's headline; FedIG +4.4 over FedAvg there, tied with V-REx / FedIIR).
- *Results* (10 seeds, at the best-val checkpoint, val balanced acc / toxic recall): FedAvg 77.7 / 31.9, **FedIG 76.6 / 66.4**, FedSR 77.9 / 29.5, FedIIR 78.2 / 35.8, V-REx 77.7 / 40.6. FedIG's gain is not a threshold shift: its `female_toxic` / `female_nontoxic` validation recall (75.6 / 76.1) matches FedAvg's (72.8 / 76.0).
- *All 16 groups held out*: `./scripts/run_civil_comments_all_domains.sh` runs, domain by domain on one GPU, the sweeps (40 FedIG / 30 baseline trials), export and 10 seeds of every method, all in W&B group `civil_comments_loo16` (project `fedig`, sweeps and seeds alike). It keeps its own Optuna DBs (`optuna_civil_comments_loo16_<domain>.db`), best configs (`configs/civil_comments_loo16/`) and logs (`logs/civil_comments_loo16/`), so the canonical `male_*` results are untouched. Rerunning the command resumes (done markers in `logs/civil_comments_loo16/done/`). `scripts/paper_report` keys runs by `(group, seed)`, so it needs method and domain added to that key before it can read this group.

## Spurious-correlation benchmarks (Waterbirds, CelebA, Spawrious)

**Waterbirds**: binary classification with spurious correlation background and Beta client skew.

CelebA and Spawrious share [`fedig/data/spurious.py`](../fedig/data/spurious.py). Two input modes (`config.input_mode`, `auto` = `embeddings` for these datasets):
- *embeddings*: frozen ImageNet ResNet-50 features + MLP head (the Waterbirds protocol), from `scripts/extract_embeddings.py`. It runs in **JAX** (`ResNet50Backbone`, torchvision `IMAGENET1K_V2` weights via `timm/resnet50.tv2_in1k`, parity-tested in `tests/test_resnet50.py`). Never install CUDA torch: it breaks the JAX install; the old torch Waterbirds script is CPU-only.
- *images*: fine-tuned `resnet50` (pretrained torchvision V2 weights, linear head, optional `--remat`; `resnet50_v1` loads the original IMAGENET1K_V1 weights of DomainBed / the Spawrious paper via `timm/resnet50.tv_in1k`, much less robust than V2), about 128 images per round (CelebA 15 x 8, Spawrious 2 x 64); one uint8 ArrayRecord bundle written once by the converter. The seed-dependent client partition is computed at load time and cached as `<prefix>_partition_<tag>.npz` (CSR) next to the bundle; never rewrite records per seed.

Shared conventions:
- Clients use `beta_skew_partition` ([`fedig/data/partitioners.py`](../fedig/data/partitioners.py)), the group-agnostic version of `partition_waterbirds_indices` (bit-identical for Waterbirds groups).
- Study / best-config names add `config_variant` (input mode, Spawrious partition, selection start) so embedding and end-to-end runs never share tuned hyperparameters.
- Model selection only considers evaluations from 50% of training on (`selection_start_fraction`, default 0.5 for these datasets, 0 elsewhere): a near-chance early model scores ~50% WGA on CelebA and would otherwise be selected over ERM.
- Sweep them with `--pruner nop`: Hyperband (the single-stage default) prunes at the first evaluation, where WGA is uninformative.

### CelebA

`Blond_Hair` vs `Male`, g = 2y + a, aligned groups (non-blond male, blond female); official splits from HF `flwrlabs/celeba` parquet. Group DRO preprocessing (center crop 178, resize). Selection on validation WGA. Default 15 clients. `--skew-mode groups` makes each of the 4 groups one client (4 clients): FedIG's client-level worst case then spans the Group DRO set, and uniform FedAvg becomes group-balanced ERM, a much stronger baseline than ERM. `scripts/convert_celeba_to_arrayrecord.py` writes `celeba_{train,val,test}.arrayrecord` + `celeba_partition.npz` (groups).

### Spawrious

- `--test-domain` is the benchmark (`o2o_{easy,medium,hard}`, `m2m_{easy,medium,hard}`; default `o2o_hard`). The authors' full release is packed once (`spawrious_train.arrayrecord` + per-record class/location/folder/rank); `build_spawrious` reproduces upstream `build_combination` (files in sorted order).
- `env_partition="official"` splits the two environments into `num_clients // 2` clients each (2 = original); `"beta_skew"` pools them and skews (class, source) groups.
- Validation is a fixed 20% holdout per environment (`val_source=train_domain`), or `val_source=test_holdout`: a fixed, disclosed 5% of the test environment, removed from the reported test set and selected on accuracy (it carries no group ids). The metric is test accuracy, plus WGA over class x location. Selection protocols: `--metric val_loss` (no peeking) and test holdout / CelebA official val WGA.
- `--label-noise p` flips a fraction p of the training-environment labels (train + its validation holdout) to a random other class, fixed per record by `split_seed` (`noisy_labels` in `spurious.py`; applied through `FLRoundDataSource(label_map=...)`, records are never rewritten); test and the test holdout stay clean. Names get `-noise25`.

## Blender shapes (synthetic)

`blender_shapes`: a rendered benchmark built to test accuracy on the inverse line. Y = cube / sphere (causal), S = warm / cool background with P(S = Y) = rho_env (spurious), a grey box hides the object with p_occ = 0.4 (labels are never noisy; the shape-only Bayes ceiling is 1 - p_occ / 2 = 0.80), plus camera / light / position nuisances. 64x64, 5000 images per environment:

| env | rho = P(S = Y) | role |
|---|---|---|
| `train_a`, `train_b` | 0.9, 0.8 | the 2 clients (background-only accuracy 0.85 > shape-only 0.80 in distribution) |
| `test_flip` | 0.1 | correlation reversed: inverse line expected |
| `test_neutral` | 0.5 | background uninformative |
| `test_shift` | 0.9 | new camera / light range, same rho: positive line expected (control) |

- *Render*: `scripts/render_blender_shapes.py` (standalone; Cycles, CPU workers of `--threads-per-worker` threads, GPU if Cycles finds one). `uv run --script scripts/render_blender_shapes.py --n 5000` uses the pip `bpy` wheel in its own Python 3.13 env; `blender -b -P scripts/render_blender_shapes.py -- --n 5000` or `--blender /path/to/blender` uses a Blender binary (system or portable tarball). Output in `data/blender_shapes_raw` (`images/<env>/*.png`, `latents.csv` with every latent, `meta.json`); rerunning resumes. The view transform is pinned to `Standard`: build defaults (AgX) differ and a Blender whose OCIO config fails to load falls back silently, which changed every pixel; pinned, pip `bpy` 5.3 and Fedora's Blender 5.2 agree to < 0.02 / 255. 25k images take 5 min on a 20-thread desktop CPU.
- *Pack*: `uv run python scripts/convert_blender_shapes.py` -> `data/blender_shapes/blender_shapes.npz` (uint8, 293 MB, loaded in memory like CMNIST).
- *Splits* ([`fedig/data/blender_shapes.py`](../fedig/data/blender_shapes.py)): one client per `train_*` env, each with a fixed 20% holdout (validation group = client; independent of the training seed and of `--samples-per-client`, whose caps are nested). The test split is all `test_*` envs with group = env, so every test evaluation gives per-env OOD accuracy (`test/group_<g>_acc`; pooled test accuracy mixes the three and is not meaningful).
- *Line check*: `scripts/blender_shapes_line.py run` trains a model zoo with W&B off and the test envs evaluated at every checkpoint (FedAvg x {simple_cnn, resnet18, pretrained resnet18} x lr {1e-4 .. 3e-3} x {250, 1000, all} images per client, plus 2-3 penalty strengths of FedIG / V-REx / FedIIR / FedSR on simple_cnn and pretrained resnet18; 1000 rounds, evaluation every 50) into `results/blender_shapes_line/points.csv`; `plot` draws probit ID (mean of the train-env holdouts) against probit OOD per test env, with the fit, R, and the shape-only / background-only reference predictors, and writes `fits.csv`. `--quick` is the simple_cnn-only CPU grid (CPU is about 2 s / round, too slow for the full grid).
- *Base result (18 Nov, 58 runs): no inverse line.* Every simple_cnn run (all methods) is the background-only predictor (ID .898 / .800, flip .09); every ResNet-18 reaches the Bayes predictor "shape when visible, background when occluded" (ID .955 / .915, flip .63, neutral .80). The pooled fits (flip R +0.79, shift -0.55) only join these two clusters. Hard occlusion makes shape and background complementary: no model gains ID accuracy by trading shape for background, so the zoo has no spread along an inverse line. Only FedIIR with gamma >= 1e3 (pretrained) moved towards shape-only (ID .82, flip up to .78). `test_shift` ranges .20-.96 regardless of ID.
- *Variants* (`--variant` of the renderer, converter and line script; `data/blender_shapes_<variant>[_raw]`, `data/synth01[_raw]` for synth01, `results/blender_shapes_line/<variant>`), each making shape evidence uncertain on every image instead of all-or-nothing:

  | variant | shapes | shape evidence | shape-only ceiling |
  |---|---|---|---|
  | `base` | cube / sphere | box hides the object with p = 0.4 | 0.80 |
  | `occ_partial` | cube / sphere | box always present, hides a uniform fraction (`occ_frac`) | graded |
  | `synth01` (was `label_noise`) | cube / sphere | fully visible, 20% label noise (background follows the noisy label, as CMNIST colour) | 0.80 |
  | `rounded_partial` | cube / rounded cube | as `occ_partial`, with similar shapes | graded |
  | `small_objects` | cube / sphere | fully visible, object scale uniform in [0.25, 1] | graded |

  The npz stores the observed label `y`, the rendered `shape`, `occ_frac`, `scale` and `shape_ceiling` (NaN when graded). `base` draws the same latents as before the variants.

  Zoo results (58 runs each, selected checkpoints): `occ_partial` / `rounded_partial` keep enough shape evidence that
  ResNets reach ID 0.98 with `test_flip` 0.9 (positive line, R +0.97); `small_objects` is solved (1.00 everywhere, but
  shape models drop to ~0.5 on `test_shift`). Only the label-noise variant gave an inverse `test_flip` line (R -0.95), at 25%
  noise over a narrow range (ID 0.79-0.85, flip 0.11-0.38; shape-only 0.75 vs background-only 0.85; results kept in
  `results/blender_shapes_line/label_noise_0.25`). At 20% noise, now `synth01` (shape-only 0.80, still below the
  pooled background 0.85 so ERM's Bayes predictor stays background-only): inverse `test_flip`
  line R -0.85 over a wider range (selected flip 0.11-0.53, ID 0.82-0.85; best FedIIR gamma>=1e3 0.53, FedIG 0.36,
  V-REx 0.24), still far from shape-only.

## synth01 (Blender shapes, label noise)

`synth01` (paper brief with every number: [synth01.md](synth01.md)), our first synthetic benchmark: the `synth01` render variant of [Blender shapes](#blender-shapes-synthetic) (cube / sphere fully visible, 20% label noise, background follows the observed label with rho 0.9 / 0.8 in the two clients). It is Colored MNIST with a latent-controlled generator: background-only scores 0.85 in distribution and 0.10 on `test_flip`, shape-only 0.80 on both, so ERM is pulled to the background and the model zoo lies on an inverse line between them.
- *Data*: `data/synth01/blender_shapes.npz` (render with `--variant synth01`, pack with `convert_blender_shapes.py --variant synth01`; sha256 `4ef84b37...`). The test split is `test_flip` only (`SYNTH01_TEST_ENVS`), the analogue of CMNIST's test environment; `test_neutral` / `test_shift` are used by the line script only. Default model ResNet-18 from scratch: the small CNN only ever learned the background.
- *Protocol*: as [Colored MNIST](#irm-probabilistic-colored-mnist), `--val-source test_env` selects on min(train_a, train_b, whole `test_flip`) (`val_wga`), the round is chosen once by the sweep and seeds report their last evaluation. Penalty ranges (`DATASET_SEARCH_SPACES`) are CMNIST's (same K = 2 / binary / noisy-label structure; the zoo's strengths lie inside them).
- *Sweep*: `--val-source test_env --metric val_wga --rounds 1000 --eval-every 50 --fixed-optimizer adam --warmup-rounds 50 --penalty-anneal-rounds 250 --pruner nop --n-trials 40 --sobol-trials 33` through `scripts/run_all_sweeps.py --datasets synth01`, then the same flags to `export_best_configs.py` and `run_best_configs.py`. 1000 rounds / anneal 250 as the zoo, whose best `test_flip` checkpoints came at rounds 50-550.
- *Results (19 Nov, 10 seeds, `test_flip` at the sweep's round)*: V-REx 0.704 +- 0.025 = FedIG 0.703 +- 0.020 (ID ~0.80, the shape-only point) >> FedIIR 0.395 +- 0.168 (unstable, 4 seeds near chance ID) > FedAvg 0.286 +- 0.094 > FedSR 0.204 +- 0.126. FedIG's tuned lr 1.1e-5 is at the lower edge of the range.
- *Line over the sweeps* (W&B, 200 runs x 20 checkpoints, `results/synth01/`): above ID 0.80 every method lies on one inverse line from shape-only (0.80, 0.80) to background-only (0.85, 0.10) (R -0.91, probit slope -8.6); below 0.80 checkpoints are undertrained. With a test-free selection (best mean ID holdout per run) every method sits at the background end (median flip 0.14-0.20), so the gains above come from the `test_env` selection, as on Colored MNIST.

## synth01-l (`synth01_l`, lighting variant)

synth01 plus a third client that differs in lighting, to test whether invariance methods drop a lighting-dependent
shape cue when lighting varies across environments (on synth01 FedIG / V-REx learned a shading-based shape feature and
fell to chance under test_shift's light; see [synth01.md](synth01.md)).
- *Environments*: `train_a` / `train_b` / `test_flip` / `test_neutral` / `test_shift` are synth01's, byte-identical
  (the new envs are appended to the latent stream). `train_c`: rho 0.85 (pooled background correlation stays 0.85, so
  the ERM theory point is unchanged), training camera, side light (energy U(1, 6), azimuth +-U(75, 135)). `test_light`:
  rho 0.5, training camera, test_shift's dim back light (energy U(1, 2), azimuth U(150, 210)): lighting shift alone,
  outside train_c's azimuths.
- *Data*: `data/synth01_l/blender_shapes.npz` (35k images; render `--variant synth01_l`, sha256 `1ec23cd1...`), 3
  clients, test = `test_flip`, same protocol and search spaces as synth01 (`--val-source test_env`).
- *Probes*: `data/synth01_probe/probe.npz` now has four probe envs (`probe_id`, `probe_shift`, `probe_light` = back
  light, `probe_side` = train_c's light), 16k images; the first 8k are the original probes.
- *Results (19 Nov, 10 seeds, test_flip at the sweep-chosen round)*: FedIG 0.670 +- 0.103 (median 0.70), V-REx
  0.639 +- 0.111 (median 0.69), FedIIR 0.404 +- 0.138 (near-constant, ID 0.59), FedAvg 0.335 +- 0.162, FedSR
  0.155 +- 0.070 (background only). Slightly lower and much noisier than synth01 (0.70 +- 0.02): one FedIG seed
  (0.42) and two V-REx seeds (0.48, 0.41) stay on the background. Tuned FedIG lr 4.8e-3 (no longer at the range
  edge), mu 3.6e-4; V-REx w 327. `run_best_configs` prints only val groups 0 / 1 as "Env Accs" (train_c not shown).
- *Latent attribution (5 seeds, `scripts/synth01_latents.py --dataset synth01_l`, tuned round)*: the lighting client
  moves FedIG / V-REx off the shading cue. Shape flip rate under test_shift's camera and light rises from 0.03 / 0.02
  (synth01) to 0.44 / 0.29, and test_shift accuracy from 0.54 / 0.62 to 0.80 / 0.86. On test_light (background
  uninformative, so shape only) FedIG 0.648 +- 0.030 > V-REx 0.601 +- 0.019 > FedAvg 0.571; shape flip rate on the
  back-light probe FedIG 0.49, V-REx 0.35, FedAvg 0.24. Background removal in the training view is a bit weaker
  than on synth01 (bg flip 0.20 vs 0.15 / 0.11). FedAvg also gains on test_shift (0.61 -> 0.80) but through the
  aligned background (bg flip 0.58 there), so the lighting robustness of the shape feature is specific to the
  invariance methods. Per-round: both peak at round 400 (test_flip 0.72, test_light 0.71 / 0.65) and drift slightly.

## synth02 (`synth02_a` ... `synth02_d`, client-split experiment)

A controlled test of the mechanism: an invariance method should drop exactly the latents whose relation to the label
differs between clients. One rendered image pool, four client splits; nothing else changes.
- *Latents*: shape (causal, 20% label noise, shape-only ceiling 0.80), background colour `s` (warm / cool) and object
  colour `c` (green / magenta, `OBJ` in the renderer), each agreeing with the label 85% of the time and independent
  given it. Camera, light and position as synth01's training range.
- *Pool*: `pool`, 40k images with exact counts per (label, s == y, c == y) cell. `fedig.data.blender_shapes.synth02_partition`
  splits it into two clients of 20k: client 0 gets `SYNTH02_CONDITIONS[cond]` = (P(s = y), P(c = y)) with the latents
  independent given the label, client 1 the rest (0.95 -> 0.75). The 20% holdout is drawn per cell before the split, so
  the pooled training images are identical in every condition and pooled ERM has the same target.

  | dataset | P(s = y) clients 0 / 1 | P(c = y) clients 0 / 1 | invariant predictor uses |
  |---|---|---|---|
  | `synth02_a` | 0.95 / 0.75 | 0.85 / 0.85 | shape + object colour |
  | `synth02_b` | 0.85 / 0.85 | 0.95 / 0.75 | shape + background |
  | `synth02_c` | 0.95 / 0.75 | 0.95 / 0.75 | shape only |
  | `synth02_d` | 0.85 / 0.85 | 0.85 / 0.85 | shape + both (= pooled ERM) |

  Disclose: in `synth02_c`, client 1 is the pool minus client 0, so its two agreements are slightly negatively
  correlated (-0.11); every other client has independent latents given the label.
- *Test envs* (5k each, `SYNTH02_TEST_ENVS`, test groups in this order): `test_flip_both` (P(s = y) = P(c = y) = 0.1,
  the reported / selection env), `test_flip_bg` (0.1 / 0.5), `test_flip_col` (0.5 / 0.1), `test_neutral` (0.5 / 0.5).
- *Probes*: `data/synth02_probe/probe.npz`, 1000 training-range scenes each rendered 8 times (shape x s x c, all else
  fixed) -> per-latent counterfactual effects and decision flip rates.
- *Protocol*: hyperparameters tuned once, on `synth02_c` with the synth01 / CMNIST test-env protocol (selection on
  `test_flip_both`), and reused unchanged in every condition (`scripts/synth02.py run`), so the client split is the
  only thing that differs. `scripts/synth02.py analyze` compares per-latent effects (relative to the shape's, which
  is scale-free) and flip rates with the Bayes predictor of the invariant representation and of pooled ERM. Theory
  (logit units): shape 2.77, a kept spurious latent 3.47 (ratio 1.25), a dropped one 0. In `synth02_a` the
  invariant predictor lets the object colour outvote the shape (0.85 > 0.80), so its shape flip rate is 0; the
  effect ratios are the main readout.
- *Results (20 Nov)*. Tuned on `synth02_c` (FedIG lr 7.8e-4, mu 1.4e-3, round 450; V-REx lr 3.1e-4, w 96, round
  350). Seeds on `synth02_c` (10 seeds; the "Test Acc" of `run_best_configs` pools all four test envs): V-REx
  0.796 +- 0.003 (shape-only ceiling 0.80), FedIG 0.676 +- 0.069, FedIIR 0.494, FedSR 0.425, FedAvg 0.422.
  Mechanism (`scripts/synth02.py`, 5 seeds per condition, same config everywhere; effect ratio = latent effect /
  shape effect, theory 1.25 kept, 0 dropped; `results/synth02/synth02_flips.png`):

  | condition (theory drops) | V-REx bg / col ratio | FedIG bg / col ratio | V-REx flips shape / bg / col |
  |---|---|---|---|
  | a (bg) | **0.14** / 1.22 | **0.34** / 1.19 | 0.25 / 0.18 / 0.75 (theory 0 / 0 / 1) |
  | b (col) | 1.29 / **0.30** | 1.03 / **0.17** | 0.38 / 0.62 / 0.16 (theory 0 / 1 / 0) |
  | c (both) | **-0.02** / **0.18** | **0.44** / **0.36** | 0.99 / 0.01 / 0.01 (theory 1 / 0 / 0) |
  | d (none) | 1.01 / 1.29 | 1.55 / 1.35 | 0.50 / 0.50 / 0.50 (theory = ERM 0.5 / 0.5 / 0.5) |

  On identical training images, both methods drop exactly the latent whose reliability differs between clients and
  keep the other at about the ERM strength. In d they equal the ERM Bayes predictor (test accuracies 0.161 / 0.457 /
  0.446 / 0.651 vs theory 0.154 / 0.45 / 0.45 / 0.65). V-REx in c is the invariant predictor (0.79-0.81 on every test
  env, theory 0.80). FedIG is the same in direction but weaker (bg ratio 0.34-0.44 where theory says 0).
  FedAvg is the control: at round 1000 it is the ERM Bayes predictor in all four conditions (flips 0.5 / 0.5 / 0.5,
  ratios 1.25-1.41, identical test accuracies); at its tuned round 450 it is mid-training and noisy (ratios 1-4).
  FedIIR stays near a constant predictor (ID 0.57-0.71) except in d; FedSR is erratic (ratios up to 27).

## IRM Probabilistic Colored MNIST

Binary digit classification with inverted environment coloring and 0.25 label noise, `simple_cnn` by default. Validation groups 0 / 1 are the 20% env holdouts.
- *Reported protocol*: `--val-source test_env`, disclosed in the paper: the IRM / V-REx rule (`reproduce_paper_results.sh` of the IRM repository), which picks hyperparameters and the round on `min(env 0, env 1, test)` (`val_wga` with the whole test environment as group 2; the test split stays complete). As there, the choice is made once: `export_best_configs` writes the winning trial's `best_round` as `rounds` (`epochs` for V-REx), and `run_best_configs` trains fresh seeds to that round and reports the last evaluation (`final_test_acc`, env accuracies), never a per-seed checkpoint. The other selection metrics stay test-free.
- *Differences from the paper to disclose*: 20% env holdouts instead of training accuracy, the 60k / t10k digits instead of 50k / 10k of the training set, `simple_cnn` on 28x28 minibatches instead of an MLP on 14x14 full batches, Adam on a cosine schedule with warmup, and more candidate rounds. Penalty annealing follows the IRM / V-REx code (500 rounds without the penalty, then the full weight with the update divided by it).
- *Sweep*: `--model simple_cnn --val-source test_env --metric val_wga --rounds 2000 --eval-every 100 --batch-size 1024 --precision float32 --fixed-optimizer adam --warmup-rounds 100 --penalty-anneal-rounds 500 --pruner nop --n-trials 40 --sobol-trials 33` through `scripts/run_all_sweeps.py`, then pass the same study-defining flags (including `--batch-size`, which names the study) to `scripts/export_best_configs.py` and `scripts/run_best_configs.py`.
  - 2000 rounds: in 5000-round runs the test accuracy peaked right after the switch and then drifted back to colour.
  - Penalty ranges (`DATASET_SEARCH_SPACES`): V-REx `variance_weight` in [10, 1e4] and FedIG `mu` in [1.25e-5, 1.25e-2], the same strengths via $w = 1/(8\mu)$ at K=2. The shared ranges stop below the winning strengths (V-REx w about 2000-6000, upstream about 1e4).
  - FedIG fixes `beta = 0` and `lambda_min = -500` (not binding), which makes its update V-REx's. In an ablation on V-REx's best config, momentum (beta 0.9: 0.63, 0.99: 0.59) and a binding bound (lambda_min -3: 0.58) only lowered test accuracy against 0.67.
  - FedIIR anneals the same way (gamma 0, then full gamma with the objective divided by it) and sweeps `gamma` in [1, 1e6]. With the shared gamma in [0.1, 10] and no annealing its penalty did nothing: the top trials were untrained constant predictors (0.503), and its 10 seeds matched FedAvg's to 4 decimals on 7 of 10.
  - FedSR keeps the shared ranges and no annealing: its coefficients were not at an edge, and every trial learned colour (best 0.34).
