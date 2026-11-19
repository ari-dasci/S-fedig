# synth01: brief for the paper

Self-contained description of the synth01 benchmark and its results, written to be handed to an agent drafting the
paper section. Numbers are from 19 Nov 2026 (sweeps and seeds on the H100 server; commit `5d0f949`). Files in
`results/synth01/`.

## What it is

synth01 is our first synthetic benchmark: a rendered, latent-controlled analogue of Colored MNIST (IRM probabilistic
Colored MNIST, Arjovsky et al. 2019) in which a causal shape feature competes with a spurious background colour. Every
latent variable of every image is known, so the Bayes accuracies of the shape-only and background-only predictors
are known in closed form, and the test environment reverses the spurious correlation. ERM is therefore pulled towards
the background, and the trade-off between in-distribution (ID) and out-of-distribution (OOD) accuracy is an inverse
"accuracy on the line" (Miller et al. 2021; inverse line: Salaudeen et al.) between two known endpoints.

## Generative model

Per image, independently:

1. Shape `shape ~ Bernoulli(0.5)`: cube (0) or sphere (1). This is the causal feature, rendered fully visible.
2. Observed label `y = shape`, flipped with probability 0.2 (label noise, as the 0.25 noise of Colored MNIST).
3. Background `s = y` with probability `rho_env`, else `1 - y`: warm (orange, RGB 0.85/0.35/0.20) or cool (blue,
   0.20/0.40/0.85), each channel jittered by U(-0.08, 0.08). As colour in Colored MNIST, the background follows the
   *observed* label, so it predicts `y` with accuracy `rho_env`, while the shape predicts it with accuracy 0.8 in
   every environment.
4. Nuisances: camera azimuth U(-20, 20) deg, elevation U(25, 40) deg, distance U(5.5, 6.5); object position
   U(-0.6, 0.6)^2 on the floor and rotation U(0, 90) deg; sun light energy U(2.5, 4.0), azimuth U(-60, 60) deg.

Rendering: Blender 5.3 (pip `bpy`), Cycles, 16 samples with OpenImageDenoise, 64x64 RGB, grey object (0.6) on a grey
floor, view transform pinned to Standard. 5000 images per environment, 25,000 in all (about 5 minutes on a 20-thread
desktop CPU). Fixed render seed 0; data stored once as uint8 (`data/synth01/blender_shapes.npz`, sha256 `4ef84b37...`).
Renderer: `scripts/render_blender_shapes.py --variant synth01`; packing: `scripts/convert_blender_shapes.py`.

## Environments

| environment | rho = P(s = y) | role | background-only acc. | shape-only acc. |
|---|---|---|---|---|
| `train_a` | 0.9 | client 1 | 0.90 | 0.80 |
| `train_b` | 0.8 | client 2 | 0.80 | 0.80 |
| `test_flip` | 0.1 | **test** (correlation reversed) | 0.10 | 0.80 |
| `test_neutral` | 0.5 | extra, line analysis only | 0.50 | 0.80 |
| `test_shift` | 0.9 | extra: camera from the side (az 40-80, el 15-25), dimmer light (1-2, az 150-210) | 0.90 | 0.80 |

Measured in the rendered data: P(s = y) = 0.895 / 0.794 / 0.111 / 0.498 / 0.903, label noise 0.199, classes
balanced (49.6% spheres).

In distribution (mean over the two clients) background-only scores 0.85 and shape-only 0.80. Because the shape and
background are conditionally independent given `y`, the Bayes predictor using both follows the background whenever
they disagree (pooled log-odds 1.73 > 1.39), so the ERM optimum is the background-only predictor:
**ID 0.85 / OOD 0.10**, against the invariant predictor at **ID 0.80 / OOD 0.80**. Noise 0.2 was chosen so that
shape-only stays below the background in distribution (at 0.15 they would tie at 0.85); a first version with 0.25
noise gave the same inverse line over a narrower range (OOD 0.11-0.38).

## Federated setting and protocol

- Two clients, one per training environment. Each keeps a fixed 20% holdout (1000 images) for validation,
  independent of the training seed; 4000 training images per client.
- Test split: `test_flip` (5000 images). `test_neutral` / `test_shift` are not used for the reported numbers.
- Model: ResNet-18 trained from scratch (BatchNorm, bfloat16), 64x64 inputs, no augmentation, batch 64 per client,
  1000 rounds, Adam with 50 warmup rounds and cosine decay. In a preliminary model zoo a small CNN only ever learned
  the background (every run, every method), so it is not used.
- Penalty annealing as in the IRM / V-REx code: the first 250 rounds without the penalty, then the full weight with
  the update divided by it (FedIG, V-REx, FedIIR).
- Model selection: the IRM / V-REx (and our Colored MNIST) protocol, disclosed as a test-domain oracle:
  hyperparameters and the round are chosen once, in the sweep, on min(acc `train_a` holdout, acc `train_b` holdout,
  acc whole `test_flip`). Seeds then train to that round and report the last evaluation.
- Sweeps: Optuna, 40 trials per method (33 Sobol, then TPE), no pruning, Adam fixed, learning rate in [1e-5, 1e-2]
  and weight decay in [1e-6, 1e-2] for all methods. Penalty ranges as on Colored MNIST: FedIG mu in [1.25e-5,
  1.25e-2] with beta = 0 and a non-binding lambda_min = -500 (which makes its update V-REx's at weight 1/(8 mu));
  V-REx weight in [10, 1e4]; FedIIR gamma in [1, 1e6]; FedSR l2r in [1e-4, 1e-1], cmi in [1e-5, 1e-2].
- Then 10 seeds (0-9) of each method's best configuration.

Selected hyperparameters (`results/synth01/best_synth01_testenv-cos-wu50-anneal250-adam.json`):

| method | lr | weight decay | penalty | round |
|---|---|---|---|---|
| FedAvg | 2.39e-4 | 4.1e-6 | - | 300 |
| FedIG | 1.15e-5 | 4.5e-6 | mu 9.09e-4 (w = 1/(8 mu) = 138) | 300 |
| V-REx | 4.07e-3 | 5.6e-5 | weight 313 | 750 |
| FedIIR | 7.75e-4 | 6.4e-5 | gamma 1.25e4 | 300 |
| FedSR | 3.47e-3 | 2.7e-4 | l2r 4.9e-3, cmi 1.1e-4 | 500 |

FedIG's learning rate lies at the lower edge of the searched range.

## Results

10 seeds, accuracy on `test_flip` at the round selected by the sweep (mean +- std); ID = mean accuracy on the two
training-environment holdouts.

| method | OOD (`test_flip`) | ID |
|---|---|---|
| V-REx | **0.704 +- 0.025** | 0.802 +- 0.002 |
| FedIG | **0.703 +- 0.020** | 0.799 +- 0.010 |
| FedIIR | 0.395 +- 0.168 | 0.638 +- 0.135 |
| FedAvg | 0.286 +- 0.094 | 0.835 +- 0.008 |
| FedSR | 0.204 +- 0.126 | 0.839 +- 0.010 |

- FedIG and V-REx tie and reach the invariant (shape-only) point: ID 0.80, OOD 0.70 against the 0.80 ceiling.
- FedAvg and FedSR stay near the spurious end (ID ~0.84, OOD 0.20-0.29).
- FedIIR is unstable across seeds: 4 of 10 end near chance even in distribution (ID 0.44-0.57).
- Per-seed values: `results/synth01/seeds.txt` (method, OOD, ID `train_a`, ID `train_b`).

## Accuracy on the line

All 200 sweep runs (5 methods x 40 trials), evaluated every 50 rounds (4000 checkpoints; W&B project `fedig`,
`config.dataset = synth01`; `results/synth01/synth01_ckpts.csv`), plotted as probit ID vs probit OOD
(`results/synth01/synth01_line_ckpts.png`):

- Above ID 0.80, every method's checkpoints lie on **one inverse line** from shape-only (0.80, 0.80) to
  background-only (0.85, 0.10): R = -0.91, probit slope -8.6 (2942 checkpoints). Below ID 0.80 checkpoints are
  undertrained (both accuracies low). Over all non-degenerate checkpoints (ID > 0.55) R = -0.49.
- Methods do not leave the line; they differ in where along it they stop. Best OOD per ID bin: 0.80 at ID 0.78-0.80,
  0.59 at 0.82-0.84, 0.38 at 0.84-0.86.
- Under a test-free selection (each run's checkpoint with the best mean ID holdout accuracy), every method sits at the
  spurious end (median OOD 0.14-0.20; one point per run, R = -0.59). The gains in the table therefore come from the
  test-domain selection, exactly as on Colored MNIST; with ID-only validation no method is distinguishable.
- The Optuna trials alone (`results/synth01/synth01_trials.csv`, `synth01_sweep_line.png`) show a *positive* trend,
  an artefact of the min(ID, OOD) selection, which only keeps checkpoints where ID ~ OOD.

## Preliminary experiments (for context or an appendix)

synth01 is one of several variants of a rendered "Blender shapes" generator; a fixed model zoo (FedAvg x {small CNN,
ResNet-18, pretrained ResNet-18} x 4 learning rates x 3 training-set sizes, plus 2-3 penalty strengths of each
invariance method; 58 runs per variant, 1000 rounds) decided which variant gives an inverse line:

| variant | shape evidence | result |
|---|---|---|
| base | box hides the object with p = 0.4 | no inverse line: ResNets reach the Bayes point "shape when visible, background when occluded" (ID 0.955, OOD 0.63); shape and background are complementary, not competing |
| partial occlusion (cube / sphere, or cube / rounded cube) | box hides a uniform fraction | positive line (R +0.97): enough shape survives that learning it is better in distribution too |
| small objects | object scale in [0.25, 1] | solved (1.00 everywhere) |
| label noise 0.25 | full view, noisy labels | inverse line (R -0.95), narrow (OOD 0.11-0.38) |
| **label noise 0.20 = synth01** | full view, noisy labels | inverse line (R -0.85 at selected checkpoints), OOD up to 0.53 in the zoo |

The lesson: an inverse line needs the spurious feature to be *more* predictive in distribution than the causal one
on every image (label noise), not merely on some images (occlusion), and the causal feature must not be trivially
learnable at that level.

## Points to disclose

- Selection uses the test environment (min of three accuracies), as the IRM / V-REx papers and our Colored MNIST
  experiments; under ID-only selection all methods coincide at the spurious end.
- One fixed render (seed 0); seeds vary training only. Two clients only (K = 2).
- The best FedIG learning rate is at the edge of its range.
- Model choice: ResNet-18 from scratch; a small CNN never left the background predictor.

## What the models learn (latent attribution, 19 Nov)

`scripts/synth01_latents.py`: each method's tuned config retrained for 5 seeds over the full 1000-round schedule, with
the logit margin `logit(sphere) - logit(cube)` stored at every evaluation on all 25k images and on a counterfactual
probe set (1000 scenes in the training nuisance range and 1000 in the shifted one, each rendered four times with
shape x background swapped and every other latent fixed; `render_blender_shapes.py --variant synth01 --probe 1000`).
Files: `results/synth01/latents/` (`latents_summary.csv`, `latents_trajectory.png`), `results/synth01/probe_samples.png`.

Theory (shape and background independent given y, so Bayes log-odds add): the counterfactual margin change from
flipping the shape is 2 log(0.8/0.2) = 2.77 for both the invariant and the ERM predictor; flipping the background
changes it by 0 (invariant) or 2 logit(0.85) = 3.47 (ERM on the pooled clients). On conflicting cues the invariant
predictor follows the shape always, ERM never.

| (5 seeds, mean) | shape effect | background effect | conflicts decided by shape | test_flip |
|---|---|---|---|---|
| theory: ERM pooled | 2.77 | 3.47 | 0.00 | 0.10 |
| theory: invariant | 2.77 (any scale) | 0 | 1.00 | 0.80 |
| all methods, round 250 (before the penalty) | 2.3-2.9 (FedIIR 0.5) | 2.5-3.6 | | 0.17-0.37 |
| FedAvg, tuned round | 2.75 | 3.19 | 0.38 | 0.36 |
| FedSR, tuned round | 2.32 | 3.15 | 0.29 | 0.32 |
| FedIG, tuned round | 2.23 | 1.14 | 0.85 | 0.70 |
| V-REx, tuned round | 0.39 | 0.22 | 0.89 | 0.72 |
| FedIIR, tuned round | 0.66 | 1.29 | 0.29 | 0.32 |

Scale-free version (`latents_flip_plane.png`): on the ID probes, the share of scenes whose predicted class flips
when only the shape changes (shape flip rate) and when only the background changes (background flip rate). Invariant
= (1, 0), ERM Bayes = (0, 1), constant predictor = (0, 0). A model that is right whenever both cues agree flips on
exactly one of the two, so the methods lie on the diagonal and the shape flip rate is the share of decisions made by
the shape: FedAvg 0.38, FedSR 0.29, FedIG 0.85, V-REx 0.89 (tuned round, 5 seeds); FedIIR falls below the diagonal
(0.17 / 0.66: often flips on neither, the near-constant predictor). On the shifted probes FedIG flips on neither in
96% of scenes (0.03 / 0.04): under the new camera / light it is a constant "cube" predictor.

- **ERM matches theory quantitatively.** Before the penalty switches on, every method sits at the predicted Bayes ERM
  point: shape effect about 2.8 and background effect about 3.5 logits (FedAvg 2.90 / 3.56 at round 250), i.e. it
  uses *both* latents with the Bayes weights. FedAvg then keeps both and grows overconfident (3.95 / 5.30 at round 1000).
- **FedIG and V-REx remove the background, not the shape.** After the switch their background effect collapses
  (FedIG 3.48 -> 0.73, V-REx 3.09 -> 0.20 at round 1000) while the shape effect stays, and conflicts are decided by
  the shape 85-89% of the time (theory 100%). The removal is incomplete: the background still carries about a third
  of the counterfactual effect (|bg| / (|bg| + |shape|) = 0.34 FedIG, 0.36 V-REx; 0 invariant, 0.56 ERM).
- **Same direction, different scale.** V-REx shrinks every logit (shape effect 0.39, margins ~0.1) whereas FedIG
  keeps a confident shape feature (2.2); their decisions and accuracies agree. FedIG's trajectory is stable after the
  switch; V-REx's oscillates (conflict share 0.65-0.97 between evaluations).
- **Risk equalisation (V-REx / FedIG's objective).** Cross-entropy on the two training holdouts: V-REx 0.598 / 0.613,
  FedIG 0.401 / 0.455, against FedAvg 0.274 / 0.423 (ERM is better on the more correlated client); the invariant
  predictor has 0.500 on both.
- **FedIIR's penalty kills both features** (shape and background effects -> 0 after the switch): an almost constant
  predictor, which explains its seeds with near-chance ID accuracy.
- **No label memorisation.** The margin does not follow the noisy label beyond shape and background, on training
  images any more than on held-out ones (regression coefficient <= 0.10); FedIG / V-REx fit noisy labels 9-14% of the
  time (invariant: 0%, background-only: ~85%).
- **Nuisances.** Regressing the margin on all latents (held-out / test images), FedIG's margin depends strongly on
  the light energy (2.4 logits per s.d., more than its shape coefficient 1.3), camera azimuth and background jitter:
  its "shape" feature is shading-based. Under the shifted camera / dimmer light (probe_shift, test_shift) it predicts
  "cube" almost always (mean margin -4.5; accuracy on agreeing cues 0.54, conflicts 0.50), so its invariance to the
  background does not carry over to the nuisance shift. V-REx is less affected in distribution (nuisance
  coefficients < 0.03 vs shape 0.14) but is also near chance on the shifted probes (0.64 / 0.36); FedSR, which keeps
  the background, is the most robust there (0.87 on agreeing cues).

### Sensitivity to the other latents (`scripts/synth01_nuisance_bins.py`)

Every nuisance is drawn independently of the label and the background, so binning images by one nuisance is a
randomised comparison. On the 12,000 ID-range images never trained on (train holdouts, `test_flip`, `test_neutral`),
share of predictions that follow the shape, per quintile of the nuisance (tuned round, 5 seeds; noise floor about
2-3 points):

| | FedIG | V-REx |
|---|---|---|
| overall | 0.91 | 0.94 |
| camera azimuth / elevation / distance, object position / rotation | spread <= 3 pts | spread <= 3.4 pts |
| light azimuth | 0.90-0.92 | 0.90-0.96 |
| background colour jitter (darker -> brighter) | 0.92 -> 0.88 | 0.97 -> 0.89 |
| **light energy (2.5 -> 4.0, quintiles)** | **0.88, 0.96, 0.98, 0.93, 0.83** | **0.99, 0.99, 0.97, 0.92, 0.81** |
| test_shift (side camera, dimmer, opposite light) | 0.55 (predicts "cube" 98%) | 0.58 (predicts "cube" 84%) |

- Geometry (camera, object placement) does not matter within the training range; lighting does. Both methods' shape
  decisions degrade by 15-19 points in the brightest fifth of scenes (FedIG also in the dimmest): the shape cue they
  learned is shading, which strong light washes out.
- Outside the training range (test_shift) both fall to chance on the shape and collapse to one class; FedAvg (0.59)
  and FedSR (0.69) are no worse, because they lean on the background, whose correlation test_shift keeps (rho 0.9).
- FedAvg / FedSR show smaller lighting effects (<= 10 points) only because they mostly decide by the background.
