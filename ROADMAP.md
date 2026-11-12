# Research roadmap

FedIG is a dual form of V-REx. By Danskin's theorem its update Σ_k λ*_k ∇R_k is the gradient of
R̄ + μ·Var(R) over client risks, computed without cross-client gradients for the variance term. Risk extrapolation can
only beat ERM/FedAvg where *accuracy on the line* (Miller et al., 2021) breaks, i.e. under spurious correlations
whose strength differs across clients. Under natural shifts (PACS, VLCS, Fed-ISIC) FedIG ≈ FedAvg is the expected result.
The benchmarks and analyses below are chosen to test that claim.

## 1. Accuracy-on-the-line scatter (next)
`scripts/plot_accuracy_on_the_line.py`:
- Pull every sweep trial from wandb (project `fedig`, groups `<method>-sweep-<dataset>...`).
- x = in-distribution accuracy (best validation accuracy of the trial), y = OOD test accuracy (worst-group
  accuracy for group datasets), both probit-scaled, with a linear fit per benchmark as in Miller et al.
- One panel per benchmark: PACS, Fed-ISIC2019, Waterbirds, CMNIST, then CelebA and Spawrious. Overlay the FedIG
  and FedAvg best-config seeds.
- Expected: PACS and ISIC on the line, with FedIG ≈ FedAvg; Waterbirds and CMNIST off it, with FedIG above.
- Also use it as a filter: a new benchmark whose FedAvg sweep lies on the line is not informative for FedIG.

## 2. Spurious-correlation benchmarks
- [x] Waterbirds (Beta-skew clients). Extreme skew, 5 seeds: FedIG WGA 78.7 ± 4.2 vs FedAvg 70.1 ± 1.0.
- [ ] CelebA, Blond_Hair vs Male (Beta-skew clients, frozen ResNet-50 embeddings or end-to-end).
- [ ] Spawrious O2O/M2M × easy/medium/hard (official environments split into clients, plus a Beta-skew mode).

## 3. Statistics
- 10 seeds with paired per-seed comparisons for every benchmark (Waterbirds currently has 5).
- Fed-ISIC2019: add held-out centers 1, 4 and 5.

## 4. Protocols to disclose
- CMNIST: hyperparameters and the round are selected on min(env 0, env 1, test), the IRM / V-REx protocol, which reads
  test and which the paper discloses, along with our differences from their setup (see docs/datasets.md). Also report a
  no-peeking variant (selection on worst-client validation).
- Waterbirds and CelebA: selection on group-labelled validation worst-group accuracy (Sagawa et al.).

## 5. Later
- A medical shortcut benchmark: chest X-rays with the hospital as a nuisance correlated with prevalence (clients =
  hospitals).
- MetaShift (natural images with controlled spurious context).
- A CPU workaround for the XLA `lax.map` miscompile (`scripts/check_eval_loop.py`); GPU runs are unaffected.
