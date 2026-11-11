#!/usr/bin/env bash
# CMNIST: why does FedIG trail V-REx when, at K=2, both follow the same Danskin gradient direction?
#
# All variants are FedIG translated from V-REx's best hotpatch trial (w 2523, lr 3.64e-3, wd 2.42e-6, round 1200 of a
# 2000-round cosine schedule): mu = 1/(8 w), beta 0 (no momentum), lambda_min -500 (not binding). One change each:
#   A  as is                          -> FedIG with V-REx's hyperparameters, expected about 0.5 like the sweep
#   B  weight decay x w (6.1e-3)      -> the coupled L2 that V-REx gets from dividing its objective by w
#   C  --penalty-rescale              -> V-REx's division itself (L2 and Adam's scale at the switch), expected ~0.666
# Reference: V-REx seeds 0.666 +- 0.015 (W&B fedig-best-configs).
#
# Usage: scripts/cmnist_fedig_vrex_ablation.sh [variants] [seeds]   e.g.  scripts/cmnist_fedig_vrex_ablation.sh "A B C" "0 1 2 3 4"
set -euo pipefail

VARIANTS="${1:-A B C}"
SEEDS="${2:-0 1 2 3 4}"

W=2523.1395994234713
WD=2.4191858038143734e-06
MU=$(python3 -c "print(1 / (8 * $W))")
WD_X_W=$(python3 -c "print($WD * $W)")

COMMON=(
  --method fedig --dataset irm_prob_colored_mnist --model simple_cnn
  --val-source test_env --selection-metric val_wga
  --rounds 1200 --lr-decay-rounds 2000 --eval-every 100 --batch-size 1024 --precision float32
  --optimizer adam --lr 0.0036358001085653583 --warmup-rounds 100 --penalty-anneal-rounds 500
  --mu "$MU" --beta 0 --lambda-min -500
  --wandb-project fedig-best-configs
)

for v in $VARIANTS; do
  case "$v" in
    A) extra=(--weight-decay "$WD") ;;
    B) extra=(--weight-decay "$WD_X_W") ;;
    C) extra=(--weight-decay "$WD" --penalty-rescale) ;;
    *) echo "unknown variant $v" >&2; exit 1 ;;
  esac
  for s in $SEEDS; do
    echo "=== variant $v seed $s ==="
    uv run python scripts/run_federated.py "${COMMON[@]}" "${extra[@]}" --seed "$s" \
      --wandb-group "cmnist-fedig-vrex-ablation-$v" --wandb-name "ablation-$v-seed$s"
  done
done
