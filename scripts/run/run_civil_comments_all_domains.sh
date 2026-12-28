#!/usr/bin/env bash
# CivilComments leave-one-group-out on all 16 identity x toxicity groups, one domain at a time on a single GPU:
# sweeps of every method (40 FedIG / 30 baseline trials) -> best config per method -> 10 seeds, then the next domain.
# Every sweep trial and seed run goes to one W&B group (default civil_comments_loo16, project fedig); run names and
# tags carry the kind (sweep_ / seed_), method, held-out group and trial / seed.
#
# Kept apart from the canonical male_toxic / male_nontoxic results: own Optuna DBs (${STORAGE_PREFIX}_<domain>.db),
# best configs in $CONFIG_DIR, logs in $LOG_DIR. Rerunning the same command resumes (see run_domainbed_loo.sh).
#
# Usage (every setting can be overridden through the environment, e.g. a smoke test):
#   ./scripts/run/run_civil_comments_all_domains.sh
#   DOMAINS="female_toxic female_nontoxic" ./scripts/run/run_civil_comments_all_domains.sh
#   ROUNDS=128 FEDIG_TRIALS=2 TRIALS=1 SEEDS=0 WANDB_MODE=offline ./scripts/run/run_civil_comments_all_domains.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# Paper order (fedig/data/civil_comments.py: CIVIL_COMMENTS_GROUPS): Env 2i = toxic, 2i + 1 = non-toxic.
ALL_GROUPS=""
for identity in male female LGBTQ christian muslim other_religions black white; do
    ALL_GROUPS+="${identity}_toxic ${identity}_nontoxic "
done

CAMPAIGN=${CAMPAIGN:-civil_comments_loo16}
export DATASET=civil_comments
export DOMAINS=${DOMAINS:-${ALL_GROUPS% }}
export PARALLEL=1  # one GPU, one run at a time
export WANDB_GROUP=${WANDB_GROUP:-$CAMPAIGN}
export WANDB_PROJECT=${WANDB_PROJECT:-fedig}  # sweeps and seeds in the same project, so it is one group
export STORAGE_PREFIX=${STORAGE_PREFIX:-optuna_$CAMPAIGN}
export CONFIG_DIR=${CONFIG_DIR:-configs/$CAMPAIGN}
export LOG_DIR=${LOG_DIR:-logs/$CAMPAIGN}
export SEEDS=${SEEDS:-0,1,2,3,4,5,6,7,8,9}
export FEDIG_TRIALS=${FEDIG_TRIALS:-40}
export TRIALS=${TRIALS:-30}

if [[ -z "${STAGES:-}" ]]; then
    STAGES="sweep export seeds"
    # Extract the DistilBERT features only when no embeddings file is found.
    if ! uv run python -c "
import os, sys
from fedig.data.civil_comments import CIVIL_COMMENTS_EMBEDDINGS, resolve_civil_comments_dir
root = resolve_civil_comments_dir(sys.argv[1] or None)
sys.exit(0 if root and os.path.isfile(os.path.join(root, CIVIL_COMMENTS_EMBEDDINGS)) else 1)
" "${DATA_DIR:-}"; then
        echo "No ${DATASET} DistilBERT embeddings found: adding the extract stage"
        STAGES="extract $STAGES"
    fi
fi
export STAGES

echo "CivilComments all-domain campaign '$CAMPAIGN': W&B $WANDB_PROJECT/$WANDB_GROUP, stages: $STAGES"
echo "Domains: $DOMAINS"
exec ./scripts/run/run_domainbed_loo.sh
