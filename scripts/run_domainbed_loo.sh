#!/usr/bin/env bash
# DomainBed leave-one-domain-out pipeline for DATASET=pacs|vlcs|covid_cxr, one held-out test domain at a time:
#   convert  ArrayRecord bundle <dataset>_<domain>_*       (scripts/convert_<dataset>_to_arrayrecord.py)
#   sweep    Optuna sweeps of every method                 (study <method>-sweep-<dataset>-domain-<domain>-..., own DB)
#   export   best trial per method -> configs/best_<dataset>_<domain>.json
#   seeds    best configs over SEEDS                       (wandb group <method>_<dataset>_<domain>_resnet18)
#
# Usage (from anywhere; every setting below can be overridden through the environment):
#   ./scripts/run_domainbed_loo.sh                       (PACS; ./scripts/run_pacs_loo.sh is the same)
#   DATASET=vlcs ./scripts/run_domainbed_loo.sh
#   DATA_DIR=/raid/data/PACS PARALLEL=2 ./scripts/run_domainbed_loo.sh
#   DOMAINS="sketch photo" STAGES="export seeds" ./scripts/run_domainbed_loo.sh
#
# Each domain writes its own Optuna DB (sqlite:///${STORAGE_PREFIX}_<domain>.db), so domains can run
# in parallel without SQLite lock contention, and a rerun resumes the same studies instead of mixing
# them with older sweeps. Logs go to ${LOG_DIR}/<domain>.log.
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=${DATASET:-pacs}
case $DATASET in
    pacs) DEFAULT_DOMAINS="art_painting cartoon photo sketch" ;;
    vlcs) DEFAULT_DOMAINS="Caltech101 LabelMe SUN09 VOC2007" ;;
    covid_cxr) DEFAULT_DOMAINS="covid_chestxray covid_qu_ex" ;;  # the two inverse-line sources (Salaudeen et al.)
    *) echo "DATASET must be pacs, vlcs or covid_cxr, got '$DATASET'" >&2; exit 1 ;;
esac
DOMAINS=${DOMAINS:-$DEFAULT_DOMAINS}
STAGES=${STAGES:-"convert sweep export seeds"}
SEEDS=${SEEDS:-0,1,2,3,4,5,6,7,8,9}
ROUNDS=${ROUNDS:-5120}
EVAL_EVERY=${EVAL_EVERY:-64}
ROUNDS_PER_STEP=${ROUNDS_PER_STEP:-16}
METRIC=${METRIC:-val_acc}
FEDIG_TRIALS=${FEDIG_TRIALS:-40}  # FedIG searches 6 dimensions, the baselines 3-6
TRIALS=${TRIALS:-30}
BASELINES=${BASELINES:-fedavg,fedsr,fediir,vrex}
STORAGE_PREFIX=${STORAGE_PREFIX:-optuna_${DATASET}_v2}
PARALLEL=${PARALLEL:-1}  # domains run concurrently (the H100 is far from saturated by one run)
LOG_DIR=${LOG_DIR:-logs/${DATASET}_loo}
read -r -a extra_args <<<"${EXTRA_ARGS:-}"  # passed to every training command, e.g. EXTRA_ARGS="--no-log"

data_args=()
[[ -n "${DATA_DIR:-}" ]] && data_args=(--data-dir "$DATA_DIR")
# Options that define the study names, so sweep and export must agree on them.
study_args=(--datasets "$DATASET" --model resnet18 --rounds "$ROUNDS" --eval-every "$EVAL_EVERY" --metric "$METRIC")
train_args=(--pretrained --rounds-per-step "$ROUNDS_PER_STEP" ${data_args[@]+"${data_args[@]}"}
    ${extra_args[@]+"${extra_args[@]}"})

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

run_domain() {
    local domain=$1
    local storage="sqlite:///${STORAGE_PREFIX}_${domain}.db"
    local sweep=(uv run python scripts/run_all_sweeps.py "${study_args[@]}" "${train_args[@]}"
        --test-domain "$domain" --storage "$storage")

    if has_stage sweep; then
        echo "[$domain] sweeps -> $storage"
        "${sweep[@]}" --methods fedig --n-trials "$FEDIG_TRIALS"
        "${sweep[@]}" --methods "$BASELINES" --n-trials "$TRIALS"
    fi
    if has_stage export; then
        echo "[$domain] exporting best configs -> configs/best_${DATASET}_${domain}.json"
        uv run python scripts/export_best_configs.py "${study_args[@]}" \
            --methods "fedig,$BASELINES" --test-domain "$domain" --storage "$storage"
    fi
    if has_stage seeds; then
        echo "[$domain] best configs over seeds $SEEDS"
        uv run python scripts/run_best_configs.py --datasets "$DATASET" --model resnet18 "${train_args[@]}" \
            --methods "fedig,$BASELINES" --test-domain "$domain" --seeds "$SEEDS" \
            --rounds "$ROUNDS" --eval-every "$EVAL_EVERY" --metric "$METRIC"
    fi
}

mkdir -p "$LOG_DIR"
if has_stage convert; then
    for domain in $DOMAINS; do
        echo "[$domain] converting ArrayRecord bundle"
        uv run python scripts/convert_"${DATASET}"_to_arrayrecord.py --test-domain "$domain" \
            ${data_args[@]+"${data_args[@]}"} 2>&1 | tee "$LOG_DIR/convert_${domain}.log"
    done
fi

failed=0
running=0
for domain in $DOMAINS; do
    if ((running >= PARALLEL)); then
        wait -n || failed=1
        running=$((running - 1))
    fi
    echo "[$domain] started (log: $LOG_DIR/$domain.log)"
    run_domain "$domain" >"$LOG_DIR/$domain.log" 2>&1 &
    running=$((running + 1))
done
while ((running > 0)); do
    wait -n || failed=1
    running=$((running - 1))
done

if has_stage seeds; then
    echo "Per-seed summaries:"
    for domain in $DOMAINS; do
        grep -E "^\s+\S+\s+\| ${DATASET}\s+\| test " "$LOG_DIR/$domain.log" || echo "  [$domain] no summary (see log)"
    done
fi
exit $failed
