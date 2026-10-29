#!/usr/bin/env bash
# DomainBed leave-one-domain-out pipeline for DATASET=pacs|vlcs|covid_cxr|civil_comments, one held-out domain at a time:
#   convert  ArrayRecord bundle <dataset>_<domain>_*       (scripts/convert_<dataset>_to_arrayrecord.py)
#   extract  frozen ResNet-18 features of that bundle      (INPUT_MODE=embeddings only; scripts/extract_embeddings.py)
#            civil_comments: DistilBERT features of every comment, once (it has no bundles, nothing to convert)
#   sweep    Optuna sweeps of every method                 (study <method>-sweep-<dataset>-domain-<domain>-..., own DB)
#   export   best trial per method -> configs/best_<dataset>_<domain>.json
#   seeds    best configs over SEEDS                       (wandb group <method>_<dataset>_<domain>_<model>)
#
# Usage (from anywhere; every setting below can be overridden through the environment):
#   ./scripts/run_domainbed_loo.sh                       (PACS; ./scripts/run_pacs_loo.sh is the same)
#   DATASET=vlcs ./scripts/run_domainbed_loo.sh
#   DATA_DIR=/raid/data/PACS PARALLEL=2 ./scripts/run_domainbed_loo.sh
#   DOMAINS="sketch photo" STAGES="export seeds" ./scripts/run_domainbed_loo.sh
#   DATASET=covid_cxr INPUT_MODE=embeddings ./scripts/run_domainbed_loo.sh   (frozen ResNet-18 + MLP head; studies,
#                                    configs and wandb groups get an "embeddings" suffix, so they never mix)
#   DATASET=civil_comments ./scripts/run_domainbed_loo.sh  (16 identity x toxicity groups; DistilBERT + MLP head)
#
# Each domain writes its own Optuna DB (sqlite:///${STORAGE_PREFIX}_<domain>.db), so domains can run
# in parallel without SQLite lock contention, and a rerun resumes the same studies instead of mixing
# them with older sweeps. Logs go to ${LOG_DIR}/<domain>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1  # stream progress through tee and into the logs instead of block-buffering it

DATASET=${DATASET:-pacs}
case $DATASET in
    pacs) DEFAULT_DOMAINS="art_painting cartoon photo sketch" ;;
    vlcs) DEFAULT_DOMAINS="Caltech101 LabelMe SUN09 VOC2007" ;;
    covid_cxr) DEFAULT_DOMAINS="covid_chestxray covid_qu_ex" ;;  # the two inverse-line sources (Salaudeen et al.)
    # Env 1 (the paper's inverse-line headline, R = -0.47) and its positive counterpart Env 0 (R = +0.28)
    civil_comments) DEFAULT_DOMAINS="male_nontoxic male_toxic" INPUT_MODE=embeddings MODEL=${MODEL:-mlp} ;;
    *) echo "DATASET must be pacs, vlcs, covid_cxr or civil_comments, got '$DATASET'" >&2; exit 1 ;;
esac
DOMAINS=${DOMAINS:-$DEFAULT_DOMAINS}
MODEL=${MODEL:-resnet18}
INPUT_MODE=${INPUT_MODE:-images}  # images (fine-tuned ResNet-18) | embeddings (frozen ResNet-18 + MLP head)
case $DATASET/$INPUT_MODE in
    civil_comments/*) DEFAULT_STAGES="extract sweep export seeds" ;;
    */images) DEFAULT_STAGES="convert sweep export seeds" ;;
    */embeddings) DEFAULT_STAGES="convert extract sweep export seeds" ;;
    *) echo "INPUT_MODE must be images or embeddings, got '$INPUT_MODE'" >&2; exit 1 ;;
esac
STAGES=${STAGES:-$DEFAULT_STAGES}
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
log_suffix=""
[[ $INPUT_MODE == embeddings && $DATASET != civil_comments ]] && log_suffix=_embeddings  # never mix with fine-tuned logs
LOG_DIR=${LOG_DIR:-logs/${DATASET}_loo${log_suffix}}
read -r -a extra_args <<<"${EXTRA_ARGS:-}"  # passed to every training command, e.g. EXTRA_ARGS="--no-log"

data_args=()
[[ -n "${DATA_DIR:-}" ]] && data_args=(--data-dir "$DATA_DIR")
# Options that define the study names, so sweep and export must agree on them.
study_args=(--datasets "$DATASET" --model "$MODEL" --rounds "$ROUNDS" --eval-every "$EVAL_EVERY" --metric "$METRIC"
    --input-mode "$INPUT_MODE")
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
        uv run python scripts/run_best_configs.py --datasets "$DATASET" --model "$MODEL" "${train_args[@]}" \
            --methods "fedig,$BASELINES" --test-domain "$domain" --seeds "$SEEDS" \
            --rounds "$ROUNDS" --eval-every "$EVAL_EVERY" --metric "$METRIC" --input-mode "$INPUT_MODE"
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
if has_stage extract && [[ $DATASET == civil_comments ]]; then
    echo "extracting DistilBERT features of every comment"
    uv run --extra text python scripts/extract_embeddings.py --dataset civil_comments \
        ${data_args[@]+"${data_args[@]}"} 2>&1 | tee "$LOG_DIR/extract.log"
elif has_stage extract; then
    echo "[$DOMAINS] extracting frozen ResNet-18 features"
    uv run python scripts/extract_embeddings.py --dataset "$DATASET" --test-domain "${DOMAINS// /,}" \
        ${data_args[@]+"${data_args[@]}"} 2>&1 | tee "$LOG_DIR/extract.log"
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
