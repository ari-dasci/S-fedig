#!/usr/bin/env bash
# PACS leave-one-domain-out pipeline; see scripts/run_domainbed_loo.sh for the stages and settings.
DATASET=pacs exec "$(dirname "$0")/run_domainbed_loo.sh" "$@"
