#!/usr/bin/env bash
# ==============================================================================
# FedIG Dataset Downloader Wrapper
#
# Usage:
#   ./scripts/download_datasets.sh [--data-dir DIR] [--dataset DATASET] [--mock]
#
# Datasets:
#   all (default), mnist, pacs, vlcs, waterbirds, camelyon17, fed_isic2019
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

DATA_DIR="${DATA_DIR:-${FEDIG_DATA_DIR:-${FEDDACI_DATA_DIR:-"${PROJECT_ROOT}/data"}}}"
DATASET="all"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)
      if [[ $# -lt 2 ]]; then
        echo "Error: --data-dir requires a directory path argument." >&2
        exit 1
      fi
      DATA_DIR="$2"
      shift 2
      ;;
    --dataset)
      if [[ $# -lt 2 ]]; then
        echo "Error: --dataset requires a dataset argument (all, mnist, pacs, vlcs, waterbirds, camelyon17)." >&2
        exit 1
      fi
      DATASET="$2"
      shift 2
      ;;
    --mock)
      EXTRA_ARGS+=("--mock")
      shift
      ;;
    --force)
      EXTRA_ARGS+=("--force")
      shift
      ;;
    --no-unpack)
      EXTRA_ARGS+=("--no-unpack")
      shift
      ;;
    --to-arrayrecord)
      EXTRA_ARGS+=("--to-arrayrecord")
      shift
      ;;
    --image-size)
      EXTRA_ARGS+=("--image-size" "$2")
      shift 2
      ;;
    --help|-h)
      echo "Usage: $0 [--data-dir DIR] [--dataset all|mnist|pacs|vlcs|waterbirds|camelyon17|fed_isic2019] [--mock] [--force] [--no-unpack] [--to-arrayrecord] [--image-size SIZE]"
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "Running FedIG dataset download..."
echo "Target data directory: ${DATA_DIR}"
echo "Dataset:               ${DATASET}"

if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  "${PROJECT_ROOT}/.venv/bin/python" "${SCRIPT_DIR}/download_datasets.py" --data-dir "${DATA_DIR}" --dataset "${DATASET}" "${EXTRA_ARGS[@]}"
elif command -v uv &> /dev/null; then
  uv run python "${SCRIPT_DIR}/download_datasets.py" --data-dir "${DATA_DIR}" --dataset "${DATASET}" "${EXTRA_ARGS[@]}"
elif command -v python3 &> /dev/null; then
  python3 "${SCRIPT_DIR}/download_datasets.py" --data-dir "${DATA_DIR}" --dataset "${DATASET}" "${EXTRA_ARGS[@]}"
elif command -v python &> /dev/null; then
  python "${SCRIPT_DIR}/download_datasets.py" --data-dir "${DATA_DIR}" --dataset "${DATASET}" "${EXTRA_ARGS[@]}"
else
  echo "Error: Neither project .venv, uv, python3, nor python was found on PATH." >&2
  exit 1
fi
