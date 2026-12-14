#!/bin/bash

# Scores of the daily climatology on the test year, the reference of the skill scores.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

EVAL_YEARS_TEXT="${EVAL_YEARS_TEXT:-2022}"
METRICS_TEXT="${METRICS_TEXT:-all}"
DEVICES="${DEVICES:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"

export ACTIVE_RESOLUTION="1.5deg"
export DATA_ROOT EVAL_BATCH_SIZE EVAL_NUM_WORKERS
export PYTHONUNBUFFERED=1

CLIM_PATH="${DATA_ROOT}/daily_clim_daily_mean_1981_to_2010_7_dw-240x121_equiangular_with_poles_conservative.zarr"
ERA5_PATH="${DATA_ROOT}/era5_1.5deg_full_stored_daily/2022"
if [ ! -d "${CLIM_PATH}" ] || [ ! -d "${ERA5_PATH}" ]; then
    echo "Missing 1.5-degree climatology or 2022 ERA5 data under ${DATA_ROOT}" >&2
    exit 1
fi

read -r -a EVAL_YEARS <<< "${EVAL_YEARS_TEXT}"
read -r -a METRICS <<< "${METRICS_TEXT}"

echo "Evaluating spatial climatology for ${EVAL_YEARS_TEXT}; metrics: ${METRICS_TEXT}"
python eval/eval_clim.py \
    --eval_years "${EVAL_YEARS[@]}" \
    --metrics "${METRICS[@]}" \
    --devices "${DEVICES}"
