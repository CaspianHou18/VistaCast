#!/bin/bash

# Daily (leads 1-44) and biweekly scores of the deterministic model on the test year.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

MODEL_NAME="${MODEL_NAME:-vistacast_main_1.5deg}"
# Empty VERSION_NUM takes the newest version that holds a checkpoint.
VERSION_NUM="${VERSION_NUM:-$(find "logs/${MODEL_NAME}/lightning_logs" -maxdepth 3 -name '*step=*.ckpt' 2>/dev/null |
    sed 's|.*/version_\([0-9]*\)/.*|\1|' | sort -n | tail -n 1)}"
if [ -z "${VERSION_NUM}" ]; then
    echo "Error: no checkpoint found under logs/${MODEL_NAME}/lightning_logs; set VERSION_NUM." >&2
    exit 1
fi
EVAL_YEARS_TEXT="${EVAL_YEARS_TEXT:-2022}"
DEVICES="${DEVICES:-auto}"
METRICS_TEXT="${METRICS_TEXT:-all}"
BIWEEKLY_METRICS_TEXT="${BIWEEKLY_METRICS_TEXT:-rmse acc sdiv}"
RUN_BIWEEKLY_EVAL="${RUN_BIWEEKLY_EVAL:-true}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-0}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"

export ACTIVE_RESOLUTION="1.5deg"
export DATA_ROOT EVAL_BATCH_SIZE EVAL_NUM_WORKERS
export PYTHONUNBUFFERED=1

read -r -a EVAL_YEARS <<< "${EVAL_YEARS_TEXT}"
read -r -a METRICS <<< "${METRICS_TEXT}"
read -r -a BIWEEKLY_METRICS <<< "${BIWEEKLY_METRICS_TEXT}"

echo "Evaluating ${MODEL_NAME} version ${VERSION_NUM} for years: ${EVAL_YEARS_TEXT}; metrics: ${METRICS_TEXT}"
python eval/eval.py \
    --model_name "${MODEL_NAME}" \
    --eval_years "${EVAL_YEARS[@]}" \
    --version_num "${VERSION_NUM}" \
    --devices "${DEVICES}" \
    --metrics "${METRICS[@]}"

if [ "${RUN_BIWEEKLY_EVAL}" = true ]; then
    python eval/eval_biweekly.py \
        --model_name "${MODEL_NAME}" \
        --eval_years "${EVAL_YEARS[@]}" \
        --version_num "${VERSION_NUM}" \
        --devices "${DEVICES}" \
        --metrics "${BIWEEKLY_METRICS[@]}"
fi
