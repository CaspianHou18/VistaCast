#!/bin/bash

# Ensemble evaluation of a flow checkpoint on the test year. Defaults are the paper protocol:
# 50 members plus the deterministic control, every init date of 2022, one sampling step,
# perturbation gain 1.05 ramped to lead 44 (set in eval/eval_ensemble.py; PERTURBATION_GAIN=1.0
# turns it off), all metrics.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

MODEL_SPEC="${MODEL_SPEC:-vistacast_flow_colored_1.5deg:14}"  # model_name:version of a rollout flow checkpoint
ENSEMBLE_NAME="${ENSEMBLE_NAME:-vistacast_ens_colored}"
EVAL_VERSION="${EVAL_VERSION:-0}"
EVAL_YEARS_TEXT="${EVAL_YEARS_TEXT:-2022}"
# init dates are split across this many GPUs, by default all visible ones
DEVICES="${DEVICES:-$(python -c 'import torch; print(max(torch.cuda.device_count(), 1))')}"
SHARDS="${SHARDS:-1}"    # or across this many separate runs, each started with its SHARD
SHARD="${SHARD:-0}"
METRICS_TEXT="${METRICS_TEXT:-all}"
INIT_STRIDE="${INIT_STRIDE:-1}"
MEMBERS_PER_MODEL="${MEMBERS_PER_MODEL:-50}"
BIWEEKLY="${BIWEEKLY:-true}"
NUM_SAMPLING_STEPS="${NFE:-${NUM_SAMPLING_STEPS:-1}}"
BATCH_SIZE="${BATCH_SIZE:-1}"    # init dates per batch
NUM_WORKERS="${NUM_WORKERS:-7}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"

export MODEL_SPEC ENSEMBLE_NAME EVAL_VERSION EVAL_YEARS_TEXT DEVICES SHARDS SHARD INIT_STRIDE
export MEMBERS_PER_MODEL BIWEEKLY NUM_SAMPLING_STEPS BATCH_SIZE NUM_WORKERS DATA_ROOT
export PYTHONUNBUFFERED=1

read -r -a METRICS <<< "${METRICS_TEXT}"

echo "Evaluating ${MODEL_SPEC} as ensemble ${ENSEMBLE_NAME} version ${EVAL_VERSION}"
echo "Years: ${EVAL_YEARS_TEXT}; GPUs: ${DEVICES}; shard ${SHARD} of ${SHARDS}; members: ${MEMBERS_PER_MODEL}; NFE: ${NUM_SAMPLING_STEPS}; metrics: ${METRICS_TEXT}"
echo "Leads: 1-44; biweekly: ${BIWEEKLY}; init stride: ${INIT_STRIDE}"
python eval/eval_ensemble.py --metrics "${METRICS[@]}"
