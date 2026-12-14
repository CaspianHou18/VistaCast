#!/bin/bash

# Score every step checkpoint of one rollout stage on held-out years
# (MODEL_NAME, MODEL_VERSION; see eval/score_rollout_checkpoint.py).

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python eval/score_rollout_checkpoint.py
