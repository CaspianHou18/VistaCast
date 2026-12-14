#!/bin/bash

# Depth-1 to 4 transitions of the deterministic model on the training years, then the residual
# statistics and spectra that define the structured source of the flow model.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

# Set a completed stage to false when resuming the pipeline.
RUN_DUMP="${RUN_DUMP:-true}"
RUN_STATS="${RUN_STATS:-true}"
RUN_SPECTRA="${RUN_SPECTRA:-true}"
MODEL_NAME="${MODEL_NAME:-vistacast_main_1.5deg}"
VERSION_NUM="${VERSION_NUM:-16}"    # the last stage of scripts/run_train.sh
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
VISTACAST_DUMP_DIR="${VISTACAST_DUMP_DIR:-${DATA_ROOT}/vistacast_main_dump}"
export MODEL_NAME VERSION_NUM DATA_ROOT VISTACAST_DUMP_DIR
export PYTHONUNBUFFERED=1

if [ "${RUN_DUMP}" = true ]; then
    echo "Dumping ${MODEL_NAME} version ${VERSION_NUM} depth-1 to 4 transitions to ${VISTACAST_DUMP_DIR}"
    python data/dump_forecasts.py
fi

if [ "${RUN_STATS}" = true ]; then
    echo "Computing residual mean/std statistics"
    python data/compute_residual_stats.py
fi

if [ "${RUN_SPECTRA}" = true ]; then
    if [ ! -f "${VISTACAST_DUMP_DIR}/residual_stats.h5" ]; then
        echo "Error: residual_stats.h5 not found. Enable RUN_STATS or generate it first." >&2
        exit 1
    fi
    echo "Computing residual spectral statistics"
    python data/compute_residual_spectra.py
fi
