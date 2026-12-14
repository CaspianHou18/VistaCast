#!/bin/bash

# Deterministic backbone: a 17-stage rollout curriculum from 1 to 42 days. Stage k resumes
# from stage k - 1 and writes logs/<model_name>/lightning_logs/version_<k - 1>, so the final
# model is version 16. Run with the conda environment active; uses all visible GPUs.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
export ACTIVE_RESOLUTION="1.5deg"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BASE_CONFIG="${BASE_CONFIG:-vistacast/configs/vistacast_deterministic.yaml}"
FORECAST_CONDITION="${FORECAST_CONDITION:-true}"    # false trains without the calendar and lead condition
TRAIN_SEED="${TRAIN_SEED:-3407}"
VAL_CHECK_MIN_N_STEP="${VAL_CHECK_MIN_N_STEP:-12}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-1.0}"
FIXED_STEP_MIN_N_STEP="${FIXED_STEP_MIN_N_STEP:-14}"
FIXED_STEP_MAX_STEPS="${FIXED_STEP_MAX_STEPS:-600}"

case "${FORECAST_CONDITION}" in
    true|false) ;;
    *) echo "Error: FORECAST_CONDITION must be true or false; got '${FORECAST_CONDITION}'." >&2; exit 1 ;;
esac

CONFIG_RESOLUTION=$(yq e '.resolution // ""' "${BASE_CONFIG}")
if [ -n "${CONFIG_RESOLUTION}" ] && [ "${CONFIG_RESOLUTION}" != "${ACTIVE_RESOLUTION}" ]; then
    echo "Error: ${BASE_CONFIG} selects ${CONFIG_RESOLUTION}, but ACTIVE_RESOLUTION=${ACTIVE_RESOLUTION}." >&2
    exit 1
fi

MODEL_NAME=$(yq e '.model_args.model_name' "${BASE_CONFIG}")
MODEL_NAME="${MODEL_NAME%_1.5deg}"
if [ "${FORECAST_CONDITION}" = false ]; then
    MODEL_NAME="${MODEL_NAME}_no_forecast_condition"
fi
MODEL_NAME="${MODEL_NAME}_1.5deg"
LOG_DIR_BASE="logs/${MODEL_NAME}/lightning_logs"
echo "Forecast condition: ${FORECAST_CONDITION}; model name: ${MODEL_NAME}; seed: ${TRAIN_SEED}"

find_latest_version_num() {
    local latest_version_dir

    if [ ! -d "${LOG_DIR_BASE}" ]; then
        return
    fi
    latest_version_dir=$(ls -td "${LOG_DIR_BASE}"/version_* 2>/dev/null | head -n 1)
    if [ -n "${latest_version_dir}" ]; then
        basename "${latest_version_dir}" | cut -d'_' -f2
    fi
}

run_training_stage() {
    local n_step=$1
    local batch_size=$2
    local epochs=$3
    local learning_rate=$4
    local stage_num=$5
    local stage_max_steps=$6
    local t_max=$((epochs * 90 / 100))
    local max_steps=-1
    local val_check_interval=1.0
    local temp_config="${TMPDIR:-/tmp}/vistacast_$$_${FORECAST_CONDITION}_stage_${stage_num}_${n_step}.yaml"
    local resume_opts=()

    if [ "${t_max}" -lt 1 ]; then
        t_max=1
    fi
    if [ "${n_step}" -ge "${VAL_CHECK_MIN_N_STEP}" ]; then
        val_check_interval="${VAL_CHECK_INTERVAL}"
    fi
    if [ -n "${stage_max_steps}" ]; then
        max_steps="${stage_max_steps}"
    elif [ "${n_step}" -ge "${FIXED_STEP_MIN_N_STEP}" ]; then
        max_steps="${FIXED_STEP_MAX_STEPS}"
    fi
    echo "Stage ${stage_num}: n_step=${n_step}, batch_size=${batch_size}, epochs=${epochs}, lr=${learning_rate}"
    echo "Max steps: ${max_steps}; cosine t_max: ${t_max}; validation interval: ${val_check_interval}"

    yq e ".seed = ${TRAIN_SEED} | \
          .model_args.forecast_condition = ${FORECAST_CONDITION} | \
          .model_args.model_name = \"${MODEL_NAME}\" | \
          .data_args.n_step = ${n_step} | \
          .data_args.batch_size = ${batch_size} | \
          .model_args.epochs = ${epochs} | \
          .model_args.t_max = ${t_max} | \
          .model_args.max_steps = ${max_steps} | \
          .model_args.val_check_interval = ${val_check_interval} | \
          .model_args.learning_rate = ${learning_rate}" \
          "${BASE_CONFIG}" > "${temp_config}"

    if [ "${stage_num}" -gt 1 ]; then
        local latest_version
        latest_version=$(find_latest_version_num)
        if [ -z "${latest_version}" ]; then
            echo "Error: Could not find checkpoint from previous stage." >&2
            exit 1
        fi
        echo "Resuming from version ${latest_version} and resetting training state."
        resume_opts=(--resume_from_version_ckpt "${latest_version}" --reset_training)
    else
        echo "Starting training from scratch."
    fi

    python train.py --config_filepath "${temp_config}" "${resume_opts[@]}"
    rm -f "${temp_config}"
}

# n_step batch_size epochs learning_rate stage_num [max_steps]
# Per-GPU batch sizes for three 80-GB GPUs. Stages from FIXED_STEP_MIN_N_STEP on run
# FIXED_STEP_MAX_STEPS steps unless the optional sixth column sets their own, so epochs only
# matter below it.
TRAINING_STAGES_TEXT="${TRAINING_STAGES_TEXT:-
1 42 100 5.0e-3 1
2 24 10 6.0e-4 2
3 18 3 5.0e-5 3
5 12 1 3.0e-5 4
7 8 2 2.0e-5 5
10 6 1 2.0e-5 6
12 5 1 2.0e-5 7
14 4 1 1.0e-5 8
16 4 2 6.0e-6 9
18 3 1 4.0e-6 10
21 3 2 2.0e-6 11
24 2 1 2.0e-6 12
32 2 1 1.0e-6 13
36 1 1 1.0e-6 14
42 1 1 1.0e-6 15
42 1 1 1.0e-6 16 1800
42 1 1 1.0e-6 17 1800
}"

while read -r n_step batch_size epochs learning_rate stage_num stage_max_steps extra; do
    [ -z "${n_step}" ] && continue
    if [ -n "${extra}" ]; then
        echo "Error: Training stage has more than six columns: ${n_step} ${batch_size} ${epochs} ${learning_rate} ${stage_num} ${stage_max_steps} ${extra}" >&2
        exit 1
    fi
    run_training_stage \
        "${n_step}" "${batch_size}" \
        "${epochs}" "${learning_rate}" "${stage_num}" "${stage_max_steps}"
done <<< "${TRAINING_STAGES_TEXT}"

echo "All curriculum stages completed."
