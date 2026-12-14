#!/bin/bash

# One-step residual generator: two pretraining stages on the dumped transitions (versions 0
# and 1), then a 13-stage rollout curriculum from 2 to 42 days trained with the ensemble
# afCRPS (versions 2-14). The final model is version 14. Run with the conda environment
# active; TRAINING_PHASE=pretrain or rollout runs one part only. Uses all visible GPUs.

set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}}"
cd "${PROJECT_DIR}"

CONFIG_FILE="${CONFIG_FILE:-vistacast/configs/vistacast_flow_residual.yaml}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
VISTACAST_DUMP_DIR="${VISTACAST_DUMP_DIR:-${DATA_ROOT}/vistacast_main_dump}"
SPATIAL_NOISE="${SPATIAL_NOISE:-colored}"    # colored (structured source) or white; nocov and novarmap are source ablations
AR1_NOISE="${AR1_NOISE:-true}"    # carry a member-fixed part and a day-to-day correlated part across a rollout
AR1_CUTOFF_DEGREE="${AR1_CUTOFF_DEGREE:-5.0}"    # degree where half of the source variance is fixed per member
AR1_RHO_DEGREE="${AR1_RHO_DEGREE:-8.0}"    # degree where the lag-one correlation of the daily part is one half
TRAINING_PHASE="${TRAINING_PHASE:-full}"
DET_MODEL_NAME="${DET_MODEL_NAME:-vistacast_main_1.5deg}"
DET_VERSION="${DET_VERSION:-16}"    # the last stage of scripts/run_train.sh
TRAIN_SEED="${TRAIN_SEED:-42}"
ROLLOUT_START_INDEX="${ROLLOUT_START_INDEX:-0}"    # first and last rollout stage to run (0-12)
ROLLOUT_END_INDEX="${ROLLOUT_END_INDEX:-12}"
ROLLOUT_SOURCE_VERSION="${ROLLOUT_SOURCE_VERSION:-}"    # source of the first rollout stage; default the newest version
# From DET_UNFREEZE_HORIZON on, the rollout stages fine-tune the deterministic model jointly with
# the flow at DET_LR_SCALE times the flow's learning rate; DET_LR_SCALE=0 keeps it frozen.
DET_LR_SCALE="${DET_LR_SCALE:-0.2}"
DET_UNFREEZE_HORIZON="${DET_UNFREEZE_HORIZON:-10}"
GRADIENT_CLIP="${GRADIENT_CLIP:-2.0}"    # gradient-norm clipping in the stages that train the deterministic model
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-500}"    # pretraining validation and rollout checkpoint interval
# Learning-rate multiple of the lead embedding in pretraining; it is zero-initialized and trains
# from the mixed-depth stage on (the one-depth stage keeps it frozen).
PRETRAIN_LEAD_LR_SCALE="${PRETRAIN_LEAD_LR_SCALE:-2.0}"

case "${SPATIAL_NOISE}" in
    white|colored|nocov|novarmap) ;;
    *) echo "Error: SPATIAL_NOISE must be white, colored, nocov or novarmap." >&2; exit 1 ;;
esac
case "${TRAINING_PHASE}" in
    full|pretrain|rollout) ;;
    *) echo "Error: TRAINING_PHASE must be full, pretrain or rollout." >&2; exit 1 ;;
esac

FLOW_MODEL_NAME="${FLOW_MODEL_NAME:-vistacast_flow_${SPATIAL_NOISE}_1.5deg}"
DUMP_DIR="${VISTACAST_DUMP_DIR}"
[ -f "${DUMP_DIR}/residual_stats.h5" ] || { echo "Error: missing ${DUMP_DIR}/residual_stats.h5" >&2; exit 1; }
NOISE_STATS_FILE=$(yq e '.model_args.noise_stats_file // "residual_spectral_stats.h5"' "${CONFIG_FILE}")
if { [ "${SPATIAL_NOISE}" != white ] || [ "${AR1_NOISE}" = true ]; } && [ ! -f "${DUMP_DIR}/${NOISE_STATS_FILE}" ]; then
    echo "Error: missing ${DUMP_DIR}/${NOISE_STATS_FILE}" >&2
    exit 1
fi
export DATA_ROOT VISTACAST_DUMP_DIR PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG_DIR="logs/${FLOW_MODEL_NAME}/lightning_logs"
latest_version() {
    # A crashed stage leaves either no checkpoint at all or only the last.ckpt written on
    # teardown, whose weights can sit inside an interrupted optimizer step, so resume from
    # the newest version holding a step checkpoint written by a completed save.
    find "${LOG_DIR}" -maxdepth 3 -name '*step=*.ckpt' | sed 's|.*/version_\([0-9]*\)/.*|\1|' | sort -n | tail -n 1
}

run_stage() {
    local mode=$1
    local depths=$2
    local horizon=$3
    local batch_size=$4
    local max_steps=$5
    local epochs=$6
    local learning_rate=$7
    local lead_lr_scale=$8
    local source_version=${9:-}
    local flow_checkpointing=0
    local det_checkpointing=0
    local det_lr_scale=0
    local gradient_clip=0
    local stage_config
    local resume=()
    if [ "${mode}" = rollout ]; then
        # the rollout holds one graph across every daily transition; the flow model only
        # recomputes its encoder and decoder, so the per-stage batch sizes below are what
        # keep the activations inside 80 GB
        flow_checkpointing=1
        det_checkpointing=3
        if [ "${horizon}" -ge "${DET_UNFREEZE_HORIZON}" ] && [ "${DET_LR_SCALE}" != 0 ]; then
            det_lr_scale="${DET_LR_SCALE}"
            gradient_clip="${GRADIENT_CLIP}"
        fi
    fi
    stage_config=$(mktemp "${TMPDIR:-/tmp}/vistacast_flow.XXXXXX.yaml")
    yq e ".seed = ${TRAIN_SEED} |
          .model_args.model_name = \"${FLOW_MODEL_NAME}\" |
          .model_args.spatial_noise = \"${SPATIAL_NOISE}\" |
          .model_args.ar1_noise = ${AR1_NOISE} |
          .model_args.ar1_cutoff_degree = ${AR1_CUTOFF_DEGREE} |
          .model_args.ar1_rho_degree = ${AR1_RHO_DEGREE} |
          .model_args.det_model_name = \"${DET_MODEL_NAME}\" |
          .model_args.det_version = ${DET_VERSION} |
          .model_args.max_steps = ${max_steps} |
          .model_args.epochs = ${epochs} |
          .model_args.learning_rate = ${learning_rate} |
          .model_args.checkpointing_level = ${flow_checkpointing} |
          .model_args.det_checkpointing_level = ${det_checkpointing} |
          .model_args.det_lr_scale = ${det_lr_scale} |
          .model_args.lead_lr_scale = ${lead_lr_scale} |
          .model_args.gradient_clip_val = ${gradient_clip} |
          .model_args.val_check_interval = ${VAL_CHECK_INTERVAL} |
          .data_args.training_mode = \"${mode}\" |
          .data_args.depths = ${depths} |
          .data_args.max_rollout_steps = ${horizon} |
          .data_args.batch_size = ${batch_size} |
          .data_args.dump_dir = \"${DUMP_DIR}\"" "${CONFIG_FILE}" > "${stage_config}"
    if [ -n "${source_version}" ]; then
        resume=(--resume_from_version_ckpt "${source_version}" --reset_training)
    fi
    echo "Flow stage: mode=${mode}, depths=${depths}, horizon=${horizon}, batch=${batch_size}, steps=${max_steps}, epochs=${epochs}, lr=${learning_rate}, lead_lr_scale=${lead_lr_scale}, det_lr_scale=${det_lr_scale}, clip=${gradient_clip}"
    python train.py --config_filepath "${stage_config}" "${resume[@]}"
    rm -f "${stage_config}"
}

if [ "${TRAINING_PHASE}" = pretrain ] || [ "${TRAINING_PHASE}" = full ]; then
    if [ -e "${LOG_DIR}" ]; then
        echo "Error: fresh training target already exists: ${LOG_DIR}" >&2
        exit 1
    fi

    # Batch sizes are per GPU; the paper model pretrained on one 80-GB GPU.
    # v0: one-step pretraining on depth-1 transitions.
    run_stage pretrain '[1]' 1 25 25000 1000 4.0e-4 "${PRETRAIN_LEAD_LR_SCALE}"

    # v1: uniformly mixed depth-1 to 4 transition states; the lead embedding trains from here on.
    run_stage pretrain '[1, 2, 3, 4]' 1 25 12000 1000 5.0e-5 "${PRETRAIN_LEAD_LR_SCALE}" "$(latest_version)"
fi

# v2-v14: 3-member, 1-NFE afCRPS rollout curriculum; the deterministic model joins from
# DET_UNFREEZE_HORIZON. Batch sizes are per GPU for two 80-GB GPUs with flow checkpointing level 1.
if [ "${TRAINING_PHASE}" = rollout ] || [ "${TRAINING_PHASE}" = full ]; then
    horizons=(2 3 7 10 12 14 18 21 24 28 32 36 42)
    batches=(16 12 5 4 3 3 2 2 1 1 1 1 1)
    rates=(2.0e-5 2.0e-5 1.6e-5 1.4e-5 1.2e-5 1.0e-5 1.0e-5 1.0e-5 1.0e-5 1.0e-5 6.0e-6 6.0e-6 4.0e-6)
    steps=(300 300 300 200 200 200 200 200 200 200 200 200 1200)
    lead_scales=(10 10 10 10 10 10 10 10 10 10 10 10 20)
    for index in "${!horizons[@]}"; do
        if [ "${index}" -ge "${ROLLOUT_START_INDEX}" ] && [ "${index}" -le "${ROLLOUT_END_INDEX}" ]; then
            run_stage rollout '[1]' "${horizons[$index]}" "${batches[$index]}" "${steps[$index]}" 1000 \
                "${rates[$index]}" "${lead_scales[$index]}" "${ROLLOUT_SOURCE_VERSION:-$(latest_version)}"
            # the pin names where the curriculum starts; later stages chain through their own checkpoints
            ROLLOUT_SOURCE_VERSION=""
        fi
    done
fi

echo "Completed ${SPATIAL_NOISE} flow training at version $(latest_version)."
