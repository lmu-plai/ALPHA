#! /bin/bash

# HCC-original baseline for AndroZoo using the HCC encoder-classifier.
# Based on org_androzoo.sh, but calls hcc_original/relabel.py.
# Set DRY_RUN=1 to print the command without launching.

set -euo pipefail

GPU=${GPU:-0}
COUNT=${COUNT:-${1:-50}}
SEED=${SEED:-${2:-153}}
DATA_ROOT=${DATA_ROOT:-../../data}
MODEL_ROOT=${MODEL_ROOT:-}
MDATE=${MDATE:-20260217}

DATA=gen_androzoo_drebin_org
TRAIN_START=2019-01
TRAIN_END=2019-12
TEST_START=2020-07
TEST_END=2021-12
TIME_WINDOW=1
LR=0.001
OPT=sgd
SCH=step
DECAY=0.5
EPOCHS=100
WARM_LR=1e-05
AL_EPOCHS=20
AL_OPT=adam
ENC_HIDDEN=512-384-256-128
MLP_HIDDEN=100-100
MLP_DROPOUT=0.2
SAMPLER=half
BATCH_SIZE=1024
LOSS=hi-dist-xent

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"
HCC_ROOT=${HCC_ROOT:-../../hcc_original}
DATA_ROOT=${DATA_ROOT:-../../data}
MODEL_ROOT=${MODEL_ROOT:-../../models}
WORK_DIR="baseline_work/hcc_androzoo"
LOG_DIR="nohup_logs"
RESULT_DIR="baseline_results/hcc_original"
TS=$(date "+%Y%m%d-%H%M%S")
RUN_ID="hcc_androzoo_seed-${SEED}_${TRAIN_START}-${TRAIN_END}_test-${TEST_START}-${TEST_END}_cnt-${COUNT}_${TS}"
LOG_PATH="${LOG_DIR}/${RUN_ID}.log"
RESULT_PATH="${RESULT_DIR}/${RUN_ID}.csv"
RUN_LOG_PATH="../../${LOG_PATH}"
RUN_RESULT_PATH="../../${RESULT_PATH}"

CMD=(
    python -u "${HCC_ROOT}/relabel.py"
    --data "${DATA}"
    --benign_zero
    --mdate "${MDATE}"
    --train_start "${TRAIN_START}"
    --train_end "${TRAIN_END}"
    --test_start "${TEST_START}"
    --test_end "${TEST_END}"
    --time_window "${TIME_WINDOW}"
    --cls-retrain 1
    --encoder-retrain
    --encoder simple-enc-mlp
    --classifier simple-enc-mlp
    --loss_func "${LOSS}"
    --enc-hidden "${ENC_HIDDEN}"
    --mlp-hidden "${MLP_HIDDEN}"
    --mlp-dropout "${MLP_DROPOUT}"
    --sampler "${SAMPLER}"
    --bsize "${BATCH_SIZE}"
    --optimizer "${OPT}"
    --scheduler "${SCH}"
    --learning_rate "${LR}"
    --lr_decay_rate "${DECAY}"
    --lr_decay_epochs "10,500,10"
    # simple-enc-mlp is both encoder and classifier; predict() encodes raw inputs internally.
    --cls-feat input
    --epochs "${EPOCHS}"
    --al_optimizer "${AL_OPT}"
    --warm_learning_rate "${WARM_LR}"
    --al_epochs "${AL_EPOCHS}"
    --xent-lambda 100
    --display-interval 180
    --al
    --count "${COUNT}"
    --local_pseudo_loss
    --reduce none
    --sample_reduce mean
    --seed "${SEED}"
    --result "${RUN_RESULT_PATH}"
    --log_path "${RUN_LOG_PATH}"
)

printf 'Working directory: %s\n' "${WORK_DIR}"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'
printf 'Log: %s\n' "${LOG_PATH}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

mkdir -p "${WORK_DIR}" "${LOG_DIR}" "${RESULT_DIR}"
ln -sfn "${DATA_ROOT}" "${WORK_DIR}/data"
ln -sfn "${MODEL_ROOT}" "${WORK_DIR}/models"
cd "${WORK_DIR}"
nohup "${CMD[@]}" > "${RUN_LOG_PATH}" 2>&1 &
PID=$!
printf 'PID: %s\n' "${PID}"
