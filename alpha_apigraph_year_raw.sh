#! /bin/bash

# Refactored ALPHA full monthly launcher for APIGraph-year in raw feature space.
# APIGraph-year uses the APIGraph date/settings family with a 12-month window.
# Set DRY_RUN=1 to print the command without launching the experiment.

set -euo pipefail

GPU=${GPU:-0}
COUNT=${COUNT:-${1:-50}}
CRITERION=${CRITERION:-${2:-pre}}
BEST_RATIO=${BEST_RATIO:-${3:-0.4}}
TUNE_WORKERS=${TUNE_WORKERS:-1}
DATA_ROOT=${DATA_ROOT:-data}
RATIO_GRID=${RATIO_GRID:-0.0,0.2,0.4,0.6,0.8,1.0}
SEED=${SEED:-${4:-153}}

DATA=gen_apigraph_drebin_year
TRAIN_START=2012-01
TRAIN_END=2012-12
VAL_START=2013-01
VAL_END=2013-12
TEST_START=2014-01
TEST_END=2018-12
TIME_WINDOW=12

SVM_C=0.1
CLASSIFIER=svm
OOSMODE=theory
DISMODE=closed_form
ORDER=oos_dis_div
PCADIM=1
KDEBW=0.5
NUM_NEIGHBORS=${NUM_NEIGHBORS:-5}

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}"

LOG_DIR=nohup_logs
mkdir -p "${LOG_DIR}"
TS=$(date "+%Y%m%d-%H%M%S")
RATIO_TAG=${BEST_RATIO}
if [[ "${BEST_RATIO}" == "-1" ]]; then
    RATIO_TAG=tuned
fi
LOG_PATH="${LOG_DIR}/alpha_apigraph_year_raw_monthly_ratio-${RATIO_TAG}_cnt-${COUNT}_seed-${SEED}_${TS}.log"

CMD=(
    python -u experiments/alpha_relabel.py
    --monthly-run
    --data-root "${DATA_ROOT}"
    --data "${DATA}"
    --benign_zero
    --time_window "${TIME_WINDOW}"
    --train_start "${TRAIN_START}"
    --train_end "${TRAIN_END}"
    --enable_val
    --val_start "${VAL_START}"
    --val_end "${VAL_END}"
    --test_start "${TEST_START}"
    --test_end "${TEST_END}"
    --criterion "${CRITERION}"
    --svm-c "${SVM_C}"
    --encoder none
    --cls-feat raw
    --classifier "${CLASSIFIER}"
    --cls-retrain 1
    --al
    --count "${COUNT}"
    --dalc
    --oos-mode "${OOSMODE}"
    --dis-mode "${DISMODE}"
    --order "${ORDER}"
    --seed "${SEED}"
    --pca-dim "${PCADIM}"
    --kde-bw "${KDEBW}"
    --num-neighbors "${NUM_NEIGHBORS}"
    --reduce none
    --sample_reduce mean
)

if [[ "${BEST_RATIO}" == "-1" ]]; then
    CMD+=(--tune-ratio --ratio-grid "${RATIO_GRID}" --tune-workers "${TUNE_WORKERS}")
else
    CMD+=(--best-ratio "${BEST_RATIO}")
fi

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'
printf 'Log: %s\n' "${LOG_PATH}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

nohup "${CMD[@]}" > "${LOG_PATH}" 2>&1 &
PID=$!
printf 'PID: %s\n' "${PID}"
