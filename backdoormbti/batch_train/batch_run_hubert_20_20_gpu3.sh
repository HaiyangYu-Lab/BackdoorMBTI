#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="add-model"
GPU_ID=3
export HF_ENDPOINT="https://hf-mirror.com"

COMMON_ARGS=(
  --data_type audio
  --dataset speechcommands
  --attack_name badnet
  --model_name hubert
  --epochs 5
  --batch_number 20
  --batch_size 8
  --num_workers 4
  --client_optimizer adamw
  --lr 2e-5
  --weight_decay 0.01
  --random_seed "$(date +%s)"
)

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
fi

run_one() {
  local label="$1"
  shift
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] start ${label} on GPU ${GPU_ID}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python atk_batch_train.py "${COMMON_ARGS[@]}" "$@"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished ${label}"
}

run_one "hubert benign batch" --train_benign
run_one "hubert badnet batch"
