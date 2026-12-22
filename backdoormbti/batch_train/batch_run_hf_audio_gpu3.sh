#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="add-model"
GPU_ID=3
HF_ENDPOINT="https://hf-mirror.com"

DATA_TYPE="audio"
DATASET="speechcommands"
ATTACK_NAME="badnet"
EPOCHS=5
BATCH_NUMBER=2
BATCH_SIZE=8
NUM_WORKERS=4
CLIENT_OPTIMIZER="adamw"
LR="2e-5"
WEIGHT_DECAY="0.01"

CMDS=(
  "python atk_batch_train.py --data_type ${DATA_TYPE} --dataset ${DATASET} --attack_name ${ATTACK_NAME} --model_name wav2vec2 --epochs ${EPOCHS} --batch_number ${BATCH_NUMBER} --batch_size ${BATCH_SIZE} --num_workers ${NUM_WORKERS} --client_optimizer ${CLIENT_OPTIMIZER} --lr ${LR} --weight_decay ${WEIGHT_DECAY}"
  "python atk_batch_train.py --data_type ${DATA_TYPE} --dataset ${DATASET} --attack_name ${ATTACK_NAME} --model_name hubert --epochs ${EPOCHS} --batch_number ${BATCH_NUMBER} --batch_size ${BATCH_SIZE} --num_workers ${NUM_WORKERS} --client_optimizer ${CLIENT_OPTIMIZER} --lr ${LR} --weight_decay ${WEIGHT_DECAY}"
)

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
fi

for cmd in "${CMDS[@]}"; do
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] running on GPU ${GPU_ID}: ${cmd}"
  HF_ENDPOINT="${HF_ENDPOINT}" CUDA_VISIBLE_DEVICES="${GPU_ID}" ${cmd}
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] finished: ${cmd}"
done
