#!/usr/bin/env bash
set -euo pipefail

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${EVAL_ROOT}"

# which GPUs to use
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export DISABLE_VERSION_CHECK=1

########################  Data  ########################
DATASETS=(
  "hiyouga_geometry3k"
  "AI4Math_MathVerse"
  "AI4Math_MathVista"
  "We-Math_We-Math"
  "MMMU_MMMU_Pro"
  "AI4Math_MathVerse_vision_dependent"
  "lscpku_LogicVista"
  "NASPO_MMK12"
)

########################  Model  ########################
: "${MODEL:?Set MODEL to the local path of your trained checkpoint}"
MODEL_NAME="${MODEL_NAME:-$(basename "${MODEL}")}"
DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-infer_outputs/${MODEL_NAME}}"

########################  Config  ########################
ROLLOUT_N=8

########################  Run  ########################
for DATASET in "${DATASETS[@]}"; do
  SAVE_PATH="${OUTPUT_DIR}/${DATASET}.jsonl"

  echo "========================================"
  echo "Running inference for dataset: $DATASET -> $SAVE_PATH"
  echo "========================================"

  python ./naspo_eval/run_infer.py \
    --model_name_or_path "$MODEL" \
    --template qwen3_vl_nothink \
    --dataset_dir "$DATA_DIR" \
    --cutoff_len 9216 \
    --max_new_tokens 1024 \
    --temperature 1.0 \
    --top_p 0.99 \
    --top_k -1 \
    --batch_size "${BATCH_SIZE:-64}" \
    --save_every 10 \
    --save_name "$SAVE_PATH" \
    --dataset "$DATASET" \
    --loop_n $ROLLOUT_N \
    --nothink

  echo "Finished dataset: $DATASET"
done
