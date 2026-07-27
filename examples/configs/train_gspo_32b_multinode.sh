#!/usr/bin/env bash
# NAS-PO + GSPO, Qwen3-VL-32B, 202 steps, two-node reported run.
# Start this file through launch_multinode.sh on every allocated node.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.98}"

CONFIG_FILE="${CONFIG_FILE:-examples/configs/gspo.yaml}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-32B-Instruct}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
TRAIN_DATA="${TRAIN_DATA:-${DATA_ROOT}/NASPO_ViRL39K_train/data}"
VAL_DATA="${VAL_DATA:-${DATA_ROOT}/NASPO_MMK12_test/data}"
FORMAT_PROMPT="${FORMAT_PROMPT:-examples/format_prompt/math_nothink_new.jinja}"
REWARD_FUNCTION="${REWARD_FUNCTION:-examples/reward_function/math.py:compute_score_wo_format}"

MAX_STEPS="${MAX_STEPS:-202}"
ACTOR_BATCH_SIZE="${ACTOR_BATCH_SIZE:-128}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-384}"
MINI_ROLLOUT_BATCH_SIZE="${MINI_ROLLOUT_BATCH_SIZE:-128}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-512}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-256}"
ROLLOUT_N="${ROLLOUT_N:-8}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${RESOURCE_GPU:-8}}"
NNODES="${NNODES:-${WORLD_SIZE:-1}}"

NAS_AS_MIN_SCALE="${NAS_AS_MIN_SCALE:-0.9}"
ENTROPY_PENALTY_COEF="${ENTROPY_PENALTY_COEF:-0.12}"
AAC_TARGET_RATIO="${AAC_TARGET_RATIO:-0.3}"
ATTENTION_FLOOR_DROP_QUANTILE="${ATTENTION_FLOOR_DROP_QUANTILE:-0.25}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-naspo-gspo-qwen3-vl-32b-step202-rollout8-${NNODES}nodes}"
DRY_RUN="${NASPO_DRY_RUN:-0}"
EXTRA_OVERRIDES=()
for argument in "$@"; do
  if [[ "${argument}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_OVERRIDES+=("${argument}")
  fi
done

COMMAND=(
  python3 -m verl.trainer.main
  "config=${CONFIG_FILE}"
  "data.train_files=${TRAIN_DATA}"
  "data.val_files=${VAL_DATA}"
  "data.rollout_batch_size=${ROLLOUT_BATCH_SIZE}"
  "data.mini_rollout_batch_size=${MINI_ROLLOUT_BATCH_SIZE}"
  "data.val_batch_size=${VAL_BATCH_SIZE}"
  "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.format_prompt=${FORMAT_PROMPT}"
  "data.seed=1"
  "data.min_pixels=200704"
  "data.max_pixels=1003520"
  "algorithm.adv_estimator=grpo"
  "algorithm.disable_kl=true"
  "algorithm.use_kl_loss=false"
  "algorithm.online_filtering=true"
  "algorithm.filter_key=accuracy"
  "algorithm.filter_low=0.01"
  "algorithm.filter_high=0.99"
  "algorithm.use_entropy_penalty=true"
  "algorithm.entropy_penalty_coef=${ENTROPY_PENALTY_COEF}"
  "algorithm.use_advantage_shaping=true"
  "algorithm.advantage_shaping_source=ral_as"
  "algorithm.advantage_scaling_min=${NAS_AS_MIN_SCALE}"
  "algorithm.advantage_shaping_ral_excess_mode=sqrt"
  "algorithm.advantage_shaping_ral_coverage_pow=1.0"
  "algorithm.use_attention_coupling=true"
  "algorithm.attention_token_mask_mode=response"
  "algorithm.attention_summary_mode=q_rho"
  "algorithm.attention_divergence_type=jsd"
  "algorithm.attention_coef_mode=adaptive"
  "algorithm.attention_target_rho=${AAC_TARGET_RATIO}"
  "algorithm.attention_coef_min=0.0"
  "algorithm.attention_coef_max=10.0"
  "algorithm.attention_q_coef=1.0"
  "algorithm.attention_rho_coef=1.0"
  "algorithm.attention_positive_rho_weight_mode=fixed"
  "algorithm.attention_use_negative_margin=false"
  "algorithm.attention_old_visual_mass_floor=0.0"
  "algorithm.attention_floor_mode=per_batch_quantile"
  "algorithm.attention_floor_calib_mask=response"
  "algorithm.attention_floor_drop_quantile=${ATTENTION_FLOOR_DROP_QUANTILE}"
  "worker.actor.loss_type=gspo_token"
  "worker.actor.loss_avg_mode=seq"
  "worker.actor.clip_ratio_low=3.0e-4"
  "worker.actor.clip_ratio_high=4.0e-4"
  "worker.actor.global_batch_size=${ACTOR_BATCH_SIZE}"
  "worker.actor.micro_batch_size_per_device_for_experience=8"
  "worker.actor.micro_batch_size_per_device_for_update=4"
  "worker.actor.model.model_path=${MODEL_PATH}"
  "worker.actor.optim.lr=1.0e-6"
  "worker.actor.optim.betas=[0.9,0.999]"
  "worker.actor.optim.weight_decay=1.0e-2"
  "worker.actor.optim.strategy=adamw_bf16"
  "worker.rollout.n=${ROLLOUT_N}"
  "worker.rollout.temperature=1.0"
  "worker.rollout.top_p=0.99"
  "worker.rollout.tensor_parallel_size=8"
  "worker.rollout.gpu_memory_utilization=0.85"
  "worker.rollout.max_num_batched_tokens=8192"
  "worker.reward.reward_function=${REWARD_FUNCTION}"
  "trainer.project_name=nas-po"
  "trainer.experiment_name=${EXPERIMENT_NAME}"
  "trainer.logger=[console,wandb]"
  "trainer.nnodes=${NNODES}"
  "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}"
  "trainer.max_steps=${MAX_STEPS}"
  "trainer.val_before_train=false"
  "trainer.save_freq=10"
  "trainer.save_limit=3"
)

if [[ -n "${OUTPUT_DIR:-}" ]]; then
  COMMAND+=("trainer.save_checkpoint_path=${OUTPUT_DIR}")
fi
COMMAND+=("${EXTRA_OVERRIDES[@]}")

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

exec "${COMMAND[@]}"
