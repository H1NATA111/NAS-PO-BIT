#!/usr/bin/env bash
set -euo pipefail

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${EVAL_ROOT}"

REPO_ID="${REPO_ID:-ANke121/NASPO_eval}"
OUTPUT_DIR="${OUTPUT_DIR:-./data}"
AUTO_UNZIP="${AUTO_UNZIP:-true}"

SPLITS=(
  "NASPO_MMK12"
  "hiyouga_geometry3k"
  "AI4Math_MathVerse"
  "AI4Math_MathVista"
  "We_Math"
  "MMMU_MMMU_Pro"
  "AI4Math_MathVerse_vision_dependent"
  "lscpku_LogicVista"
)

for split in "${SPLITS[@]}"; do
  command=(
    python ./naspo_eval/preprocess/prepare_data.py
    --repo_id "${REPO_ID}"
    --split_name "${split}"
    --output_dir "${OUTPUT_DIR}"
  )
  if [[ "${AUTO_UNZIP}" == "true" ]]; then
    command+=(--auto_unzip)
  fi
  "${command[@]}"
done
