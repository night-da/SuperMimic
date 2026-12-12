#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${UMR_REPO_DIR:?Set UMR_REPO_DIR to your local UMR repository}"
: "${BONES_SEED_BVH_DIR:?Set BONES_SEED_BVH_DIR to your BONES-SEED BVH folder}"
: "${UMR_SOMA_ASSETS_PATH:?Set UMR_SOMA_ASSETS_PATH to your SOMA assets directory}"
: "${UMR_OUTPUT_ROOT:?Set UMR_OUTPUT_ROOT to the desired output directory}"

BONES_SEED_BVH_DIR="$(cd "$BONES_SEED_BVH_DIR" && pwd -P)"
UMR_REPO_DIR="$(cd "$UMR_REPO_DIR" && pwd -P)"
UMR_SOMA_ASSETS_PATH="$(cd "$UMR_SOMA_ASSETS_PATH" && pwd -P)"
mkdir -p "$UMR_OUTPUT_ROOT"
UMR_OUTPUT_ROOT="$(cd "$UMR_OUTPUT_ROOT" && pwd -P)"
if [[ "$BONES_SEED_BVH_DIR/" != */motions_uniform/* ]]; then
  printf 'UMR requires motions_uniform in the resolved BVH path: %s\n' "$BONES_SEED_BVH_DIR" >&2
  exit 1
fi

UMR_PYTHON="${UMR_PYTHON:-$UMR_REPO_DIR/.venv/bin/python}"
ROBOT_CONFIG="${ROBOT_CONFIG:-$REPO_ROOT/retargeting/robot_configs/humanoid_retarget_q1_v3.json}"
BATCH_CONFIG="${BATCH_CONFIG:-$REPO_ROOT/retargeting/humanoid_retarget_defaults_batch_bones_seed.json}"
WORKERS="${WORKERS:-2}"
GPU_ID="${GPU_ID:-0}"

for config in "$ROBOT_CONFIG" "$BATCH_CONFIG"; do
  if [[ ! -f "$config" ]]; then
    printf 'Missing UMR configuration: %s\n' "$config" >&2
    exit 1
  fi
done

cd "$UMR_REPO_DIR"

CUDA_VISIBLE_DEVICES="$GPU_ID" \
UMR_SOMA_ASSETS_PATH="$UMR_SOMA_ASSETS_PATH" \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
"$UMR_PYTHON" scripts/humanoid_retarget_pipeline_batch.py \
  --config "$ROBOT_CONFIG" \
  --batch-config "$BATCH_CONFIG" \
  --motion-folder "$BONES_SEED_BVH_DIR" \
  --recursive \
  --pattern '*.bvh' \
  --workers "$WORKERS" \
  --correspondence-workers 1 \
  --correspondence-devices 0 \
  --retarget-gpus 0 \
  --retarget-cpu-threads 1 \
  --output-root "$UMR_OUTPUT_ROOT"
