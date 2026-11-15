#!/bin/bash
# Offline DStill Training Script (DFlash, arXiv:2610.27379)
#
# Runs the two-stage DStill pipeline on one shared offline hidden-state cache:
#   Stage I  -- train a partial-mask DFlash teacher from scratch
#   Stage II -- distil the teacher's 8-pass refinement into a one-pass student
# The student is a plain `dflash` checkpoint: serve it exactly like DFlash.
#
# Usage: Copy this script, modify the configuration variables below, then run:
#   bash examples/train/dstill_qwen3_8b_ultrachat_offline_5k.sh
#
# See docs/user_guide/algorithms/dstill.md for the method and its flags.

### Example E2E run for DStill Qwen3-8B on 5k regenerated UltraChat-200k samples ###

# Note: 5k samples are enough to verify the pipeline, not to reproduce the
# paper's gains. Compare the student against a DFlash baseline trained on the
# same data for the same total number of epochs (teacher + student).

set -euo pipefail

# ============ Configuration ============
MODEL="Qwen/Qwen3-8B"
DATASET="hf:inference-optimization/speculators-ci-datasets:tutorial_regen"  # on-policy regenerated Qwen3-8B data (pretokenized)
OUTPUT_DIR="./output/dstill_qwen3_8b_ultrachat_200k_regen"
HIDDEN_STATES_DIR="$OUTPUT_DIR/hidden_states"
VLLM_PORT=8000
MAX_SAMPLES=5000
SEQ_LENGTH=8192
CONCURRENCY=32

# DFlash drafter shared by teacher and student
BLOCK_SIZE=16
MAX_ANCHORS=512
NUM_LAYERS=5
TARGET_LAYER_IDS="2 18 33"  # Must match the layers captured by launch_vllm.py

# DStill stages (paper defaults: K=8 refinement passes, 10 + 3 epochs)
TEACHER_EPOCHS=10
STUDENT_EPOCHS=3
LR=6e-4
REFINE_STEPS=8

GPUS="0,1,2,3"
NUM_GPUS=4
# =======================================

# Step 1: Prepare data (pretokenized regenerated data needs no render server)
echo "=== Step 1: Preparing data ==="
speculators prepare-data \
    --model "$MODEL" \
    --data "$DATASET" \
    --output "$OUTPUT_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --seq-length "$SEQ_LENGTH"

# Step 2: Extract hidden states once; both stages read the same cache.
echo "=== Step 2: Generating hidden states ==="
CUDA_VISIBLE_DEVICES="$GPUS" python scripts/launch_vllm.py "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --provenance-dir "$OUTPUT_DIR" \
    -- --data-parallel-size "$NUM_GPUS" --port "$VLLM_PORT" &
VLLM_PID=$!
cleanup() {
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

until curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; do
    sleep 2
done

speculators generate-offline-data \
    --preprocessed-data "$OUTPUT_DIR" \
    --endpoint "http://localhost:${VLLM_PORT}/v1" \
    --output "$HIDDEN_STATES_DIR" \
    --max-samples "$MAX_SAMPLES" \
    --concurrency "$CONCURRENCY" \
    --validate-outputs

cleanup
trap - EXIT

COMMON_ARGS=(
    --verifier-name-or-path "$MODEL"
    --data-path "$OUTPUT_DIR"
    --hidden-states-path "$HIDDEN_STATES_DIR"
    --on-missing raise
    --speculator-type dflash
    --total-seq-len "$SEQ_LENGTH"
    --max-anchors "$MAX_ANCHORS"
    --lr "$LR"
    --scheduler-warmup-ratio 0.03
    --dstill-refine-steps "$REFINE_STEPS"
)

# Step 3: Stage I -- partial-mask teacher, trained from scratch.
# Validation reports eal (one pass) and refine8_eal (the teacher's 8-pass
# refinement). refine8_eal must exceed eal, or there is nothing to distil.
echo "=== Step 3: Stage I (teacher) ==="
CUDA_VISIBLE_DEVICES="$GPUS" torchrun \
    --standalone --nproc_per_node "$NUM_GPUS" \
    -m speculators.train \
    "${COMMON_ARGS[@]}" \
    --save-path "$OUTPUT_DIR/teacher" \
    --epochs "$TEACHER_EPOCHS" \
    --block-size "$BLOCK_SIZE" \
    --num-layers "$NUM_LAYERS" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --dstill-stage teacher

# Step 4: Stage II -- the student initializes from the teacher and learns to
# predict its refinement endpoints in one pass. The teacher's checkpoint hash
# and train command are recorded next to the student's checkpoints.
echo "=== Step 4: Stage II (student) ==="
CUDA_VISIBLE_DEVICES="$GPUS" torchrun \
    --standalone --nproc_per_node "$NUM_GPUS" \
    -m speculators.train \
    "${COMMON_ARGS[@]}" \
    --save-path "$OUTPUT_DIR/student" \
    --epochs "$STUDENT_EPOCHS" \
    --dstill-stage student \
    --dstill-teacher-path "$OUTPUT_DIR/teacher/checkpoint_best"

echo "Done. Serve $OUTPUT_DIR/student/checkpoint_best as a DFlash drafter."
