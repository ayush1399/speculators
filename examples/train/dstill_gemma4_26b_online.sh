#!/usr/bin/env bash
# Run from the repository root with a local Gemma 4 26B IT snapshot and
# data tokenized by speculators prepare-data with the same verifier.
# MODEL=/path/to/model DATA_PATH=/path/to/data bash examples/train/dstill_gemma4_26b_online.sh
# Match TOTAL_SEQ_LEN to data preparation. Use disjoint verifier and training GPUs.
set -euo pipefail
source scripts/dstill/gemma4.sh

: "${MODEL:?Set MODEL to the local verifier snapshot}"
: "${DATA_PATH:?Set DATA_PATH to the prepared dataset}"
OUTPUT_DIR=${OUTPUT_DIR:-$PWD/runs/dstill-gemma4-26b}
TOTAL_SEQ_LEN=${TOTAL_SEQ_LEN:-8192}
TEACHER_EPOCHS=${TEACHER_EPOCHS:-5}
STUDENT_EPOCHS=${STUDENT_EPOCHS:-3}
VERIFIER_GPUS=${VERIFIER_GPUS:-0,1}
TRAIN_GPUS=${TRAIN_GPUS:-2,3}
PORT=${PORT:-8000}
endpoint="http://127.0.0.1:$PORT"
hs="$OUTPUT_DIR/hidden_states"
IFS=, read -r -a verifier <<< "$VERIFIER_GPUS"
IFS=, read -r -a trainers <<< "$TRAIN_GPUS"
for gpu in "${trainers[@]}"; do
    if [[ ,$VERIFIER_GPUS, == *,"$gpu",* ]]; then
        echo "GPU $gpu is assigned to both the verifier and trainer" >&2
        exit 1
    fi
done

gemma4_args teacher
if curl -s --max-time 3 "$endpoint/health" >/dev/null; then
    echo "Port $PORT is in use. Set PORT to an unused port." >&2
    exit 1
fi
# Require a fresh run directory so stale checkpoints cannot pass validation.
mkdir -p "$(dirname "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"
mkdir "$hs" "$OUTPUT_DIR/verifier"
CUDA_VISIBLE_DEVICES="$VERIFIER_GPUS" python scripts/launch_vllm.py train "$MODEL" \
    --provenance-dir "$OUTPUT_DIR/verifier" --target-layer-ids "${GEMMA4_TAPS[@]}" \
    --include-last-layer --hidden-states-path "$hs" -- \
    --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "${#verifier[@]}" \
    --dtype bfloat16 --language-model-only --max-model-len "$((TOTAL_SEQ_LEN + 1))" \
    --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
    > "$OUTPUT_DIR/verifier.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
until curl -fs --max-time 5 "$endpoint/health" >/dev/null; do
    if ! kill -0 "$server" 2>/dev/null || (( SECONDS >= 1800 )); then
        tail -40 "$OUTPUT_DIR/verifier.log" >&2
        exit 1
    fi
    sleep 5
done

train_stage() {
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun --standalone \
        --nproc-per-node "${#trainers[@]}" -m speculators.train "${DSTILL_ARGS[@]}" \
        --verifier-name-or-path "$MODEL" --data-path "$DATA_PATH" \
        --train-data-ratio "${TRAIN_DATA_RATIO:-0.9}" --save-path "$OUTPUT_DIR/$1" \
        --hidden-states-path "$hs" --on-missing generate --vllm-endpoint "$endpoint/v1" \
        --num-workers 1 --prefetch-factor 1 --max-transfer-workers 1 \
        --max-inflight-generations 4 --max-consecutive-generation-failures 1
}

train_stage teacher
TEACHER_CHECKPOINT="$OUTPUT_DIR/teacher/$((TEACHER_EPOCHS - 1))"
if [[ ! -s $TEACHER_CHECKPOINT/validation.json ]]; then
    echo "Missing validation metrics in $TEACHER_CHECKPOINT" >&2
    exit 1
fi
gemma4_args student
train_stage student
