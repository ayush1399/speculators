#!/usr/bin/env bash
# Source this from the distributed launcher, then call gemma4_args teacher
# or gemma4_args student. Append "${DSTILL_ARGS[@]}" to speculators.train.
# Table 10 uses SWA2048 in all five layers. Unreported decoder dimensions,
# RoPE and mask ID follow z-lab/gemma-4-26B-A4B-it-DFlash at revision
# 77d4202772dfe50b2396ec7bac9cfffc7b9e7057. The verifier contributes the
# frozen embedding and full head. Do not supply vocabulary pruning maps.
GEMMA4_TAPS=(1 6 11 17 22 27)

gemma4_args() {
    local stage=${1:-} epochs decoder
    case "$stage" in
        teacher) epochs=${TEACHER_EPOCHS:-1} ;;
        student)
            epochs=${STUDENT_EPOCHS:-3}
            if [[ -z ${TEACHER_CHECKPOINT:-} ]]; then
                echo "Set TEACHER_CHECKPOINT to the trained Stage I checkpoint" >&2
                return 1
            fi
            ;;
        *) echo "Expected teacher or student" >&2; return 1 ;;
    esac

    # Pilot choices for settings the paper leaves open for Gemma. Use the
    # same sequence budget as data preparation. One epoch tests the handoff.
    # For resume, set SCHEDULER_TOTAL_STEPS to this stage's original horizon.
    local tokens=${TOTAL_SEQ_LEN:-8192} anchors=${MAX_ANCHORS:-128}
    local horizon=${SCHEDULER_TOTAL_STEPS:-}
    local value
    for value in "$epochs" "$tokens" "$anchors" "${horizon:-1}"; do
        if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then
            echo "Epochs, sequence length, anchors and scheduler steps must be positive integers" >&2
            return 1
        fi
    done
    DSTILL_ARGS=(
        --speculator-type dflash
        --target-layer-ids "${GEMMA4_TAPS[@]}"
        --total-seq-len "$tokens" --max-anchors "$anchors"
        --hidden-states-dtype bfloat16
        --optimizer adamw --lr "${LR:-0.0006}" --weight-decay 0.01
        --scheduler-type linear --scheduler-warmup-ratio 0.03
        --checkpoint-freq 1 --epochs "$epochs"
        --dstill-stage "$stage" --dstill-refine-steps 8
        --dstill-fixed-anchors
    )
    if [[ -n ${VALIDATION_ID_BASE:-} ]]; then
        DSTILL_ARGS+=(--dstill-validation-id-base "$VALIDATION_ID_BASE")
    fi
    if [[ -n $horizon ]]; then
        DSTILL_ARGS+=(--scheduler-total-steps "$horizon")
    fi
    if [[ $stage == teacher ]]; then
        decoder="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gemma4-26b.json"
        DSTILL_ARGS+=(
            --draft-config "$decoder" --no-causal-attention
            --mask-token-id 4 --block-size 16
            --dstill-mask-count-alpha 0
        )
    else
        # The student inherits the trained teacher's decoder and block layout.
        DSTILL_ARGS+=(
            --dstill-teacher-path "$TEACHER_CHECKPOINT"
            --dstill-kd-alpha 0.2 --dstill-kd-topk 16
            --dstill-p-root-start 0.5 --dstill-p-root-end 0.85
            --dstill-p-root-warmup 0.10 --dstill-p-root-cooldown 0.30
        )
    fi
}
