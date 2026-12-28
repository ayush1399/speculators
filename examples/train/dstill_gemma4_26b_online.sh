#!/usr/bin/env bash
# Run from the repository root with a local Gemma 4 26B IT snapshot and
# data tokenized by speculators prepare-data with the same verifier.
# MODEL=/path/to/model DATA_PATH=/path/to/data bash examples/train/dstill_gemma4_26b_online.sh
# Match TOTAL_SEQ_LEN to data preparation. Use disjoint verifier and training GPUs.
set -euo pipefail
source scripts/dstill/gemma4.sh

OUTPUT_DIR=${OUTPUT_DIR:-$PWD/runs/dstill-gemma4-26b}
recipe=gemma4_args
taps=("${GEMMA4_TAPS[@]}")
source scripts/dstill/online.sh
