#!/usr/bin/env bash
# Run from the repository root with a local Inkling 2 Mini snapshot and
# data tokenized by speculators prepare-data with the same verifier.
# MODEL=/path/to/model DATA_PATH=/path/to/data bash examples/train/dstill_inkling_2_mini_online.sh
# Match TOTAL_SEQ_LEN to data preparation. Use disjoint verifier and training GPUs.
set -euo pipefail
# Keep checkpoint reloads independent of optional Hub kernel downloads.
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}
source scripts/dstill/inkling-2-mini.sh

OUTPUT_DIR=${OUTPUT_DIR:-$PWD/runs/dstill-inkling-2-mini}
recipe=inkling_args
taps=("${INKLING_TAPS[@]}")
source scripts/dstill/online.sh
