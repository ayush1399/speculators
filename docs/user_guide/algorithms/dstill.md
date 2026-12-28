# DStill

DStill is a two-stage training recipe for [DFlash](dflash.md) drafters. It makes a one-pass drafter accept longer prefixes by teaching it what the same drafter would produce with several refinement passes. Inference is unchanged: the result is a plain `dflash` checkpoint, served exactly like any other DFlash drafter.

## Why

A one-pass block-diffusion drafter predicts every masked position from the same input, so each position ignores the tokens chosen at the others. Its draft can mix tokens from incompatible continuations. Refining the block over several passes fixes this: each pass commits the most confident positions, and later passes condition on them. Every extra pass, though, adds drafting latency. DStill moves that refinement into training so that drafting stays one pass.

## How It Works

**Stage I: partial-mask teacher.** Train a DFlash drafter from scratch to complete partially revealed blocks. For each block, draw a reveal level `r` from the levels that a K-pass refinement passes through (`{0, 2/15, ..., 14/15}` for `B=16, K=8`). Reveal each future position with probability `r` using its reference token, and train with cross-entropy on the positions that stay masked. The loss is normalised per block, then averaged over blocks.

**Stage II: trajectory distillation.** Freeze the teacher. On every training block, it runs a K-pass greedy refinement: each pass commits the `ceil(remaining / passes left)` most confident masked positions. This records the final block (the *endpoint*), the pass at which each token was committed, and the teacher's distribution at that pass. The student starts from the teacher's weights and is trained in one pass to predict the endpoint. Its input is a state sampled from the trajectory: with probability `p_root` the anchor-only root used at inference, otherwise a partially committed intermediate state. `p_root` follows a cosine curriculum from 0.5 to 0.85. The loss on still-masked positions is `0.8 * CE(endpoint) + 0.2 * KL(teacher top-16 + tail || student)`.

The frozen teacher runs greedy refinement inside each student step. With `--dstill-fixed-anchors` (the default), anchor priorities depend on the sample ID and token position. The sampler keeps documents together in fixed packs and shuffles whole training steps each epoch. Changes to the split, world size, seed or token budget can change which anchors fit under the cap. Check the selected blocks and their endpoints across epochs if you need reproducible trajectories.

## Training

After successful validation, each saved epoch has a `validation.json` with the global step and metrics. In Stage I, check how many distinct tokens the drafter predicts and what fraction of predictions go to its most frequent token. A rising share can flag collapse. Measure serving acceptance separately with the verifier.

Both stages can generate verifier hidden states on demand (`--on-missing generate`, the default). Start a verifier on each node with `scripts/launch_vllm.py train`, using `--provenance-dir` for that node's launch artifacts. Pass the same verifier snapshot, `--target-layer-ids` and writable `--hidden-states-path` to the server and trainer. Keep `--include-last-layer` enabled on the server for validation. Allow one extra token beyond the longest example in the verifier context. The extractor requests one decode token per prefill.

The online source validates and removes each generated transfer after loading it. Both training and validation regenerate states on each visit. The teacher and student share the same verifier features within a student step. `--max-inflight-generations` defaults to 4 per dataloader worker for DStill and covers requests through cleanup. Start with `--num-workers 1 --prefetch-factor 1` to limit memory and temporary file usage across ranks.

For Gemma 4 26B IT, run [the online example](../../../examples/train/dstill_gemma4_26b_online.sh) from the repository root with a local verifier snapshot and data prepared with the same tokenizer. The example uses GPUs 0 and 1 for vLLM and GPUs 2 and 3 for training. Set `VERIFIER_GPUS` and `TRAIN_GPUS` to change that split. It trains the teacher for five epochs, checks the final validation record, then trains the student for three epochs. Use a fresh output directory for each run.

```bash
MODEL=/path/to/gemma-4-26B-A4B-it DATA_PATH=/path/to/prepared-data \
    OUTPUT_DIR=runs/gemma4-26b bash examples/train/dstill_gemma4_26b_online.sh
```

For [Inkling 2 Mini](../../../examples/train/dstill_inkling_2_mini_online.sh), use the same environment variables and a loop-aware vLLM build. Its 24 physical layers execute a total of 48 times because the middle 12 run three times. The recipe captures visits 5, 23 and 41 plus the final normalized output (48). Validation projects that already-normalized state directly through the output head, excludes padded vocabulary rows and applies Inkling's logit soft cap. The decoder follows the bundled draft's local/full/local attention pattern. DStill trains a fresh 16-token DFlash draft with mask ID 200058, the first spare embedding row in verifier revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`.

```bash
MODEL=/path/to/Inkling-2-Mini DATA_PATH=/path/to/prepared-data \
    OUTPUT_DIR=runs/inkling-2-mini bash examples/train/dstill_inkling_2_mini_online.sh
```

For offline training, both stages can reuse a single cache (`--on-missing raise|warn|skip`). See [`examples/train/dstill_qwen3_8b_ultrachat_offline_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dstill_qwen3_8b_ultrachat_offline_5k.sh).

```bash
# Stage I: partial-mask teacher, from scratch
torchrun --standalone --nproc_per_node 4 -m speculators.train \
    --verifier-name-or-path Qwen/Qwen3-8B \
    --data-path ./data --on-missing raise \
    --speculator-type dflash --block-size 16 --num-layers 5 \
    --target-layer-ids 2 18 33 \
    --epochs 10 --save-path ./out/teacher \
    --dstill-stage teacher

# Stage II: one-pass student, initialized from the teacher
torchrun --standalone --nproc_per_node 4 -m speculators.train \
    --verifier-name-or-path Qwen/Qwen3-8B \
    --data-path ./data --on-missing raise \
    --speculator-type dflash \
    --epochs 3 --save-path ./out/student \
    --dstill-stage student \
    --dstill-teacher-path ./out/teacher/checkpoint_best
```

The student initializes from `--dstill-teacher-path` unless `--from-pretrained` is given. DStill uses its own training objectives: `--loss-fn` only sets the validation loss, and `--per-position-loss-weight` is not used.

### Validation metrics

Both stages validate one-pass drafting from the root state against the verifier, the same quantity inference measures: `eal` is the expected accepted length including the bonus token. The teacher stage also reports `refine{K}_eal`, the accepted length of the teacher's own K-pass refinement. The two numbers give the paper's *recovery*: the share of the teacher's refinement gain that the student keeps.

```
recovery = (student eal - teacher eal) / (teacher refine8_eal - teacher eal)
```

If `refine8_eal` is not above `eal` after Stage I, the teacher has nothing to distil.

### Provenance

The student's run directory, and every checkpoint in it, records the teacher next to `train_command.txt`. `teacher_checkpoint_sha256.txt` holds the teacher's checkpoint hashes, and `teacher_train_command.txt` is a copy of the teacher's own train command. Publish them with the student.

### Cost

Stage I costs about the same as a DFlash step. Stage II runs K extra no-grad teacher passes per step. On one GB10 GPU, with a Qwen3-0.6B-sized drafter (5 layers, B=16, full 152k vocab, 4k tokens), steps measured:

| `--max-anchors` | DFlash | Stage I | Stage II |
| --------------- | ------ | ------- | -------- |
| 256             | 189 ms | 154 ms  | 663 ms   |
| 512             | 338 ms | 289 ms  | 1297 ms  |

Lowering `--max-anchors` in Stage II reduces its cost linearly.

## Arguments

| Flag                                                              | Default        | Description                                                                                                     |
| ----------------------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------- |
| `--dstill-stage`                                                  | `none`         | `teacher` (Stage I) or `student` (Stage II).                                                                    |
| `--dstill-teacher-path`                                           |                | Stage-I checkpoint; required for `student`.                                                                     |
| `--dstill-refine-steps`                                           | `8`            | Refinement passes K: Stage-I reveal levels and Stage-II rollout length.                                         |
| `--dstill-kd-alpha`                                               | `0.2`          | Weight of the KD term against endpoint CE.                                                                      |
| `--dstill-kd-topk`                                                | `16`           | Teacher tokens kept per position for KD; the rest forms one tail bucket.                                        |
| `--dstill-p-root-start` / `--dstill-p-root-end`                   | `0.5` / `0.85` | Root-state probability at the start and end of the curriculum.                                                  |
| `--dstill-p-root-warmup` / `--dstill-p-root-cooldown`             | `0.1` / `0.3`  | Fractions of training held at the start and end values.                                                         |
| `--dstill-mask-count-alpha`                                       | `0`            | Stage I: up-weight heavily masked blocks (`0` disables).                                                        |
| `--dstill-position-decay-gamma`                                   | unset          | Stage I: optional `exp(-(i-1)/gamma)` position weights.                                                         |
| `--dstill-quality-weight-first` / `--dstill-quality-weight-decay` | unset          | Stage II: down-weight positions after the teacher's first disagreement with the reference (e.g. `0.4` / `0.5`). |
| `--dstill-fixed-anchors` / `--no-dstill-fixed-anchors`            | on             | Keep each sample's training blocks fixed across epochs.                                                         |
| `--dstill-validation-id-base`                                     | unset          | Use the original training row count to preserve validation IDs when replaying the same validation rows.         |

DStill requires `--speculator-type dflash` with the default `sample_from_anchor=False`.

## Research & Citation

Shreyas Kulkarni, Uttam Gurram, et al. *DStill: Trajectory Consistency Distillation for Accelerated One-Step Drafting in Block Diffusion Speculative Decoding.* arXiv:2610.27379, 2026.

## See Also

- [DFlash](dflash.md): the drafter DStill trains
